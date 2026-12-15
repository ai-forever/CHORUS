"""ServerManager：启动 N 个 vLLM 服务器（`vllm serve`），等待它们就绪，
可靠地关闭它们。
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict, deque
from typing import Dict, Deque, List, Optional, Set

import httpx

from ..configs.config import ServerSpec
from . import server_gate
from .server_gate import ServerGate

logger = logging.getLogger(__name__)

_HEALTH_POLL_INTERVAL_SEC = 2.0
_LOG_TAIL_LINES = 60  # 启动错误中附带的日志末尾行数
_WATCHDOG_POLL_INTERVAL_SEC = 15.0  # watchdog 检查服务器存活的频率
_MAX_RESTARTS = 10  # 单个服务器的重启次数上限（防止无休止抖动的兜底）
_REMOTE_DEATH_STRIKES = 40
_LOCAL_HANG_STRIKES = 8
_PEER_STATE_STALE_SEC = 90.0

# 服务器状态：与 server_gate 共用的词表（语义见该模块）。
_ST_READY = server_gate.READY
_ST_RESTARTING = server_gate.RESTARTING
_ST_DEAD = server_gate.DEAD


def _vllm_executable() -> str:
    """``vllm`` 可执行文件的路径。服务器以 ``<env>/bin/python server.py`` 启动，
    没有 ``conda activate``，因此 ``<env>/bin`` 可能不在 PATH 中，单写
    ``"vllm"`` 就会找不到（FileNotFoundError）。vllm 脚本与当前解释器
    在同一目录，所以相对 ``sys.executable`` 来解析；
    回退：PATH，然后是裸名称（让 Popen 给出明确的报错）。"""
    candidate = os.path.join(os.path.dirname(sys.executable), "vllm")
    if os.path.exists(candidate):
        return candidate
    return shutil.which("vllm") or "vllm"


def _find_conda_sh() -> Optional[str]:
    """查找 ``conda.sh``（定义 ``conda`` shell 函数）。先看 ``CONDA_EXE``，
    再看已知的 base 路径。找不到返回 None（此时不做激活）。"""
    candidates: List[str] = []
    conda_exe = os.environ.get("CONDA_EXE")
    if conda_exe:
        # <base>/bin/conda → <base>/etc/profile.d/conda.sh
        base = os.path.dirname(os.path.dirname(conda_exe))
        candidates.append(os.path.join(base, "etc", "profile.d", "conda.sh"))
    candidates += [
        os.path.expanduser("~/conda/etc/profile.d/conda.sh"),
        "/opt/conda/etc/profile.d/conda.sh",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _wrap_with_conda_activate(argv: List[str]) -> List[str]:
    """把 vllm 的启动包装进当前解释器所在环境的 ``conda activate``。"""
    conda_sh = _find_conda_sh()
    if conda_sh is None:
        logger.warning("conda.sh not found: starting vllm without env activation "
                       "(FlashInfer JIT may fail: nvcc/GLIBCXX)")
        return argv
    quoted = " ".join(shlex.quote(a) for a in argv)
    script = (
        f"source {shlex.quote(conda_sh)} && "
        f"conda activate {shlex.quote(sys.prefix)} && "
        f"exec {quoted}"
    )
    return ["bash", "-c", script]


def _build_vllm_command(
    spec: ServerSpec,
    *,
    structured_backend: Optional[str] = None,
    bind_host: Optional[str] = None,
) -> List[str]:
    """根据 ServerSpec 构建 ``vllm serve`` 的 argv（不经 shell，参数列表）。"""
    cmd: List[str] = [
        _vllm_executable(), "serve", spec.model_path,
        "--host", bind_host or spec.host,
        "--port", str(spec.port),
        "--served-model-name", spec.key,
        "--tensor-parallel-size", str(spec.tensor_parallel_size),
        "--dtype", spec.dtype,
        "--seed", "0",  # 会被 swarm 配置中按请求设置的 seed 覆盖
    ]
    if spec.data_parallel_size > 1:
        cmd += ["--data-parallel-size", str(spec.data_parallel_size)]
    backend = spec.guided_backend_override or structured_backend
    if backend:
        # vLLM 0.23：structured output 后端在服务器端设置（不能按请求传递）。
        cmd += ["--structured-outputs-config", json.dumps({"backend": backend})]
    if spec.gpu_memory_utilization is not None:
        cmd += ["--gpu-memory-utilization", str(spec.gpu_memory_utilization)]
    if spec.max_model_len is not None:
        cmd += ["--max-model-len", str(spec.max_model_len)]
    if spec.trust_remote_code:
        cmd += ["--trust-remote-code"]
    if spec.reasoning_parser:
        cmd += ["--reasoning-parser", spec.reasoning_parser]
    if spec.tool_call_parser:
        cmd += ["--tool-call-parser", spec.tool_call_parser]
    if spec.enable_auto_tool_choice:
        cmd += ["--enable-auto-tool-choice"]
    for flag, value in spec.extra_vllm_args.items():
        flag = flag if flag.startswith("-") else f"--{flag}"
        if value is True:
            cmd += [flag]
        elif value is False or value is None:
            continue
        elif isinstance(value, (dict, list)):
            # 例如 --speculative-config '{"method": "mtp", ...}' / --limit-mm-per-prompt '{"image":0}'
            cmd += [flag, json.dumps(value)]
        else:
            cmd += [flag, str(value)]
    return cmd


class ServerManager:
    """管理 swarm 中所有 vLLM 服务器的生命周期。"""

    def __init__(
        self,
        servers: List[ServerSpec],
        *,
        startup_timeout_sec: float,
        log_dir: Optional[str] = None,
        structured_backend: Optional[str] = None,
        watchdog: bool = True,
        node_rank: int = 0,
        node_hosts: Optional[List[str]] = None,
        abort_on_remote_death: bool = True,
        restart_wait_budget_sec: float = 0.0,
        abort_on_death: bool = True,
        slow_health_strikes: Optional[int] = None,
    ):
        self._specs = servers
        self._specs_by_key = {s.key: s for s in servers}
        self._startup_timeout_sec = startup_timeout_sec
        self._structured_backend = structured_backend  # vLLM --structured-outputs-config backend
        self._watchdog_enabled = watchdog
        self._my_rank = node_rank
        self._node_hosts = list(node_hosts or [])
        self._multi_node = len(self._node_hosts) > 1
        self._abort_on_remote_death = abort_on_remote_death
        self._abort_on_death = abort_on_death
        self._remote_strikes: Dict[str, int] = {}
        self._local_strikes: Dict[str, int] = {}  # 存活进程连续失败的 /health 检查次数
        self._slow_health_strikes = slow_health_strikes
        self._local_slow_strikes: Dict[str, int] = {}
        self._remote_restart_since: Dict[str, float] = {}  # 开始等待其他节点重启的时间
        self._validate_topology()
        self._log_dir = log_dir or tempfile.mkdtemp(prefix="colloquium_vllm_logs_")
        self._procs: Dict[str, subprocess.Popen] = {}
        self._endpoints: Dict[str, str] = {}
        self._log_paths: Dict[str, str] = {}
        self._attempts: Dict[str, int] = {}  # key -> 当前（重新）启动的序号（用于日志文件名）
        # 锁保护 _procs/_attempts，避免 watchdog 线程与主线程的 shutdown() 之间的竞争。
        self._lock = threading.Lock()
        self._watchdog_thread: Optional[threading.Thread] = None
        self._watchdog_stop = threading.Event()
        self._shutdown_done = False
        for spec in self._specs:
            self._endpoints[spec.key] = f"http://{self._dial_host(spec)}:{spec.port}/v1"
        self._local_state: Dict[str, str] = {
            s.key: _ST_RESTARTING for s in self._specs if self._is_local(s)
        }
        self._state_dir = os.path.join(self._log_dir, "state")
        self.gate: Optional[ServerGate] = None
        if restart_wait_budget_sec > 0:
            self.gate = ServerGate(
                {s.key: f"http://{self._dial_host(s)}:{s.port}/health" for s in self._specs},
                wait_budget_sec=restart_wait_budget_sec,
            )
        logger.info("vLLM server logs → %s", self._log_dir)
        if self._multi_node:
            local = sorted(s.key for s in self._specs if self._is_local(s))
            remote = sorted(s.key for s in self._specs if not self._is_local(s))
            logger.info(
                "topology: my rank %d of %d, hosts %s; local: %s; remote: %s",
                self._my_rank, len(self._node_hosts), self._node_hosts, local, remote,
            )

    def _validate_topology(self) -> None:
        """立即发现配置与环境不匹配，而不是一小时后才以 health 超时的形式暴露。"""
        max_rank = max((s.node_rank for s in self._specs), default=0)
        if max_rank > 0 and not self._multi_node:
            offenders = sorted(s.key for s in self._specs if s.node_rank != 0)
            raise ValueError(
                f"servers {offenders} require node_rank>0, but no node map is set "
                f"(COLLOQUIUM_NODE_HOSTS is empty or has one host): this is a single-node launch",
            )
        if self._multi_node and max_rank >= len(self._node_hosts):
            raise ValueError(
                f"node_rank={max_rank} is outside the node map ({len(self._node_hosts)} hosts: "
                f"{self._node_hosts}): the config asks for more nodes than COLLOQUIUM_NODE_HOSTS lists",
            )

    def _is_local(self, spec: ServerSpec) -> bool:
        """这台服务器是否由我们自己启动（否则它在另一个节点上，我们只负责调用）。"""
        return not self._multi_node or spec.node_rank == self._my_rank

    def _dial_host(self, spec: ServerSpec) -> str:
        """我们访问该服务器所用的地址。"""
        if self._is_local(spec):
            return "localhost" if self._multi_node else spec.host
        return self._node_hosts[spec.node_rank]

    @property
    def endpoints(self) -> Dict[str, str]:
        """``model_key -> http://host:port/v1``（构造函数执行后即可知）。"""
        return dict(self._endpoints)

    # -- 启动 ----------------------------------------------------------------

    def start_all(self) -> Dict[str, str]:
        """启动我们自己的服务器，并阻塞直到它们就绪。"""
        queues: Dict[object, Deque[ServerSpec]] = defaultdict(deque)
        for index, spec in enumerate(self._specs):
            if not self._is_local(spec):
                continue  # 由另一个节点自行启动；rank 0 在下面等待它
            group = spec.cuda_visible_devices if spec.cuda_visible_devices is not None else index
            queues[group].append(spec)

        deadline = time.monotonic() + self._startup_timeout_sec
        try:
            while any(queues.values()):
                wave = [q.popleft() for q in queues.values() if q]
                for spec in wave:
                    self._spawn(spec)
                self._wait_ready_keys({s.key for s in wave}, deadline)
            remote = {s.key for s in self._specs if not self._is_local(s)}
            if self._my_rank == 0 and remote:
                self._wait_ready_keys(remote, deadline)
        except Exception:
            self.shutdown()
            raise
        self._start_watchdog()
        return self.endpoints

    def _spawn(self, spec: ServerSpec) -> None:
        """（重新）启动一台服务器。每次尝试一个日志文件：``<key>.<N>.log``。
        重启时端点（host:port）不变 → ModelClient 客户端无需重建即可继续使用。
        在 watchdog 中持有 self._lock 时调用；在 start_all 中则在
        watchdog 线程启动之前调用。"""
        key = spec.key
        existing = self._procs.get(key)
        if existing is not None and existing.poll() is None:
            raise ValueError(f"server '{key}' already running (set replicas with an explicit model_key)")
        # 多节点：监听 0.0.0.0，否则其他节点无法访问 localhost。
        cmd = _build_vllm_command(
            spec,
            structured_backend=self._structured_backend,
            bind_host="0.0.0.0" if self._multi_node else None,
        )
        env = dict(os.environ)
        if spec.cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = spec.cuda_visible_devices
        spec_env = dict(spec.env)
        extra_path = spec_env.pop("PATH", None)
        if extra_path:
            env["PATH"] = extra_path + os.pathsep + env.get("PATH", "")
        env.update(spec_env)  # 例如 VLLM_USE_DEEP_GEMM=0、CUDA_HOME=...

        launch_cmd = _wrap_with_conda_activate(cmd)

        attempt = self._attempts.get(key, 0)
        self._attempts[key] = attempt + 1
        os.makedirs(self._log_dir, exist_ok=True)  # vllm/ 目录已由调用方加上
        # 每次尝试一个日志：首次启动为 <key>.0.log，第一次重启为 <key>.1.log，……
        log_path = os.path.join(self._log_dir, f"{key.replace('/', '_')}.{attempt}.log")
        log_handle = open(log_path, "a")
        log_handle.write(f"\n===== launch attempt {attempt} (pid {os.getpid()}) =====\n")
        log_handle.flush()
        self._log_paths[key] = log_path

        logger.info("[server:%s] launching (attempt %d): %s (CUDA_VISIBLE_DEVICES=%s) → %s",
                    key, attempt, " ".join(cmd), spec.cuda_visible_devices, log_path)
        proc = subprocess.Popen(
            launch_cmd, env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # 独立的进程组 → 清理时用 killpg
        )
        log_handle.close()  # 描述符由子进程继承；父进程不需要它
        self._procs[key] = proc
        self._set_state(key, _ST_RESTARTING, f"startup (attempt {attempt})")

    # -- 就绪 ------------------------------------------------------------

    def _wait_all_ready(self) -> None:
        """等待服务器就绪。等待哪些服务器取决于 rank。"""
        deadline = time.monotonic() + self._startup_timeout_sec
        keys = {
            s.key for s in self._specs
            if self._my_rank == 0 or self._is_local(s)
        }
        self._wait_ready_keys(keys, deadline)

    def _wait_ready_keys(self, keys: Set[str], deadline: float) -> None:
        """等待所列键的 ``/health``：本地启动的一“波”，或
        其他节点的服务器（rank 0）。等什么由 start_all 决定：工作节点只等
        自己的各波，rank 0 最后还要等待远程服务器。"""
        pending = {key: self._specs_by_key[key] for key in keys}
        with httpx.Client(timeout=5.0) as client:
            while pending:
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"servers not ready within {self._startup_timeout_sec}s: "
                        f"{self._describe_pending(pending)}",
                    )
                for key, spec in list(pending.items()):
                    proc = self._procs.get(key)
                    if proc is not None and proc.poll() is not None:
                        tail = self._read_log_tail(key)
                        logger.error("[server:%s] exited during startup (code %s); log tail:\n%s",
                                     key, proc.returncode, tail)
                        self._set_state(key, _ST_DEAD, f"crashed on startup (code {proc.returncode})")
                        raise RuntimeError(
                            f"server '{key}' exited during startup with code "
                            f"{proc.returncode}; see {self._log_paths.get(key, '?')}\n"
                            f"--- last {_LOG_TAIL_LINES} log lines ---\n{tail}",
                        )
                    if self._is_healthy(client, spec):
                        logger.info("[server:%s] ready", key)
                        if self._is_local(spec):
                            self._set_state(key, _ST_READY)
                        elif self.gate is not None:
                            self.gate.mark_ready(key)
                        del pending[key]
                if pending:
                    time.sleep(_HEALTH_POLL_INTERVAL_SEC)

    def _describe_pending(self, pending: Dict[str, ServerSpec]) -> str:
        """谁没有启动、该去哪里找原因。不带主机名的话，远程超时看起来就像网络故障。"""
        return ", ".join(
            f"{key} ({'local' if self._is_local(spec) else 'node ' + self._dial_host(spec)}"
            f":{spec.port}, logs in {self._log_dir})"
            for key, spec in sorted(pending.items())
        )

    def _is_healthy(self, client: httpx.Client, spec: ServerSpec) -> bool:
        return self._probe_health(client, spec) == "ok"

    def _probe_health(self, client: httpx.Client, spec: ServerSpec) -> str:
        """``ok``：200；``slow``：已连接，但在客户端超时内没有回答
        （API 服务器的事件循环繁忙）；``down``：连接被拒绝或非 200。"""
        try:
            resp = client.get(f"http://{self._dial_host(spec)}:{spec.port}/health")
            return "ok" if resp.status_code == 200 else "down"
        except (httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout):
            return "slow"
        except httpx.HTTPError:
            return "down"

    def _read_log_tail(self, key: str, lines: int = _LOG_TAIL_LINES) -> str:
        """服务器日志的最后 ``lines`` 行，用于嵌入启动错误信息。"""
        path = self._log_paths.get(key)
        if not path:
            return "<no log file>"
        try:
            with open(path, "r", errors="replace") as fh:
                return "".join(fh.readlines()[-lines:]).rstrip() or "<log empty>"
        except OSError as e:
            return f"<could not read log {path}: {e}>"

    # -- 服务器状态：请求 gate + 供其他节点读取的状态文件 -------------

    def _set_state(self, key: str, state: str, reason: str = "") -> None:
        """自有服务器状态变更的唯一入口：gate（供本节点的 ModelClient 使用）+
        状态文件（供另一节点上 rank 0 的 watchdog 使用）。两者总是一起写入，否则会出现
        一个节点在等待、另一个节点却在停止 swarm 的情况。"""
        self._local_state[key] = state
        if self.gate is not None:
            if state == _ST_READY:
                self.gate.mark_ready(key)
            elif state == _ST_DEAD:
                self.gate.mark_dead(key, reason)
            else:
                self.gate.mark_restarting(key, reason)
        self._write_state_file(key, state, reason)

    def _state_path(self, key: str) -> str:
        return os.path.join(self._state_dir, f"{key.replace('/', '_')}.json")

    def _write_state_file(self, key: str, state: str, reason: str = "") -> None:
        """原子地写入状态（tmp+rename）：另一节点上的读取方不能
        读到写了一半的文件。时间用挂钟时间：它要在节点之间比较。"""
        if not self._multi_node:
            return  # 单节点：没有读取方，不需要额外文件
        proc = self._procs.get(key)
        payload = {
            "state": state,
            "reason": reason,
            "attempt": self._attempts.get(key, 0) - 1,
            "pid": proc.pid if proc is not None else None,
            "rank": self._my_rank,
            "ts": time.time(),
        }
        try:
            os.makedirs(self._state_dir, exist_ok=True)
            tmp = self._state_path(key) + f".tmp.{os.getpid()}"
            with open(tmp, "w") as fh:
                json.dump(payload, fh)
            os.replace(tmp, self._state_path(key))
        except OSError as e:
            logger.warning("[server:%s] could not write the state file: %s", key, e)

    def _read_peer_state(self, key: str) -> Optional[Dict[str, object]]:
        """读取由其他节点管理的服务器的状态。None：文件不存在或
        已损坏（两者都表示“状态未知”，见 _check_remote）。"""
        try:
            with open(self._state_path(key), "r") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def _abort_run(self, reason: str) -> None:
        """停止整个运行。占着 GPU 没有意义：没有这台服务器，指标会无效
        却看起来可信，明确的错误好过悄无声息的数据损坏。"""
        logger.error("STOPPING THE RUN: %s", reason)
        if not self._abort_on_death:
            logger.error("abort_on_death=False → continuing (tests only)")
            return
        os.kill(os.getpid(), signal.SIGTERM)

    # -- watchdog：运行期间重启崩溃的服务器 ------------------------

    def _start_watchdog(self) -> None:
        """后台线程：定期检查服务器是否存活，并重启运行期间崩溃的服务器
        （vLLM 引擎会死掉，例如 Qwen3.5 投机解码中的 CUDA device-side assert，
        重启即可恢复）。启动阶段仍然快速失败：只有在所有服务器
        都成功启动过一次之后才会进入这里。"""
        if not self._watchdog_enabled:
            return
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop, name="vllm-watchdog", daemon=True,
        )
        self._watchdog_thread.start()
        logger.info("vLLM watchdog started (poll=%.0fs)", _WATCHDOG_POLL_INTERVAL_SEC)

    def _watchdog_loop(self) -> None:
        while not self._watchdog_stop.wait(_WATCHDOG_POLL_INTERVAL_SEC):
            if self._shutdown_done:
                return
            try:
                self.watchdog_tick()
            except Exception as exc:  # watchdog 不能因为自身的错误而退出
                logger.error("watchdog: unexpected error %r", exc)

    def watchdog_tick(self) -> None:
        """一次观察 tick。设为公开方法，便于测试在没有线程的情况下同步调用。"""
        for key in self._detect_broken_local():
            self._restart_one(key)
        self._heartbeat_local()
        if self._multi_node and self._my_rank == 0:
            self._check_remote()

    def _detect_broken_local(self) -> List[str]:
        """需要重启的自有服务器的键：已死亡的和卡住的。"""
        with self._lock:
            if self._shutdown_done:
                return []
            procs = dict(self._procs)
        broken: List[str] = []
        probe = [k for k, p in procs.items() if p.poll() is None
                 and self._local_state.get(k) == _ST_READY]
        for key, proc in procs.items():
            if proc.poll() is not None:
                self._local_strikes.pop(key, None)
                self._local_slow_strikes.pop(key, None)
                self._set_state(key, _ST_RESTARTING, f"process died (code {proc.returncode})")
                broken.append(key)
        if not probe:
            return broken
        with httpx.Client(timeout=30.0) as client:
            for key in probe:
                status = self._probe_health(client, self._specs_by_key[key])
                if status == "ok":
                    if self._local_strikes.pop(key, 0) | self._local_slow_strikes.pop(key, 0):
                        logger.info("[server:%s] answers /health again", key)
                    continue
                if status == "slow" and self._slow_health_strikes is not None:
                    counter, limit = self._local_slow_strikes, self._slow_health_strikes
                    strikes = counter.get(key, 0) + 1
                    logger.warning("[server:%s] /health did not answer within the timeout (%d/%d): "
                                   "the API server is busy, the process accepts connections",
                                   key, strikes, limit)
                    reason = f"/health timeout on {strikes} checks in a row"
                else:
                    counter, limit = self._local_strikes, _LOCAL_HANG_STRIKES
                    strikes = counter.get(key, 0) + 1
                    logger.error("[server:%s] the process is ALIVE, but /health does not answer (%d/%d): "
                                 "the engine is probably dead (runtime OOM) while the process hangs",
                                 key, strikes, limit)
                    reason = f"no /health on {strikes} checks in a row"
                counter[key] = strikes
                if strikes < limit:
                    continue
                self._local_strikes.pop(key, None)
                self._local_slow_strikes.pop(key, None)
                self._set_state(key, _ST_RESTARTING, f"hung process ({reason})")
                logger.error("[server:%s] considered hung → killing the group and restarting", key)
                self._terminate_group(key, procs[key], 5.0)
                try:
                    procs[key].wait(timeout=10)
                except subprocess.TimeoutExpired:
                    logger.error("[server:%s] did not die even after SIGKILL: restart postponed", key)
                    continue
                broken.append(key)
        return broken

    def _heartbeat_local(self) -> None:
        """刷新自有服务器状态文件中的 ts。没有心跳，其他节点就无法区分
        “服务器正在重启”（文件在更新，状态为 restarting）和“整个节点已死亡”
        （文件不再更新）。"""
        if not self._multi_node:
            return
        for key, state in list(self._local_state.items()):
            self._write_state_file(key, state)

    def _check_remote(self) -> None:
        """观察其他节点。我们不负责重启（它们有自己的 watchdog），但也不会保持沉默。"""
        remote = [s for s in self._specs if not self._is_local(s)]
        if not remote:
            return
        with httpx.Client(timeout=30.0) as client:
            for spec in remote:
                key = spec.key
                if self._is_healthy(client, spec):
                    if self._remote_strikes.pop(key, 0):
                        logger.info("[server:%s] remote server healthy again (node %s)",
                                    key, self._dial_host(spec))
                    if self.gate is not None:
                        self.gate.mark_ready(key)
                    continue
                peer = self._read_peer_state(key)
                peer_state = str(peer.get("state")) if peer else None
                age = (time.time() - float(peer.get("ts", 0.0))) if peer else None

                if peer_state == _ST_DEAD:
                    if self.gate is not None:
                        self.gate.mark_dead(key, f"node {self._dial_host(spec)}: "
                                                 f"{peer.get('reason') or 'dead'}")
                    self._remote_strikes.pop(key, None)
                    self._abort_run(
                        f"[server:{key}] owner (node {self._dial_host(spec)}) reported DEAD "
                        f"({peer.get('reason') or 'no reason'}): recovery exhausted. "
                        f"Its vLLM logs are in the shared {self._log_dir}",
                    )
                    return

                if peer_state == _ST_RESTARTING and age is not None and age <= _PEER_STATE_STALE_SEC:
                    if self.gate is not None:
                        self.gate.mark_restarting(
                            key, f"node {self._dial_host(spec)} is restarting the server: "
                                 f"{peer.get('reason') or 'restart'}",
                        )
                    waited = self._remote_restart_wait(key)
                    logger.warning("[server:%s] remote server is restarting on node %s (%s), "
                                   "waiting %.0f/%.0f s: requests to it are held at the gate",
                                   key, self._dial_host(spec), peer.get("reason") or "restart",
                                   waited, self._startup_timeout_sec)
                    if waited > self._startup_timeout_sec:
                        self._abort_run(
                            f"[server:{key}] restart on node {self._dial_host(spec)} has taken "
                            f"{waited:.0f} s > startup_timeout_sec ({self._startup_timeout_sec:.0f}) "
                            f": considered unrecoverable",
                        )
                        return
                    continue

                self._remote_restart_wait(key, reset=False)
                strikes = self._remote_strikes.get(key, 0) + 1
                self._remote_strikes[key] = strikes
                if self.gate is not None:
                    self.gate.mark_restarting(key, f"node {self._dial_host(spec)} does not answer")
                logger.error(
                    "[server:%s] remote server does NOT answer /health (node %s:%d), attempt %d/%d; "
                    "state file: %s (age %s): its whole node probably died",
                    key, self._dial_host(spec), spec.port, strikes, _REMOTE_DEATH_STRIKES,
                    peer_state or "none", f"{age:.0f} s" if age is not None else "—",
                )
                if strikes >= _REMOTE_DEATH_STRIKES and self._abort_on_remote_death:
                    if self.gate is not None:
                        self.gate.mark_dead(key, f"node {self._dial_host(spec)} lost")
                    self._abort_run(
                        f"[server:{key}] remote server is lost for good "
                        f"({strikes} checks × {_WATCHDOG_POLL_INTERVAL_SEC:.0f}s): without it "
                        f"the metrics would be invalid yet look plausible. "
                        f"Its vLLM logs are in the shared {self._log_dir}",
                    )
                    return

    def _remote_restart_wait(self, key: str, *, reset: bool = True) -> float:
        """我们已经等待远程 ``key`` 重启多少秒（0：从现在开始计时）。"""
        now = time.monotonic()
        if not reset:
            self._remote_restart_since.pop(key, None)
            return 0.0
        started = self._remote_restart_since.setdefault(key, now)
        return now - started

    def _restart_one(self, key: str) -> None:
        """重启一台出故障的服务器。"""
        spec = self._specs_by_key[key]
        tail = self._read_log_tail(key)
        with self._lock:
            if self._shutdown_done:
                return
            proc = self._procs.get(key)
            code = proc.returncode if proc is not None else "?"
            restarts_done = self._attempts.get(key, 1) - 1
            capped = restarts_done >= _MAX_RESTARTS
            if capped:
                self._procs.pop(key, None)  # 从监控中移除，以免刷屏日志
            else:
                try:
                    self._spawn(spec)
                except Exception as exc:
                    logger.error("[server:%s] restart spawn failed: %r", key, exc)
                    self._set_state(key, _ST_DEAD, f"restart did not start: {exc!r}")
                    capped = True
        if capped:
            logger.error("[server:%s] broken (code %s), recovery exhausted (%d/%d "
                         "restarts); log tail:\n%s",
                         key, code, restarts_done, _MAX_RESTARTS, tail)
            self._set_state(key, _ST_DEAD,
                            f"restart limit exhausted ({restarts_done}/{_MAX_RESTARTS})")
            self._abort_run(f"[server:{key}] does not come up after {restarts_done} restarts "
                            f": no reason to hold the GPUs any longer")
            return
        logger.error("[server:%s] DIED at runtime (code %s) → restarting (%d/%d); last log lines:\n%s",
                     key, code, restarts_done + 1, _MAX_RESTARTS, tail)
        # 等待新进程就绪（超时与启动时相同）。
        if self._wait_one_ready(spec):
            logger.info("[server:%s] restarted and ready", key)
            self._set_state(key, _ST_READY)
        else:
            logger.error("[server:%s] restart did not become healthy within %.0fs "
                         "(keeping the process, the next watchdog check will retry)",
                         key, self._startup_timeout_sec)

    def _wait_one_ready(self, spec: ServerSpec) -> bool:
        """轮询单台服务器的 /health，直到 ready/dead/超时。True：已就绪。"""
        deadline = time.monotonic() + self._startup_timeout_sec
        with httpx.Client(timeout=5.0) as client:
            while time.monotonic() < deadline:
                if self._watchdog_stop.is_set():
                    return False
                proc = self._procs.get(spec.key)
                if proc is None or proc.poll() is not None:
                    return False  # 启动时再次死亡：把控制权交还给 watchdog 循环
                if self._is_healthy(client, spec):
                    return True
                time.sleep(_HEALTH_POLL_INTERVAL_SEC)
        return False

    # -- teardown -------------------------------------------------------------

    def shutdown(self, *, grace_sec: float = 5.0) -> None:
        """停止所有服务器：向进程组发 SIGTERM → 等待 → SIGKILL。幂等。"""
        # 先停止 watchdog，否则它会重启我们正在停止的服务器。
        self._watchdog_stop.set()
        with self._lock:
            if self._shutdown_done:
                return
            self._shutdown_done = True
            procs = dict(self._procs)
            self._procs = {}
        for key in list(self._local_state):
            self._local_state[key] = _ST_DEAD
            if self.gate is not None:
                self.gate.mark_dead(key, "teardown")
            self._write_state_file(key, _ST_DEAD, "teardown")
        for key, proc in procs.items():
            self._terminate_group(key, proc, grace_sec)

    @staticmethod
    def _terminate_group(key: str, proc: subprocess.Popen, grace_sec: float) -> None:
        if proc.poll() is not None:
            return
        try:
            pgid = os.getpgid(proc.pid)
        except ProcessLookupError:
            return
        logger.info("[server:%s] terminating (pgid=%s)", key, pgid)
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + grace_sec
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return
            time.sleep(0.2)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
