"""ServerManager: start N vLLM servers (`vllm serve`), wait until they are ready,
shut them down reliably.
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
_LOG_TAIL_LINES = 60  # how many last log lines to include in a startup error
_WATCHDOG_POLL_INTERVAL_SEC = 15.0  # how often the watchdog checks that servers are alive
_MAX_RESTARTS = 10  # cap on restarts of one server (backstop against endless flapping)
_REMOTE_DEATH_STRIKES = 40
_LOCAL_HANG_STRIKES = 8
_PEER_STATE_STALE_SEC = 90.0

# Server states: a vocabulary shared with server_gate (their semantics are described there).
_ST_READY = server_gate.READY
_ST_RESTARTING = server_gate.RESTARTING
_ST_DEAD = server_gate.DEAD


def _vllm_executable() -> str:
    """Path to the ``vllm`` binary. The server starts as ``<env>/bin/python server.py``
    without ``conda activate``, so ``<env>/bin`` may NOT be on PATH, and a bare
    ``"vllm"`` is then not found (FileNotFoundError). The vllm script sits next to
    the current interpreter, so we resolve it relative to ``sys.executable``;
    fallback: PATH, then the bare name (let Popen complain clearly)."""
    candidate = os.path.join(os.path.dirname(sys.executable), "vllm")
    if os.path.exists(candidate):
        return candidate
    return shutil.which("vllm") or "vllm"


def _find_conda_sh() -> Optional[str]:
    """Find ``conda.sh`` (defines the ``conda`` shell function). From ``CONDA_EXE``,
    then known base paths. None if not found (then no activation)."""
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
    """Wrap the vllm launch into ``conda activate`` of the current interpreter's env."""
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
    """Build argv for ``vllm serve`` from ServerSpec (no shell, a list of arguments)."""
    cmd: List[str] = [
        _vllm_executable(), "serve", spec.model_path,
        "--host", bind_host or spec.host,
        "--port", str(spec.port),
        "--served-model-name", spec.key,
        "--tensor-parallel-size", str(spec.tensor_parallel_size),
        "--dtype", spec.dtype,
        "--seed", "0",  # overwritten by the per-request seed from the swarm config
    ]
    if spec.data_parallel_size > 1:
        cmd += ["--data-parallel-size", str(spec.data_parallel_size)]
    backend = spec.guided_backend_override or structured_backend
    if backend:
        # vLLM 0.23: the structured output backend is server-side (it cannot be passed per request).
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
            # e.g. --speculative-config '{"method": "mtp", ...}' / --limit-mm-per-prompt '{"image":0}'
            cmd += [flag, json.dumps(value)]
        else:
            cmd += [flag, str(value)]
    return cmd


class ServerManager:
    """Owns the lifecycle of all vLLM servers of the swarm."""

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
        self._local_strikes: Dict[str, int] = {}  # consecutive failed /health checks of a LIVE process
        self._slow_health_strikes = slow_health_strikes
        self._local_slow_strikes: Dict[str, int] = {}
        self._remote_restart_since: Dict[str, float] = {}  # when we started waiting for another node's restart
        self._validate_topology()
        self._log_dir = log_dir or tempfile.mkdtemp(prefix="colloquium_vllm_logs_")
        self._procs: Dict[str, subprocess.Popen] = {}
        self._endpoints: Dict[str, str] = {}
        self._log_paths: Dict[str, str] = {}
        self._attempts: Dict[str, int] = {}  # key -> number of the current (re)start (for the log name)
        # The lock protects _procs/_attempts from a race between the watchdog thread and shutdown() from the main one.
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
        """Catch a mismatch between config and environment RIGHT AWAY, not with a health timeout an hour later."""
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
        """Whether we spawn this server ourselves (otherwise it is on another node and we only call it)."""
        return not self._multi_node or spec.node_rank == self._my_rank

    def _dial_host(self, spec: ServerSpec) -> str:
        """The address WE use to reach the server."""
        if self._is_local(spec):
            return "localhost" if self._multi_node else spec.host
        return self._node_hosts[spec.node_rank]

    @property
    def endpoints(self) -> Dict[str, str]:
        """``model_key -> http://host:port/v1`` (known right after the constructor)."""
        return dict(self._endpoints)

    # -- startup ----------------------------------------------------------------

    def start_all(self) -> Dict[str, str]:
        """Spawns OUR servers and blocks until they are ready."""
        queues: Dict[object, Deque[ServerSpec]] = defaultdict(deque)
        for index, spec in enumerate(self._specs):
            if not self._is_local(spec):
                continue  # the other node starts it itself; rank 0 waits for it below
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
        """(Re)start a server. One log file per attempt: ``<key>.<N>.log``.
        The endpoint (host:port) does not change on restart → the ModelClient client stays valid without
        rebuilding. Called from the watchdog under self._lock; in start_all, before the
        watchdog thread starts."""
        key = spec.key
        existing = self._procs.get(key)
        if existing is not None and existing.poll() is None:
            raise ValueError(f"server '{key}' already running (set replicas with an explicit model_key)")
        # Multi-node: listen on 0.0.0.0, another node could not reach localhost.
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
        env.update(spec_env)  # e.g. VLLM_USE_DEEP_GEMM=0, CUDA_HOME=...

        launch_cmd = _wrap_with_conda_activate(cmd)

        attempt = self._attempts.get(key, 0)
        self._attempts[key] = attempt + 1
        os.makedirs(self._log_dir, exist_ok=True)  # the vllm/ directory is already included by the caller
        # One log per attempt: <key>.0.log on first start, <key>.1.log on the first restart, …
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
            start_new_session=True,  # own process group → killpg on teardown
        )
        log_handle.close()  # the descriptor is inherited by the child; the parent does not need it
        self._procs[key] = proc
        self._set_state(key, _ST_RESTARTING, f"startup (attempt {attempt})")

    # -- readiness ------------------------------------------------------------

    def _wait_all_ready(self) -> None:
        """Wait for servers to be ready. What we wait for depends on the rank."""
        deadline = time.monotonic() + self._startup_timeout_sec
        keys = {
            s.key for s in self._specs
            if self._my_rank == 0 or self._is_local(s)
        }
        self._wait_ready_keys(keys, deadline)

    def _wait_ready_keys(self, keys: Set[str], deadline: float) -> None:
        """Wait for ``/health`` of the listed keys: one "wave" of local startup or
        other nodes' servers (rank 0). start_all decides what to wait for: a worker waits only
        for its own waves, rank 0 also waits for the remote ones at the end."""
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
        """Who did not come up and where to look for it. Without the host a remote timeout looks like a network failure."""
        return ", ".join(
            f"{key} ({'local' if self._is_local(spec) else 'node ' + self._dial_host(spec)}"
            f":{spec.port}, logs in {self._log_dir})"
            for key, spec in sorted(pending.items())
        )

    def _is_healthy(self, client: httpx.Client, spec: ServerSpec) -> bool:
        return self._probe_health(client, spec) == "ok"

    def _probe_health(self, client: httpx.Client, spec: ServerSpec) -> str:
        """``ok``: 200; ``slow``: connected, but no answer within the client timeout
        (the API server event loop is busy); ``down``: connection refused or non-200."""
        try:
            resp = client.get(f"http://{self._dial_host(spec)}:{spec.port}/health")
            return "ok" if resp.status_code == 200 else "down"
        except (httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout):
            return "slow"
        except httpx.HTTPError:
            return "down"

    def _read_log_tail(self, key: str, lines: int = _LOG_TAIL_LINES) -> str:
        """The last ``lines`` lines of the server log, to embed into a startup error."""
        path = self._log_paths.get(key)
        if not path:
            return "<no log file>"
        try:
            with open(path, "r", errors="replace") as fh:
                return "".join(fh.readlines()[-lines:]).rstrip() or "<log empty>"
        except OSError as e:
            return f"<could not read log {path}: {e}>"

    # -- server state: request gate + state files for other nodes -------------

    def _set_state(self, key: str, state: str, reason: str = "") -> None:
        """Single point of state change for our own server: the gate (for this node's ModelClient) +
        the state file (for the rank 0 watchdog on another node). Always written together, otherwise one
        node would wait while another stops the swarm."""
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
        """Write the state atomically (tmp+rename): a reader on another node must not
        catch a half-written file. Time is wall clock: it is compared across nodes."""
        if not self._multi_node:
            return  # single node: no readers, no extra files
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
        """Read the state of a server owned by ANOTHER node. None: no file or
        a broken one (both mean "status unknown", see _check_remote)."""
        try:
            with open(self._state_path(key), "r") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def _abort_run(self, reason: str) -> None:
        """Stop the whole run. There is no point holding the GPUs: without the server the metrics would be
        invalid yet look plausible, and an explicit error beats silent corruption."""
        logger.error("STOPPING THE RUN: %s", reason)
        if not self._abort_on_death:
            logger.error("abort_on_death=False → continuing (tests only)")
            return
        os.kill(os.getpid(), signal.SIGTERM)

    # -- watchdog: runtime restart of crashed servers ------------------------

    def _start_watchdog(self) -> None:
        """Background thread: periodically checks that servers are alive and restarts
        the ones that crash at runtime (the vLLM engine dies, e.g. from a CUDA device-side assert
        in Qwen3.5 speculative decoding, and a restart fixes it). Startup stays fail-fast: we
        get here only after all servers came up once."""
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
            except Exception as exc:  # the watchdog must not die from its own error
                logger.error("watchdog: unexpected error %r", exc)

    def watchdog_tick(self) -> None:
        """One observation tick. Public so that tests can call it synchronously, without a thread."""
        for key in self._detect_broken_local():
            self._restart_one(key)
        self._heartbeat_local()
        if self._multi_node and self._my_rank == 0:
            self._check_remote()

    def _detect_broken_local(self) -> List[str]:
        """Keys of our servers that need a restart: dead and hung ones."""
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
        """Refresh ts in the state files of our servers. Without a heartbeat another node cannot tell
        "the server is restarting" (the file is alive, status restarting) from "the whole node died"
        (the file is frozen)."""
        if not self._multi_node:
            return
        for key, state in list(self._local_state.items()):
            self._write_state_file(key, state)

    def _check_remote(self) -> None:
        """Watch other nodes. We do not restart (they have their own watchdog), but we do not stay silent either."""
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
        """How many seconds we have been waiting for the remote ``key`` to restart (0: the clock starts now)."""
        now = time.monotonic()
        if not reset:
            self._remote_restart_since.pop(key, None)
            return 0.0
        started = self._remote_restart_since.setdefault(key, now)
        return now - started

    def _restart_one(self, key: str) -> None:
        """Restart one broken server."""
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
                self._procs.pop(key, None)  # remove it from monitoring so as not to spam the logs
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
        # Wait for the new process to be ready (with the same timeout as at startup).
        if self._wait_one_ready(spec):
            logger.info("[server:%s] restarted and ready", key)
            self._set_state(key, _ST_READY)
        else:
            logger.error("[server:%s] restart did not become healthy within %.0fs "
                         "(keeping the process, the next watchdog check will retry)",
                         key, self._startup_timeout_sec)

    def _wait_one_ready(self, spec: ServerSpec) -> bool:
        """Poll /health of one server until ready/dead/timeout. True: ready."""
        deadline = time.monotonic() + self._startup_timeout_sec
        with httpx.Client(timeout=5.0) as client:
            while time.monotonic() < deadline:
                if self._watchdog_stop.is_set():
                    return False
                proc = self._procs.get(spec.key)
                if proc is None or proc.poll() is not None:
                    return False  # died on startup again: hand control back to the watchdog loop
                if self._is_healthy(client, spec):
                    return True
                time.sleep(_HEALTH_POLL_INTERVAL_SEC)
        return False

    # -- teardown -------------------------------------------------------------

    def shutdown(self, *, grace_sec: float = 5.0) -> None:
        """Stops all servers: SIGTERM to the group → wait → SIGKILL. Idempotent."""
        # Stop the watchdog first, otherwise it would restart a server we are stopping.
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
