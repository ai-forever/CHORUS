"""ServerManager: поднять N vLLM-серверов (`vllm serve`), дождаться готовности,
надёжно потушить.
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
_LOG_TAIL_LINES = 60  # сколько последних строк лога подмешивать в текст ошибки старта
_WATCHDOG_POLL_INTERVAL_SEC = 15.0  # как часто вотчдог проверяет живость серверов
_MAX_RESTARTS = 10  # потолок перезапусков одного сервера (бэкстоп от вечного флапа)
_REMOTE_DEATH_STRIKES = 40
_LOCAL_HANG_STRIKES = 8
_PEER_STATE_STALE_SEC = 90.0

# Состояния сервера — общий словарь с server_gate (там же их семантика).
_ST_READY = server_gate.READY
_ST_RESTARTING = server_gate.RESTARTING
_ST_DEAD = server_gate.DEAD


def _vllm_executable() -> str:
    """Путь к ``vllm``-бинарю. Сервер запускается как ``<env>/bin/python server.py``
    без ``conda activate``, поэтому ``<env>/bin`` может НЕ быть в PATH — а голый
    ``"vllm"`` тогда не находится (FileNotFoundError). vllm-скрипт лежит рядом с
    текущим интерпретатором, поэтому резолвим относительно ``sys.executable``;
    фолбэк — PATH, затем голое имя (пусть Popen сам ругнётся понятно)."""
    candidate = os.path.join(os.path.dirname(sys.executable), "vllm")
    if os.path.exists(candidate):
        return candidate
    return shutil.which("vllm") or "vllm"


def _find_conda_sh() -> Optional[str]:
    """Найти ``conda.sh`` (определяет shell-функцию ``conda``). Из ``CONDA_EXE``,
    затем известные базовые пути. None — если не нашли (тогда без активации)."""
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
    """Обернуть запуск vllm в ``conda activate`` env текущего интерпретатора."""
    conda_sh = _find_conda_sh()
    if conda_sh is None:
        logger.warning("conda.sh не найден — запускаю vllm без активации env "
                       "(возможны сбои FlashInfer JIT: nvcc/GLIBCXX)")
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
    """Собрать argv для ``vllm serve`` из ServerSpec (без shell — список аргументов)."""
    cmd: List[str] = [
        _vllm_executable(), "serve", spec.model_path,
        "--host", bind_host or spec.host,
        "--port", str(spec.port),
        "--served-model-name", spec.key,
        "--tensor-parallel-size", str(spec.tensor_parallel_size),
        "--dtype", spec.dtype,
        "--seed", "0",  # перезаписывается per-request seed'ом из swarm конфига
    ]
    if spec.data_parallel_size > 1:
        cmd += ["--data-parallel-size", str(spec.data_parallel_size)]
    backend = spec.guided_backend_override or structured_backend
    if backend:
        # vLLM 0.23: backend структурного вывода — серверный (per-request его не передать).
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
            # напр. --speculative-config '{"method": "mtp", ...}' / --limit-mm-per-prompt '{"image":0}'
            cmd += [flag, json.dumps(value)]
        else:
            cmd += [flag, str(value)]
    return cmd


class ServerManager:
    """Владеет жизненным циклом всех vLLM-серверов swarm'а."""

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
        self._local_strikes: Dict[str, int] = {}  # неудачные /health ЖИВОГО процесса подряд
        self._slow_health_strikes = slow_health_strikes
        self._local_slow_strikes: Dict[str, int] = {}
        self._remote_restart_since: Dict[str, float] = {}  # когда начали ждать чужой рестарт
        self._validate_topology()
        self._log_dir = log_dir or tempfile.mkdtemp(prefix="colloquium_vllm_logs_")
        self._procs: Dict[str, subprocess.Popen] = {}
        self._endpoints: Dict[str, str] = {}
        self._log_paths: Dict[str, str] = {}
        self._attempts: Dict[str, int] = {}  # key -> номер текущего (пере)запуска (для имени лога)
        # Лок защищает _procs/_attempts от гонки вотчдог-потока с shutdown() из главного.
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
                "топология: мой ранг %d из %d, хосты %s; локальные: %s; удалённые: %s",
                self._my_rank, len(self._node_hosts), self._node_hosts, local, remote,
            )

    def _validate_topology(self) -> None:
        """Отловить рассогласование конфига и окружения СРАЗУ, а не health-таймаутом через час."""
        max_rank = max((s.node_rank for s in self._specs), default=0)
        if max_rank > 0 and not self._multi_node:
            offenders = sorted(s.key for s in self._specs if s.node_rank != 0)
            raise ValueError(
                f"серверы {offenders} требуют node_rank>0, но карта нод не задана "
                f"(COLLOQUIUM_NODE_HOSTS пуста или из одного хоста) — запуск одно-нодовый",
            )
        if self._multi_node and max_rank >= len(self._node_hosts):
            raise ValueError(
                f"node_rank={max_rank} вне карты нод (хостов {len(self._node_hosts)}: "
                f"{self._node_hosts}) — конфиг просит больше нод, чем задано в COLLOQUIUM_NODE_HOSTS",
            )

    def _is_local(self, spec: ServerSpec) -> bool:
        """Спавним ли мы этот сервер сами (иначе он на чужой ноде и мы только звоним)."""
        return not self._multi_node or spec.node_rank == self._my_rank

    def _dial_host(self, spec: ServerSpec) -> str:
        """Адрес, по которому МЫ обращаемся к серверу."""
        if self._is_local(spec):
            return "localhost" if self._multi_node else spec.host
        return self._node_hosts[spec.node_rank]

    @property
    def endpoints(self) -> Dict[str, str]:
        """``model_key -> http://host:port/v1`` (известны сразу после конструктора)."""
        return dict(self._endpoints)

    # -- старт ----------------------------------------------------------------

    def start_all(self) -> Dict[str, str]:
        """Спавнит СВОИ серверы и блокируется до готовности."""
        queues: Dict[object, Deque[ServerSpec]] = defaultdict(deque)
        for index, spec in enumerate(self._specs):
            if not self._is_local(spec):
                continue  # чужая нода поднимает сама; ранг 0 дождётся ниже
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
        """(Пере)запустить сервер. Лог — отдельный файл на попытку: ``<key>.<N>.log``.
        Endpoint (host:port) при перезапуске не меняется → клиент ModelClient'а валиден без
        пересборки. Из вотчдога вызывается под self._lock; в start_all — до старта
        вотчдог-потока."""
        key = spec.key
        existing = self._procs.get(key)
        if existing is not None and existing.poll() is None:
            raise ValueError(f"server '{key}' already running (replicas задавать через явный model_key)")
        # В мульти-ноде слушаем 0.0.0.0: с localhost чужая нода не дозвонилась бы.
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
        env.update(spec_env)  # напр. VLLM_USE_DEEP_GEMM=0, CUDA_HOME=...

        launch_cmd = _wrap_with_conda_activate(cmd)

        attempt = self._attempts.get(key, 0)
        self._attempts[key] = attempt + 1
        os.makedirs(self._log_dir, exist_ok=True)  # каталог vllm/ уже включён вызывающим
        # Лог на попытку: <key>.0.log при первом старте, <key>.1.log при первом рестарте, …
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
            start_new_session=True,  # своя process group → killpg при teardown
        )
        log_handle.close()  # дескриптор унаследован дочерним процессом; родителю не нужен
        self._procs[key] = proc
        self._set_state(key, _ST_RESTARTING, f"запуск (попытка {attempt})")

    # -- готовность -----------------------------------------------------------

    def _wait_all_ready(self) -> None:
        """Ждать готовности серверов. Область ожидания зависит от ранга."""
        deadline = time.monotonic() + self._startup_timeout_sec
        keys = {
            s.key for s in self._specs
            if self._my_rank == 0 or self._is_local(s)
        }
        self._wait_ready_keys(keys, deadline)

    def _wait_ready_keys(self, keys: Set[str], deadline: float) -> None:
        """Ждать ``/health`` перечисленных ключей: одна «волна» локального старта либо
        чужие серверы (ранг 0). Область ожидания задаёт start_all — воркер ждёт только
        свои волны, ранг 0 в конце дожидается ещё и удалённых."""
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
                        self._set_state(key, _ST_DEAD, f"упал на старте (code {proc.returncode})")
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
        """Кто не поднялся, и где его искать. Без хоста удалённый таймаут неотличим от сбоя сети."""
        return ", ".join(
            f"{key} ({'локальный' if self._is_local(spec) else 'нода ' + self._dial_host(spec)}"
            f":{spec.port}, логи в {self._log_dir})"
            for key, spec in sorted(pending.items())
        )

    def _is_healthy(self, client: httpx.Client, spec: ServerSpec) -> bool:
        return self._probe_health(client, spec) == "ok"

    def _probe_health(self, client: httpx.Client, spec: ServerSpec) -> str:
        """``ok`` — 200; ``slow`` — соединение есть, но ответа нет за таймаут клиента
        (event loop API-сервера занят); ``down`` — отказ соединения или не-200."""
        try:
            resp = client.get(f"http://{self._dial_host(spec)}:{spec.port}/health")
            return "ok" if resp.status_code == 200 else "down"
        except (httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout):
            return "slow"
        except httpx.HTTPError:
            return "down"

    def _read_log_tail(self, key: str, lines: int = _LOG_TAIL_LINES) -> str:
        """Последние ``lines`` строк лога сервера — для встраивания в текст ошибки старта."""
        path = self._log_paths.get(key)
        if not path:
            return "<no log file>"
        try:
            with open(path, "r", errors="replace") as fh:
                return "".join(fh.readlines()[-lines:]).rstrip() or "<log empty>"
        except OSError as e:
            return f"<could not read log {path}: {e}>"

    # -- состояние серверов: гейт запросов + state-файлы для чужих нод -------

    def _set_state(self, key: str, state: str, reason: str = "") -> None:
        """Единая точка смены состояния своего сервера: гейт (для ModelClient'а этой ноды) +
        state-файл (для вотчдога ранга 0 на другой ноде). Пишем всегда вместе, иначе одна
        нода будет ждать, а другая — останавливать сварм."""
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
        """Записать состояние атомарно (tmp+rename): читатель на другой ноде не должен
        поймать полуфайл. Время — wall clock: сравнивать его придётся между нодами."""
        if not self._multi_node:
            return  # одна нода — читателей нет, лишних файлов не плодим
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
            logger.warning("[server:%s] не смог записать state-файл: %s", key, e)

    def _read_peer_state(self, key: str) -> Optional[Dict[str, object]]:
        """Прочитать состояние сервера, которым владеет ДРУГАЯ нода. None — файла нет либо
        он битый (обе ситуации трактуем как «статус неизвестен», см. _check_remote)."""
        try:
            with open(self._state_path(key), "r") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def _abort_run(self, reason: str) -> None:
        """Погасить весь замер. Держать GPU дальше смысла нет: без сервера метрики были бы
        невалидны, но выглядели бы правдоподобно — явная ошибка лучше тихой порчи."""
        logger.error("ГАСИМ ПРОГОН: %s", reason)
        if not self._abort_on_death:
            logger.error("abort_on_death=False → продолжаю (только для тестов)")
            return
        os.kill(os.getpid(), signal.SIGTERM)

    # -- вотчдог: рантайм-перезапуск упавших серверов ------------------------

    def _start_watchdog(self) -> None:
        """Фоновый поток: периодически проверяет живость серверов и перезапускает
        упавшие во время работы (vLLM-движок умирает, напр. от CUDA device-side assert
        на спекулятивке Qwen3.5 — лечится рестартом). Стартап остаётся fail-fast: сюда
        попадаем только после того, как все серверы один раз поднялись."""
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
            except Exception as exc:  # вотчдог не имеет права умереть от своей же ошибки
                logger.error("вотчдог: непредвиденная ошибка %r", exc)

    def watchdog_tick(self) -> None:
        """Один такт наблюдения. Публичный, чтобы тесты дёргали его синхронно, без потока."""
        for key in self._detect_broken_local():
            self._restart_one(key)
        self._heartbeat_local()
        if self._multi_node and self._my_rank == 0:
            self._check_remote()

    def _detect_broken_local(self) -> List[str]:
        """Ключи своих серверов, требующих перезапуска: умерших и зависших."""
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
                self._set_state(key, _ST_RESTARTING, f"процесс умер (code {proc.returncode})")
                broken.append(key)
        if not probe:
            return broken
        with httpx.Client(timeout=30.0) as client:
            for key in probe:
                status = self._probe_health(client, self._specs_by_key[key])
                if status == "ok":
                    if self._local_strikes.pop(key, 0) | self._local_slow_strikes.pop(key, 0):
                        logger.info("[server:%s] снова отвечает на /health", key)
                    continue
                if status == "slow" and self._slow_health_strikes is not None:
                    counter, limit = self._local_slow_strikes, self._slow_health_strikes
                    strikes = counter.get(key, 0) + 1
                    logger.warning("[server:%s] /health не ответил за таймаут (%d/%d) — "
                                   "API-сервер занят, процесс принимает соединения",
                                   key, strikes, limit)
                    reason = f"таймаут /health {strikes} проверок подряд"
                else:
                    counter, limit = self._local_strikes, _LOCAL_HANG_STRIKES
                    strikes = counter.get(key, 0) + 1
                    logger.error("[server:%s] процесс ЖИВ, но /health не отвечает (%d/%d) — "
                                 "вероятно, движок мёртв (рантайм-OOM), а процесс висит",
                                 key, strikes, limit)
                    reason = f"нет /health {strikes} проверок подряд"
                counter[key] = strikes
                if strikes < limit:
                    continue
                self._local_strikes.pop(key, None)
                self._local_slow_strikes.pop(key, None)
                self._set_state(key, _ST_RESTARTING, f"зависший процесс ({reason})")
                logger.error("[server:%s] считаю зависшим → гашу группу и перезапускаю", key)
                self._terminate_group(key, procs[key], 5.0)
                try:
                    procs[key].wait(timeout=10)
                except subprocess.TimeoutExpired:
                    logger.error("[server:%s] не умер даже после SIGKILL — перезапуск отложен", key)
                    continue
                broken.append(key)
        return broken

    def _heartbeat_local(self) -> None:
        """Обновить ts в state-файлах своих серверов. Без heartbeat'а чужая нода не отличит
        «сервер перезапускается» (файл живой, статус restarting) от «нода умерла целиком»
        (файл замер)."""
        if not self._multi_node:
            return
        for key, state in list(self._local_state.items()):
            self._write_state_file(key, state)

    def _check_remote(self) -> None:
        """Наблюдать за чужими нодами. Не рестартим — там свой вотчдог; но и не молчим."""
        remote = [s for s in self._specs if not self._is_local(s)]
        if not remote:
            return
        with httpx.Client(timeout=30.0) as client:
            for spec in remote:
                key = spec.key
                if self._is_healthy(client, spec):
                    if self._remote_strikes.pop(key, 0):
                        logger.info("[server:%s] удалённый снова здоров (нода %s)",
                                    key, self._dial_host(spec))
                    if self.gate is not None:
                        self.gate.mark_ready(key)
                    continue
                peer = self._read_peer_state(key)
                peer_state = str(peer.get("state")) if peer else None
                age = (time.time() - float(peer.get("ts", 0.0))) if peer else None

                if peer_state == _ST_DEAD:
                    if self.gate is not None:
                        self.gate.mark_dead(key, f"нода {self._dial_host(spec)}: "
                                                 f"{peer.get('reason') or 'dead'}")
                    self._remote_strikes.pop(key, None)
                    self._abort_run(
                        f"[server:{key}] владелец (нода {self._dial_host(spec)}) сообщил DEAD "
                        f"({peer.get('reason') or 'без причины'}) — восстановление исчерпано. "
                        f"Логи его vLLM в общем {self._log_dir}",
                    )
                    return

                if peer_state == _ST_RESTARTING and age is not None and age <= _PEER_STATE_STALE_SEC:
                    if self.gate is not None:
                        self.gate.mark_restarting(
                            key, f"нода {self._dial_host(spec)} перезапускает сервер: "
                                 f"{peer.get('reason') or 'рестарт'}",
                        )
                    waited = self._remote_restart_wait(key)
                    logger.warning("[server:%s] удалённый перезапускается на ноде %s (%s), "
                                   "жду %.0f/%.0f с — запросы к нему стоят в гейте",
                                   key, self._dial_host(spec), peer.get("reason") or "рестарт",
                                   waited, self._startup_timeout_sec)
                    if waited > self._startup_timeout_sec:
                        self._abort_run(
                            f"[server:{key}] перезапуск на ноде {self._dial_host(spec)} длится "
                            f"{waited:.0f} с > startup_timeout_sec ({self._startup_timeout_sec:.0f}) "
                            f"— считаю невосстановимым",
                        )
                        return
                    continue

                self._remote_restart_wait(key, reset=False)
                strikes = self._remote_strikes.get(key, 0) + 1
                self._remote_strikes[key] = strikes
                if self.gate is not None:
                    self.gate.mark_restarting(key, f"нода {self._dial_host(spec)} не отвечает")
                logger.error(
                    "[server:%s] удалённый НЕ отвечает на /health (нода %s:%d), попытка %d/%d; "
                    "state-файл: %s (возраст %s) — вероятно, его нода умерла целиком",
                    key, self._dial_host(spec), spec.port, strikes, _REMOTE_DEATH_STRIKES,
                    peer_state or "нет", f"{age:.0f} с" if age is not None else "—",
                )
                if strikes >= _REMOTE_DEATH_STRIKES and self._abort_on_remote_death:
                    if self.gate is not None:
                        self.gate.mark_dead(key, f"нода {self._dial_host(spec)} потеряна")
                    self._abort_run(
                        f"[server:{key}] удалённый сервер потерян окончательно "
                        f"({strikes} проверок × {_WATCHDOG_POLL_INTERVAL_SEC:.0f}s) — без него "
                        f"метрики были бы невалидны, но выглядели бы правдоподобно. "
                        f"Логи его vLLM в общем {self._log_dir}",
                    )
                    return

    def _remote_restart_wait(self, key: str, *, reset: bool = True) -> float:
        """Сколько секунд мы уже ждём рестарт удалённого ``key`` (0 — отсчёт начался сейчас)."""
        now = time.monotonic()
        if not reset:
            self._remote_restart_since.pop(key, None)
            return 0.0
        started = self._remote_restart_since.setdefault(key, now)
        return now - started

    def _restart_one(self, key: str) -> None:
        """Перезапустить один сломанный сервер."""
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
                self._procs.pop(key, None)  # снимаем из мониторинга, чтобы не спамить логи
            else:
                try:
                    self._spawn(spec)
                except Exception as exc:
                    logger.error("[server:%s] restart spawn failed: %r", key, exc)
                    self._set_state(key, _ST_DEAD, f"перезапуск не стартовал: {exc!r}")
                    capped = True
        if capped:
            logger.error("[server:%s] сломан (code %s), восстановление исчерпано (%d/%d "
                         "перезапусков); log tail:\n%s",
                         key, code, restarts_done, _MAX_RESTARTS, tail)
            self._set_state(key, _ST_DEAD,
                            f"исчерпан лимит перезапусков ({restarts_done}/{_MAX_RESTARTS})")
            self._abort_run(f"[server:{key}] не поднимается после {restarts_done} перезапусков "
                            f"— дальше держать GPU незачем")
            return
        logger.error("[server:%s] DIED at runtime (code %s) → restarting (%d/%d); last log lines:\n%s",
                     key, code, restarts_done + 1, _MAX_RESTARTS, tail)
        # Дождаться готовности нового процесса (с тем же таймаутом, что и на старте).
        if self._wait_one_ready(spec):
            logger.info("[server:%s] restarted and ready", key)
            self._set_state(key, _ST_READY)
        else:
            logger.error("[server:%s] restart did not become healthy within %.0fs "
                         "(оставляем процесс, следующая проверка вотчдога повторит)",
                         key, self._startup_timeout_sec)

    def _wait_one_ready(self, spec: ServerSpec) -> bool:
        """Поллинг /health одного сервера до готовности/смерти/таймаута. True — готов."""
        deadline = time.monotonic() + self._startup_timeout_sec
        with httpx.Client(timeout=5.0) as client:
            while time.monotonic() < deadline:
                if self._watchdog_stop.is_set():
                    return False
                proc = self._procs.get(spec.key)
                if proc is None or proc.poll() is not None:
                    return False  # снова умер на старте — вернём управление циклу вотчдога
                if self._is_healthy(client, spec):
                    return True
                time.sleep(_HEALTH_POLL_INTERVAL_SEC)
        return False

    # -- teardown -------------------------------------------------------------

    def shutdown(self, *, grace_sec: float = 5.0) -> None:
        """Гасит все серверы: SIGTERM группе → ожидание → SIGKILL. Идемпотентно."""
        # Сначала тормозим вотчдог, иначе он перезапустит сервер, который мы гасим.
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
