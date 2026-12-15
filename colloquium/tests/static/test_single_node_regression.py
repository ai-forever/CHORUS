"""Одна нода: без --nodes и без NODE_RANK / COLLOQUIUM_NODE_HOSTS сервер работает в одноузловом режиме."""

from __future__ import annotations

import yaml

from colloquium.configs.config import ColloquiumSwarmConfig, ServerSpec
from colloquium.utils.server_manager import ServerManager, _build_vllm_command


def _load(path):
    return ColloquiumSwarmConfig(**yaml.safe_load(path.read_text()))


def _manager(cfg, **kw):
    """Так же, как это делает swarm.setup() при пустом COLLOQUIUM_NODE_HOSTS."""
    return ServerManager(cfg.servers, startup_timeout_sec=cfg.startup_timeout_sec,
                         log_dir="/tmp/colloquium_test_logs", watchdog=False, **kw)


def test_existing_configs_still_load(single_node_configs):
    assert single_node_configs, "не нашлись одно-нодовые конфиги в configs/local"
    for path in single_node_configs:
        cfg = _load(path)
        assert cfg.servers, path.name


def test_node_rank_defaults_to_zero(single_node_configs):
    """По умолчанию node_rank = 0: в одноузловых конфигах поле можно не писать."""
    for path in single_node_configs:
        for s in _load(path).servers:
            assert s.node_rank == 0, path.name


def test_endpoints_stay_localhost(single_node_configs):
    """Без карты нод адрес — spec.host, т.е. localhost."""
    for path in single_node_configs:
        sm = _manager(_load(path))
        for key, url in sm.endpoints.items():
            assert url.startswith("http://localhost:"), (path.name, key, url)


def test_argv_binds_spec_host_not_all_interfaces(single_node_configs):
    """КРИТИЧНО: одно-нодовый vLLM НЕ должен внезапно начать слушать 0.0.0.0."""
    for path in single_node_configs:
        for s in _load(path).servers:
            argv = _build_vllm_command(s)
            assert argv[argv.index("--host") + 1] == "localhost", path.name
            assert "0.0.0.0" not in argv, path.name


def test_argv_unchanged_by_multi_node_plumbing():
    """argv, собранный менеджером в одно-нодовом режиме, идентичен «голому» вызову билдера."""
    s = ServerSpec(model_path="some/model", port=8101, tensor_parallel_size=8,
                   extra_vllm_args={"kv-cache-dtype": "fp8"})
    sm = _manager(type("C", (), {"servers": [s], "startup_timeout_sec": 1})())
    bind = "0.0.0.0" if sm._multi_node else None
    assert bind is None, "одна нода → bind_host не подменяется"
    assert _build_vllm_command(s, bind_host=bind) == _build_vllm_command(s)


def test_not_multi_node_without_hosts(single_node_configs):
    sm = _manager(_load(single_node_configs[0]))
    assert sm._multi_node is False
    assert sm._my_rank == 0


def test_everything_is_local_without_hosts(single_node_configs):
    """Все спеки считаются своими → start_all поднимет их все."""
    cfg = _load(single_node_configs[0])
    sm = _manager(cfg)
    assert all(sm._is_local(s) for s in cfg.servers)


def test_remote_check_is_noop_without_hosts(single_node_configs):
    """Наблюдение за чужими нодами при одной ноде не должно даже пытаться ходить по сети."""
    cfg = _load(single_node_configs[0])
    sm = _manager(cfg)
    sm._check_remote()   # нет удалённых → мгновенный выход, без HTTP
    assert sm._remote_strikes == {}


def test_single_host_map_behaves_as_single_node():
    """Карта из одного хоста — всё равно одно-нодовый режим: bind остаётся localhost."""
    s = ServerSpec(model_path="m", port=8101)
    sm = ServerManager([s], startup_timeout_sec=1, watchdog=False,
                       log_dir="/tmp/colloquium_test_logs", node_rank=0, node_hosts=["h0"])
    assert sm._multi_node is False
    assert sm.endpoints["m"] == "http://localhost:8101/v1"


def test_validator_accepts_all_zero_ranks():
    """Одно-нодовый конфиг: все ранги 0 — валидатор непрерывности не должен мешать."""
    cfg = ColloquiumSwarmConfig(
        swarm_class="colloquium.ColloquiumSwarm",
        servers=[dict(model_path=f"s{i}", port=8100 + i) for i in range(3)],
        roles={"writer": "s0"},
        routes={"trivial": dict(policy="TrivialPolicy", panel=[])},
        force_route="trivial",
    )
    assert {s.node_rank for s in cfg.servers} == {0}
