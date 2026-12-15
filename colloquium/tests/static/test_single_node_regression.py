"""单节点：不带 --nodes、也没有 NODE_RANK / COLLOQUIUM_NODE_HOSTS 时，服务器以单节点模式运行。"""

from __future__ import annotations

import yaml

from colloquium.configs.config import ColloquiumSwarmConfig, ServerSpec
from colloquium.utils.server_manager import ServerManager, _build_vllm_command


def _load(path):
    return ColloquiumSwarmConfig(**yaml.safe_load(path.read_text()))


def _manager(cfg, **kw):
    """与 COLLOQUIUM_NODE_HOSTS 为空时 swarm.setup() 的做法相同。"""
    return ServerManager(cfg.servers, startup_timeout_sec=cfg.startup_timeout_sec,
                         log_dir="/tmp/colloquium_test_logs", watchdog=False, **kw)


def test_existing_configs_still_load(single_node_configs):
    assert single_node_configs, "no single-node configs found in configs/local"
    for path in single_node_configs:
        cfg = _load(path)
        assert cfg.servers, path.name


def test_node_rank_defaults_to_zero(single_node_configs):
    """node_rank 默认为 0：单节点配置可以省略该字段。"""
    for path in single_node_configs:
        for s in _load(path).servers:
            assert s.node_rank == 0, path.name


def test_endpoints_stay_localhost(single_node_configs):
    """没有节点映射时，地址为 spec.host，即 localhost。"""
    for path in single_node_configs:
        sm = _manager(_load(path))
        for key, url in sm.endpoints.items():
            assert url.startswith("http://localhost:"), (path.name, key, url)


def test_argv_binds_spec_host_not_all_interfaces(single_node_configs):
    """关键：单节点的 vLLM【绝不能】突然开始监听 0.0.0.0。"""
    for path in single_node_configs:
        for s in _load(path).servers:
            argv = _build_vllm_command(s)
            assert argv[argv.index("--host") + 1] == "localhost", path.name
            assert "0.0.0.0" not in argv, path.name


def test_argv_unchanged_by_multi_node_plumbing():
    """单节点模式下管理器构建的 argv 与“裸”调用构建器的结果完全相同。"""
    s = ServerSpec(model_path="some/model", port=8101, tensor_parallel_size=8,
                   extra_vllm_args={"kv-cache-dtype": "fp8"})
    sm = _manager(type("C", (), {"servers": [s], "startup_timeout_sec": 1})())
    bind = "0.0.0.0" if sm._multi_node else None
    assert bind is None, "single node → bind_host is not substituted"
    assert _build_vllm_command(s, bind_host=bind) == _build_vllm_command(s)


def test_not_multi_node_without_hosts(single_node_configs):
    sm = _manager(_load(single_node_configs[0]))
    assert sm._multi_node is False
    assert sm._my_rank == 0


def test_everything_is_local_without_hosts(single_node_configs):
    """所有 spec 都算作自有的 → start_all 会全部启动。"""
    cfg = _load(single_node_configs[0])
    sm = _manager(cfg)
    assert all(sm._is_local(s) for s in cfg.servers)


def test_remote_check_is_noop_without_hosts(single_node_configs):
    """单节点时，监视其他节点的逻辑甚至不应尝试访问网络。"""
    cfg = _load(single_node_configs[0])
    sm = _manager(cfg)
    sm._check_remote()   # 没有远程服务器 → 立即返回，不发 HTTP
    assert sm._remote_strikes == {}


def test_single_host_map_behaves_as_single_node():
    """只有一个主机的映射仍是单节点模式：bind 保持 localhost。"""
    s = ServerSpec(model_path="m", port=8101)
    sm = ServerManager([s], startup_timeout_sec=1, watchdog=False,
                       log_dir="/tmp/colloquium_test_logs", node_rank=0, node_hosts=["h0"])
    assert sm._multi_node is False
    assert sm.endpoints["m"] == "http://localhost:8101/v1"


def test_validator_accepts_all_zero_ranks():
    """单节点配置：所有 rank 都是 0，连续性校验器不应介入。"""
    cfg = ColloquiumSwarmConfig(
        swarm_class="colloquium.ColloquiumSwarm",
        servers=[dict(model_path=f"s{i}", port=8100 + i) for i in range(3)],
        roles={"writer": "s0"},
        routes={"trivial": dict(policy="TrivialPolicy", panel=[])},
        force_route="trivial",
    )
    assert {s.node_rank for s in cfg.servers} == {0}
