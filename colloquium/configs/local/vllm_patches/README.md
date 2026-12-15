# vLLM 补丁

对已安装 vLLM 的定点修复，针对没有它们就会崩溃或计算出错的模型。每个脚本都会在当前 Python 中找到 vLLM，
检查文件状态，并可以应用和回滚修复（带 `.orig` 备份）。

| 脚本 | 模型 | 修复内容 |
|---|---|---|
| [`glm52_int4_mla.py`](glm52_int4_mla.py) | GLM-5.2 Int4（`QuantTrio/GLM-5.2-Int4-Int8Mix`） | MLA 注意力中的 chunked prefill：输入 dtype 转换为 `kv_b_proj` 权重的 dtype |
| [`minimax_m3_topk.py`](minimax_m3_topk.py) | Hopper（H100 / H200）上的 MiniMax-M3 | 稀疏注意力 indexer 的 Triton 路径中 top-k 缓冲区的布局 |
| [`_common.py`](_common.py) | — | 公共逻辑：查找 site-packages，`--check` / `--apply` / `--revert` |

```bash
python glm52_int4_mla.py --check     # clean | patched | upstream | unknown
python glm52_int4_mla.py --apply     # 应用（备份放在文件旁边，后缀为 .orig）
python glm52_int4_mla.py --revert    # 从备份恢复
python glm52_int4_mla.py --apply --site-packages /path/to/site-packages   # 另一个环境中的 vLLM
```

状态：`clean` 表示原版 vLLM，可以应用补丁；`patched` 表示已经应用；`upstream` 表示你的 vLLM 版本已包含该修复，
不需要补丁；`unknown` 表示文件不符合任何一种状态（其他 vLLM 版本），脚本不会改动它。

[vLLM · Apache-2.0](https://github.com/vllm-project/vllm/blob/main/LICENSE)
