# vLLM patches

Targeted fixes to the installed vLLM for models that crash or compute incorrectly without them. Each script finds vLLM
in the current Python, checks the state of the files, and can apply and revert the fix (with a `.orig` backup).

| Script | Model | What it fixes |
|---|---|---|
| [`glm52_int4_mla.py`](glm52_int4_mla.py) | GLM-5.2 Int4 (`QuantTrio/GLM-5.2-Int4-Int8Mix`) | chunked prefill in MLA attention: the input dtype is cast to the dtype of the `kv_b_proj` weights |
| [`minimax_m3_topk.py`](minimax_m3_topk.py) | MiniMax-M3 on Hopper (H100 / H200) | top-k buffer layout in the Triton path of the sparse attention indexer |
| [`_common.py`](_common.py) | — | shared logic: finding site-packages, `--check` / `--apply` / `--revert` |

```bash
python glm52_int4_mla.py --check     # clean | patched | upstream | unknown
python glm52_int4_mla.py --apply     # apply (the backup goes next to the file, with the .orig suffix)
python glm52_int4_mla.py --revert    # restore from the backup
python glm52_int4_mla.py --apply --site-packages /path/to/site-packages   # vLLM in another environment
```

States: `clean` means stock vLLM, the patch can be applied; `patched` means it is already applied; `upstream` means your
vLLM version already has the fix and the patch is not needed; `unknown` means the file matches none of the states
(another vLLM version), and the script leaves it alone.

[vLLM · Apache-2.0](https://github.com/vllm-project/vllm/blob/main/LICENSE)
