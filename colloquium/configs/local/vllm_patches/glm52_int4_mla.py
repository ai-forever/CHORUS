#!/usr/bin/env python3
"""vLLM patch for GLM-5.2 Int4 (QuantTrio/GLM-5.2-Int4-Int8Mix): chunked prefill in MLA."""

# Target snippets: vllm-project/vllm (Apache-2.0).
from _common import run

REPLACEMENTS = {
    "vllm/model_executor/layers/attention/mla_attention.py": [(
        "            ) and _kv_b_proj_w_dtype != torch.uint8:\n"
        "                kv_c_normed = kv_c_normed.to(self.kv_b_proj.weight.dtype)\n",
        "            ) and _kv_b_proj_w_dtype != torch.uint8:\n"
        "                kv_c_normed = kv_c_normed.to(_kv_b_proj_w_dtype)\n",
    )],
}
UPSTREAM = {"vllm/model_executor/layers/attention/mla_attention.py": "def _get_kv_b_proj_input_dtype("}

if __name__ == "__main__":
    raise SystemExit(run(__doc__, REPLACEMENTS, UPSTREAM))
