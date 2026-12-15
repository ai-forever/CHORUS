#!/usr/bin/env python3
"""vLLM patch for MiniMax-M3 on Hopper (H100/H200): top-k buffer layout in the indexer's Triton path."""

# Target snippets: vllm-project/vllm (Apache-2.0).
from _common import run

REPLACEMENTS = {
    "vllm/models/minimax_m3/common/indexer.py": [
        ("                d.max_decode_query_len,\n"
         "                out=buf,\n",
         "                d.max_decode_query_len,\n"
         "                out=buf[:nd].transpose(0, 1) if buf is not None else None,\n"),
        ("                out=buf[:, nd:, :] if buf is not None else None,\n",
         "                out=(\n"
         "                    buf[nd:num_tokens].transpose(0, 1)\n"
         "                    if buf is not None\n"
         "                    else None\n"
         "                ),\n"),
    ],
    "vllm/models/minimax_m3/common/sparse_attention.py": [
        ("                topk[:, :nd, :],\n", "                topk[:nd].transpose(0, 1),\n"),
        ("                topk[:, nd:num_tokens, :],\n", "                topk[nd:num_tokens].transpose(0, 1),\n"),
    ],
}
UPSTREAM = {
    "vllm/models/minimax_m3/common/indexer.py": "else buf.transpose(0, 1)",
    "vllm/models/minimax_m3/common/sparse_attention.py": "else topk_buffer[:num_tokens].transpose(0, 1)",
}

if __name__ == "__main__":
    raise SystemExit(run(__doc__, REPLACEMENTS, UPSTREAM))
