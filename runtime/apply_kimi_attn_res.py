#!/usr/bin/env python3
from __future__ import annotations

import ast
import os

import sglang

ROOT = os.path.dirname(sglang.__file__)
MARK = "# KIMI_ATTN_RES_SM121_PATCH"

def patch_file(rel: str, edits: list[tuple[str, str]]) -> None:
    path = os.path.join(ROOT, rel)
    src = open(path, "r", encoding="utf-8").read()
    if MARK in src:
        print(f"[kimi-attn-res] already patched: {rel}")
        return
    for old, new in edits:
        n = src.count(old)
        assert n == 1, f"[kimi-attn-res] anchor found {n}x in {rel}:\n{old[:240]}"
        src = src.replace(old, new, 1)
    src = f"{MARK}\n" + src
    ast.parse(src)
    open(path, "w", encoding="utf-8").write(src)
    print(f"[kimi-attn-res] patched {rel} ({len(edits)} edits)")

if os.environ.get("KIMI_FUSED_ATTN_RES", "1") != "0":
    patch_file(
        "srt/layers/attn_residual.py",
        [
            (
                "    if nvb == 0:\n        return prefix_sum\n    if _use_hip_fused(prefix_sum.shape[1], nvb):",
                "    if nvb == 0:\n        return prefix_sum\n"
                "    if (\n"
                "        prefix_sum.is_cuda\n"
                "        and prefix_sum.dtype == torch.bfloat16\n"
                "        and prefix_sum.shape[1] == 7168\n"
                "        and prefix_sum.stride(-1) == 1\n"
                "        and 1 <= nvb <= 8\n"
                "    ):\n"
                "        from sglang.srt.layers.quantization.jangt_kimi_k31 import get_jangt_ext\n"
                "        _cw = get_cw(score_proj, score_norm, dtype=torch.float32)\n"
                "        return get_jangt_ext().attn_res_sm121(\n"
                "            prefix_sum, None, bank, _cw, None, nvb, score_norm.variance_epsilon, 0.0, False\n"
                "        )[0]\n"
                "    if _use_hip_fused(prefix_sum.shape[1], nvb):",
            ),
            (
                "        block_residual = (\n            self.block_residual if rows is None else self.block_residual[rows]\n        )\n\n        fused_write = write and (",
                "        block_residual = (\n            self.block_residual if rows is None else self.block_residual[rows]\n        )\n"
                "        if (\n"
                "            hidden_states.is_cuda\n"
                "            and hidden_states.dtype == torch.bfloat16\n"
                "            and hidden_states.shape[1] == 7168\n"
                "            and hidden_states.stride(-1) == 1\n"
                "            and (prefix_sum is None or (prefix_sum.dtype == torch.bfloat16 and prefix_sum.stride(-1) == 1))\n"
                "            and 1 <= nvb <= 8\n"
                "        ):\n"
                "            from sglang.srt.layers.quantization.jangt_kimi_k31 import get_jangt_ext\n"
                "            _cw = get_cw(score_proj, score_norm, dtype=torch.float32)\n"
                "            _pa = hidden_states if prefix_sum is None else prefix_sum\n"
                "            _pb = None if prefix_sum is None else hidden_states\n"
                "            normed, prefix = get_jangt_ext().attn_res_sm121(\n"
                "                _pa,\n"
                "                _pb,\n"
                "                block_residual,\n"
                "                _cw,\n"
                "                out_norm.weight,\n"
                "                nvb,\n"
                "                score_norm.variance_epsilon,\n"
                "                out_norm.variance_epsilon,\n"
                "                write,\n"
                "            )\n"
                "            if write:\n"
                "                self._count_write(rows)\n"
                "            return normed, prefix\n\n        fused_write = write and (",
            ),
        ],
    )
