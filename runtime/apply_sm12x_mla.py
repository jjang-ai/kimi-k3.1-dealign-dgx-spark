#!/usr/bin/env python3
from __future__ import annotations

import ast
import os

import sglang

ROOT = os.path.dirname(sglang.__file__)
MARK = "# HY4_SM12X_MLA_PATCH"

def patch(rel: str, edits: list[tuple]) -> None:
    path = os.path.join(ROOT, rel)
    src = open(path).read()
    if MARK in src:
        print(f"[sm12x-mla] already patched: {rel}")
        return
    for item in edits:
        old, new = item[0], item[1]
        expected = item[2] if len(item) > 2 else 1
        n = src.count(old)
        assert n == expected, f"[sm12x-mla] anchor found {n}x (expected {expected}) in {rel}:\n{old[:240]}"
        src = src.replace(old, new)
    src = f"{MARK}\n" + src
    ast.parse(src)
    open(path, "w").write(src)
    print(f"[sm12x-mla] patched {rel} ({len(edits)} edits)")

                                                                             
                                                                              
                                                                             
patch(
    "kernels/ops/attention/dsa/triton_sparse_mla_prefill.py",
    [
        (
            """    o_ptr,
    sm_scale,
    topk,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    D_QK: tl.constexpr,
    D_V: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IDX64: tl.constexpr,
):""",
            """    o_ptr,
    sink_ptr,
    sm_scale,
    topk,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    D_QK: tl.constexpr,
    D_V: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IDX64: tl.constexpr,
    HAS_SINK: tl.constexpr,
    KV_STRIDE: tl.constexpr,
    KV_MODE: tl.constexpr,
):""",
        ),
        (
            """        kb = kv_ptr + row[:, None] * D_QK
        kv_main = tl.load(kb + dv[None, :], mask=valid[:, None], other=0.0)
        kv_tail = tl.load(kb + (D_V + dt)[None, :], mask=valid[:, None], other=0.0)

        qk = tl.dot(q_main, tl.trans(kv_main))
        qk = tl.dot(q_tail, tl.trans(kv_tail), qk) * sm_scale
        qk = tl.where(valid[None, :], qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(kv_main.dtype), kv_main)
        m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc = acc * (1.0 / l_safe[:, None])
    tl.store(
        o_ptr + t64 * H * D_V + h[:, None] * D_V + dv[None, :],""",
            """        kb = kv_ptr + row[:, None] * KV_STRIDE
        if KV_MODE == 0:
            # Standard BF16 [S, 576]
            kv_main = tl.load(kb + dv[None, :], mask=valid[:, None], other=0.0)
            kv_tail = tl.load(kb + (D_V + dt)[None, :], mask=valid[:, None], other=0.0)
        elif KV_MODE == 1:
            # Raw FP8 e4m3 [S, 576]: cast on-the-fly to BF16 in registers
            kv_main = tl.load(kb + dv[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
            kv_tail = tl.load(kb + (D_V + dt)[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
        else:
            # fp8_ds_mla scaled layout [S, 656] viewed as float8e4nv (1 B/elem):
            #   [0..D_V): FP8 NoPE, [D_V..D_V+16): 4x FP32 tile scales, [D_V+16..): BF16 RoPE
            nope_f32 = tl.load(kb + dv[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
            scale_base = (kb + D_V).to(tl.pointer_type(tl.float32))
            scales = tl.load(scale_base + (dv // 128)[None, :], mask=valid[:, None], other=0.0)
            kv_main = (nope_f32 * scales).to(tl.bfloat16)
            rope_base = (kb + D_V + (D_V // 128) * 4).to(tl.pointer_type(tl.bfloat16))
            kv_tail = tl.load(rope_base + dt[None, :], mask=valid[:, None], other=0.0)

        qk = tl.dot(q_main, tl.trans(kv_main))
        qk = tl.dot(q_tail, tl.trans(kv_tail), qk) * sm_scale
        qk = tl.where(valid[None, :], qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kv_main)
        m_i = m_new

    if HAS_SINK:
        # Sink adds e^{sink} to the denominator only (no value row).
        s = tl.load(sink_ptr + h, mask=hmask, other=-float("inf")).to(tl.float32)
        m_fin = tl.maximum(m_i, s)
        m_fin = tl.where(m_fin == -float("inf"), 0.0, m_fin)
        a = tl.exp(m_i - m_fin)
        l_i = l_i * a + tl.exp(s - m_fin)
        acc = acc * a[:, None]
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc = acc * (1.0 / l_safe[:, None])
    tl.store(
        o_ptr + t64 * H * D_V + h[:, None] * D_V + dv[None, :],""",
        ),
        (
            """    union_config=None,
    int64_indexing=None,
):""",
            """    union_config=None,
    int64_indexing=None,
    attn_sink=None,
):""",
        ),
        (
            """    if kv.dtype != torch.bfloat16:
        # An FP8 pool that reaches this entry (the PAGED transform leaves it
        # packed) would otherwise fail in Triton compile or read fp8 bytes at a
        # 576-element stride.
        raise TypeError(
            f"sparse_mla_prefill needs a bf16 KV cache, got {kv.dtype}; "
            "dequantize the pool first."
        )""",
            """    kv_stride = kv.shape[-1]
    if kv.dtype == torch.bfloat16:
        kv_mode = 0
    elif kv.dtype in (torch.uint8, torch.float8_e4m3fn):
        if kv.dtype == torch.uint8:
            kv = kv.view(torch.float8_e4m3fn)
        kv_mode = 1 if kv_stride == d_qk else 2
    else:
        raise TypeError(
            f"sparse_mla_prefill needs bf16 or fp8_e4m3/uint8 KV cache, got {kv.dtype}"
        )""",
        ),
        (
            """    if union in (2, 4) and _union_path(""",
            """    if attn_sink is not None:
        attn_sink = attn_sink.to(torch.float32).contiguous()
        assert attn_sink.shape == (h,), (attn_sink.shape, h)
    if union in (2, 4) and _union_path(""",
        ),
        (
            """    U_STRIDE,
    H: tl.constexpr,
    G: tl.constexpr,
    D_QK: tl.constexpr,
    D_V: tl.constexpr,
    BLOCK_N: tl.constexpr,
):""",
            """    U_STRIDE,
    sink_ptr,
    H: tl.constexpr,
    G: tl.constexpr,
    D_QK: tl.constexpr,
    D_V: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_SINK: tl.constexpr,
    KV_STRIDE: tl.constexpr,
    KV_MODE: tl.constexpr,
):""",
        ),
        (
            """        kb = kv_ptr + row * D_QK
        kv_main = tl.load(kb[:, None] + dv[None, :], mask=valid[:, None], other=0.0)
        kv_tail = tl.load(
            kb[:, None] + (D_V + dt)[None, :], mask=valid[:, None], other=0.0
        )

        qk = tl.dot(q_main, tl.trans(kv_main))
        qk = tl.dot(q_tail, tl.trans(kv_tail), qk) * sm_scale
        sel = ((bits[None, :] >> tok_of_row[:, None]) & 1) != 0
        qk = tl.where(sel & valid[None, :], qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(kv_main.dtype), kv_main)
        m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)""",
            """        kb = kv_ptr + row * KV_STRIDE
        if KV_MODE == 0:
            kv_main = tl.load(kb[:, None] + dv[None, :], mask=valid[:, None], other=0.0)
            kv_tail = tl.load(
                kb[:, None] + (D_V + dt)[None, :], mask=valid[:, None], other=0.0
            )
        elif KV_MODE == 1:
            kv_main = tl.load(kb[:, None] + dv[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
            kv_tail = tl.load(
                kb[:, None] + (D_V + dt)[None, :], mask=valid[:, None], other=0.0
            ).to(tl.bfloat16)
        else:
            nope_f32 = tl.load(kb[:, None] + dv[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
            scale_base = (kb[:, None] + D_V).to(tl.pointer_type(tl.float32))
            scales = tl.load(scale_base + (dv // 128)[None, :], mask=valid[:, None], other=0.0)
            kv_main = (nope_f32 * scales).to(tl.bfloat16)
            rope_base = (kb[:, None] + D_V + (D_V // 128) * 4).to(tl.pointer_type(tl.bfloat16))
            kv_tail = tl.load(rope_base + dt[None, :], mask=valid[:, None], other=0.0)

        qk = tl.dot(q_main, tl.trans(kv_main))
        qk = tl.dot(q_tail, tl.trans(kv_tail), qk) * sm_scale
        sel = ((bits[None, :] >> tok_of_row[:, None]) & 1) != 0
        qk = tl.where(sel & valid[None, :], qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kv_main)
        m_i = m_new

    if HAS_SINK:
        head_of_row = r % H
        s = tl.load(sink_ptr + head_of_row).to(tl.float32)
        m_fin = tl.maximum(m_i, s)
        m_fin = tl.where(m_fin == -float("inf"), 0.0, m_fin)
        a = tl.exp(m_i - m_fin)
        l_i = l_i * a + tl.exp(s - m_fin)
        acc = acc * a[:, None]
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)""",
        ),
        (
            """def _union_path(*, q, kv, indices, sm_scale, d_v, out, G, union_config):""",
            """def _union_path(*, q, kv, indices, sm_scale, d_v, out, G, union_config, attn_sink=None, kv_stride=576, kv_mode=0):""",
        ),
        (
            """                U_STRIDE,
                H=h,
                G=G,
                D_QK=d_qk,
                D_V=d_v,
                BLOCK_N=bn_try,
                num_warps=warps,
                num_stages=ns_try,
            )""",
            """                U_STRIDE,
                attn_sink if attn_sink is not None else out,
                H=h,
                G=G,
                D_QK=d_qk,
                D_V=d_v,
                BLOCK_N=bn_try,
                HAS_SINK=attn_sink is not None,
                KV_STRIDE=kv_stride,
                KV_MODE=kv_mode,
                num_warps=warps,
                num_stages=ns_try,
            )""",
        ),
        (
            """            out=out[T_main:],
            union=0,
        )""",
            """            out=out[T_main:],
            union=0,
            attn_sink=attn_sink,
        )""",
        ),
        (
            """        G=union,
        union_config=union_config,
    ):""",
            """        G=union,
        union_config=union_config,
        attn_sink=attn_sink,
        kv_stride=kv_stride,
        kv_mode=kv_mode,
    ):""",
        ),
        (
            """    if int64_indexing is None:
        idx64 = kv.shape[0] > (2**31 - 1 - (d_qk - 1)) // d_qk""",
            """    if int64_indexing is None:
        idx64 = kv.shape[0] > (2**31 - 1 - (kv_stride - 1)) // kv_stride""",
        ),
        (
            """                topk_length,
                out,
                sm_scale,
                topk,
                H=h,
                BLOCK_H=block_h,
                D_QK=d_qk,
                D_V=d_v,
                BLOCK_N=bn_try,
                num_warps=warps,
                num_stages=ns_try,
                IDX64=idx64,
            )""",
            """                topk_length,
                out,
                attn_sink if attn_sink is not None else out,
                sm_scale,
                topk,
                H=h,
                BLOCK_H=block_h,
                D_QK=d_qk,
                D_V=d_v,
                BLOCK_N=bn_try,
                num_warps=warps,
                num_stages=ns_try,
                IDX64=idx64,
                HAS_SINK=attn_sink is not None,
                KV_STRIDE=kv_stride,
                KV_MODE=kv_mode,
            )""",
        ),
    ],
)

                                                                             
                                                                                         
                                                                             
patch(
    "kernels/ops/attention/dsa/triton_sparse_mla_decode.py",
    [
        (
            """    BLOCK_H = 16
    BLOCK_K = _sparse_mla_block_k(kv)""",
            """    BLOCK_H = 16
    BLOCK_K = _sparse_mla_block_k(kv)
    if kv.is_cuda and torch.cuda.get_device_capability(kv.device)[0] == 12:
        # SM12.0/SM12.1 max shared memory is 101,376 B (vs 232 KB on SM90/SM100);
        # BLOCK_K=64 with num_stages=2 requires 110,336 B -> clamp to 32 (55 KB, pipelined!).
        BLOCK_K = min(BLOCK_K, 32)""",
        ),
    ],
)

                                                                             
                                                                             
                                                                             
patch(
    "srt/layers/attention/dsa_backend.py",
    [
                                                                                                      
        (
            '''        """`q_parts` (q_nope, q_rope) replaces `q_all`: the concatenation is then
        written straight into the head-padded query when padding is needed."""
''',
            '''        """`q_parts` (q_nope, q_rope) replaces `q_all`: the concatenation is then
        written straight into the head-padded query when padding is needed."""
        if self.device_sm_major == 12:
            return self._forward_sm12x_sparse(
                q_all=q_all,
                kv_cache=kv_cache,
                v_head_dim=v_head_dim,
                page_table_1=page_table_1,
                sm_scale=sm_scale,
                topk_length=topk_length,
                attn_sink=attn_sink,
                q_parts=q_parts,
            )
''',
        ),
        (
            """    def _forward_flashinfer_sparse_mla(
        self,""",
            """    def _forward_sm12x_sparse(
        self,
        q_all,
        kv_cache,
        v_head_dim,
        page_table_1,
        sm_scale,
        topk_length=None,
        attn_sink=None,
        q_parts=None,
    ):
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla_prefill import (
            sparse_mla_prefill,
        )

        if q_parts is not None:
            q_all = concat_mla_absorb_q_general(*q_parts)
        num_tokens = q_all.shape[0]
        width = page_table_1.shape[-1]
        if topk_length is not None and topk_length.shape[0] != num_tokens:
            topk_length = None
        if topk_length is not None:
            topk_length = topk_length.clamp(max=width).to(torch.int32).contiguous()
        if kv_cache.dtype not in (torch.bfloat16, torch.uint8, torch.float8_e4m3fn):
            raise TypeError(
                "SM12x DSA path supports bfloat16 or fp8_e4m3 KV; got "
                f"{kv_cache.dtype}"
            )
        import os as _os
        union_g = int(_os.environ.get("SGLANG_HY4_PREFILL_UNION", "2")) if num_tokens >= 8 else 0
        return sparse_mla_prefill(
            q_all,
            kv_cache,
            page_table_1,
            sm_scale,
            v_head_dim,
            topk_length=topk_length,
            union=union_g,
            attn_sink=attn_sink,
        )

    def _forward_flashinfer_sparse_mla(
        self,""",
        ),
                                                                                                    
        (
            """            and q_nope.dtype == torch.bfloat16
            and kv_cache.dtype == torch.bfloat16
            and q_nope.shape[0] * page_table_1.shape[-1]
            <= self._TRITON_SINK_DECODE_MAX_WORK
        )""",
            """            and q_nope.dtype == torch.bfloat16
            and (
                kv_cache.dtype == torch.bfloat16
                or (
                    self.device_sm_major == 12
                    and kv_cache.dtype in (torch.uint8, torch.float8_e4m3fn)
                )
            )
            and (
                self.device_sm_major == 12
                or q_nope.shape[0] * page_table_1.shape[-1]
                <= self._TRITON_SINK_DECODE_MAX_WORK
            )
        )""",
        ),
                                                                                                         
        (
            """        if attn_sink is not None and dsa_impl not in ("flashmla_sparse", "trtllm"):
            raise RuntimeError(
                "Learnable attention sinks require flashmla_sparse or trtllm, "
                f"got {dsa_impl}"
            )""",
            """        if attn_sink is not None and dsa_impl not in ("flashmla_sparse", "trtllm") and not (
            self.device_sm_major == 12 and dsa_impl == "triton"
        ):
            raise RuntimeError(
                "Learnable attention sinks require flashmla_sparse or trtllm, "
                f"got {dsa_impl}"
            )""",
            2,
        ),
                                                                                                
        (
            """            if _is_hip and self.attn_dcp_size > 1 and not self.dsa_shards_index_k:
                assert topk_transform_method == TopkTransformMethod.PAGED
                return self._forward_triton_dcp(
                    q_nope=q_nope,
                    q_rope=q_rope,
                    kv_cache=kv_cache,
                    v_head_dim=layer.v_head_dim,
                    page_table_1=page_table_1,
                    sm_scale=layer.scaling,
                    layer=layer,
                    topk_indices=shared_topk_indices,
                )""",
            """            if (_is_hip or self.device_sm_major == 12) and self.attn_dcp_size > 1 and not self.dsa_shards_index_k:
                assert topk_transform_method == TopkTransformMethod.PAGED
                return self._forward_triton_dcp(
                    q_nope=q_nope,
                    q_rope=q_rope,
                    kv_cache=kv_cache,
                    v_head_dim=layer.v_head_dim,
                    page_table_1=page_table_1,
                    sm_scale=layer.scaling,
                    layer=layer,
                    topk_indices=shared_topk_indices,
                    attn_sink=attn_sink,
                )""",
        ),
        (
            """            if _is_hip and self.attn_dcp_size > 1 and not self.dsa_shards_index_k:
                return self._forward_triton_dcp(
                    q_nope=q_nope,
                    q_rope=q_rope,
                    kv_cache=kv_cache,
                    v_head_dim=layer.v_head_dim,
                    page_table_1=page_table_1,
                    sm_scale=layer.scaling,
                    layer=layer,
                    topk_indices=shared_topk_indices,
                )""",
            """            if (_is_hip or self.device_sm_major == 12) and self.attn_dcp_size > 1 and not self.dsa_shards_index_k:
                return self._forward_triton_dcp(
                    q_nope=q_nope,
                    q_rope=q_rope,
                    kv_cache=kv_cache,
                    v_head_dim=layer.v_head_dim,
                    page_table_1=page_table_1,
                    sm_scale=layer.scaling,
                    layer=layer,
                    topk_indices=shared_topk_indices,
                    attn_sink=attn_sink,
                )""",
        ),
        (
            """    def _forward_triton_dcp(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        kv_cache: torch.Tensor,
        v_head_dim: int,
        page_table_1: torch.Tensor,
        sm_scale: float,
        layer: RadixAttention,
        topk_indices: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:""",
            """    def _forward_triton_dcp(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        kv_cache: torch.Tensor,
        v_head_dim: int,
        page_table_1: torch.Tensor,
        sm_scale: float,
        layer: RadixAttention,
        topk_indices: Optional[torch.Tensor],
        attn_sink: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:""",
        ),
        (
            """        return out.view(rows, heads, v_head_dim), lse""",
            """        out = out.view(rows, heads, v_head_dim)
        if attn_sink is not None:
            assert heads == attn_sink.numel() * self.attn_dcp_size
            fold_attention_sink(
                out,
                lse,
                attn_sink,
                head_offset=self.attn_dcp_rank * attn_sink.numel(),
            )
        return out, lse""",
        ),
                                                                                                 
                                                                                                    
        (
            """    def get_topk_transform_method(
        self, forward_mode: Optional[ForwardMode] = None
    ) -> TopkTransformMethod:
        \"\"\"
        SGLANG_DSA_FUSE_TOPK controls whether to fuse the topk transform into the topk kernel.
        This method is used to select the topk transform method which can be fused or unfused.
        \"\"\"
        if (""",
            """    def get_topk_transform_method(
        self, forward_mode: Optional[ForwardMode] = None
    ) -> TopkTransformMethod:
        \"\"\"
        SGLANG_DSA_FUSE_TOPK controls whether to fuse the topk transform into the topk kernel.
        This method is used to select the topk transform method which can be fused or unfused.
        \"\"\"
        if self.device_sm_major == 12 and not self.dsa_shards_index_k:
            return TopkTransformMethod.PAGED
        if (""",
        ),
    ],
)

                                                                             
                                                                          
                                                                             
patch(
    "srt/arg_groups/model_overrides/deepseek_v2.py",
    [
        (
            '    if cfg.enable_hierarchical_cache and not platform.is_hip:\n        raise ValueError("DSA DCP supports HiCache only on ROCm.")',
            '    import torch as _t_hc\n    _sm12_hc = (not platform.is_hip) and _t_hc.cuda.is_available() and _t_hc.cuda.get_device_capability()[0] == 12\n    if cfg.enable_hierarchical_cache and not (platform.is_hip or _sm12_hc):\n        raise ValueError("DSA DCP supports HiCache only on ROCm/SM12x.")',
        ),
        (
            '    if not platform.is_npu:\n        backend = "triton" if platform.is_hip else "trtllm"',
            '    if not platform.is_npu:\n        import torch as _t\n        _sm12 = (not platform.is_hip) and _t.cuda.is_available() and _t.cuda.get_device_capability()[0] == 12\n        backend = "triton" if (platform.is_hip or _sm12) else "trtllm"',
        ),
    ],
)

patch(
    "srt/arg_groups/overrides.py",
    [
        (
            """    rocm_only = {"triton"} & chosen
    if not hip and rocm_only:""",
            """    rocm_only = {"triton"} & chosen
    import torch as _t_sm12
    _is_sm12_cuda = (not hip) and _t_sm12.cuda.is_available() and _t_sm12.cuda.get_device_capability()[0] == 12
    if not hip and not _is_sm12_cuda and rocm_only:""",
        ),
        (
            """def _learnable_sink_dsa_backends(
    view: Any, *, model_arch: str, kv_cache_dtype: str, capability: tuple[int, int]
) -> dict:
    fp8_kv = kv_cache_dtype == "fp8_e4m3"
    if fp8_kv:
        _reject_unsupported_sink_fp8_kv(
            view, model_arch=model_arch, capability=capability
        )
    dcp = (getattr(view, "dcp_size", 1) or 1) > 1
    # Only TRT-LLM returns the LSE that DCP merges the sink through, and it is the
    # only sink backend that reads FP8 KV; flashmla_sparse decode reads it as bf16.
    trtllm_only = dcp or fp8_kv
    backend = "trtllm" if trtllm_only else "flashmla_sparse"
    allowed = ("trtllm",) if trtllm_only else ("flashmla_sparse", "trtllm")""",
            """def _learnable_sink_dsa_backends(
    view: Any, *, model_arch: str, kv_cache_dtype: str, capability: tuple[int, int]
) -> dict:
    fp8_kv = kv_cache_dtype == "fp8_e4m3"
    dcp = (getattr(view, "dcp_size", 1) or 1) > 1
    if capability[0] == 12:
        # SM12.0/SM12.1 patched Triton sparse-MLA supports learnable sinks,
        # fp8_ds_mla (656B) KV cache, and --dcp-size > 1 LSE sink folding.
        backend = "triton" if dcp else "flashmla_sparse"
        allowed = ("triton",) if dcp else ("flashmla_sparse", "triton")
        declared: Dict[str, Any] = {}
        if view.dsa_prefill_backend is None:
            declared["dsa_prefill_backend"] = backend
        if view.dsa_decode_backend is None:
            declared["dsa_decode_backend"] = backend
        prefill = declared.get("dsa_prefill_backend", view.dsa_prefill_backend)
        decode = declared.get("dsa_decode_backend", view.dsa_decode_backend)
        logger.warning(
            f"[sm12x-mla] Set SM{capability[0]}{capability[1]} DSA backends for learnable sinks "
            f"(kv={kv_cache_dtype}, dcp={getattr(view, 'dcp_size', 1)}): prefill={prefill}, decode={decode}."
        )
        return declared
    if fp8_kv:
        _reject_unsupported_sink_fp8_kv(
            view, model_arch=model_arch, capability=capability
        )
    # Only TRT-LLM returns the LSE that DCP merges the sink through, and it is the
    # only sink backend that reads FP8 KV; flashmla_sparse decode reads it as bf16.
    trtllm_only = dcp or fp8_kv
    backend = "trtllm" if trtllm_only else "flashmla_sparse"
    allowed = ("trtllm",) if trtllm_only else ("flashmla_sparse", "trtllm")""",
        ),
    ],
)

                                                                                               
patch(
    "srt/layers/attention/vision.py",
    [
        (
            """            elif major == 10:
                backend = "fa4"
            else:
                backend = "triton_attn\"""",
            """            elif major == 10:
                backend = "fa4"
            elif major == 12:
                backend = "sdpa"
            else:
                backend = "triton_attn\"""",
        ),
    ],
)

print("[sm12x-mla] done")
