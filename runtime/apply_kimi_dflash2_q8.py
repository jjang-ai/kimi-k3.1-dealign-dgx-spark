#!/usr/bin/env python3
from __future__ import annotations

import ast
import os

import sglang

ROOT = os.path.dirname(sglang.__file__)
MARK = "# KIMI_DFLASH2_Q8_PATCH_V3"
path = os.path.join(ROOT, "srt/models/dflash.py")
src = open(path, "r", encoding="utf-8").read()
if MARK in src:
    print("[kimi-dflash2-q8] already patched dflash.py (v3)")
    raise SystemExit(0)

HELPER = '''

# KIMI_DFLASH2_Q8_PATCH_V3: Direct-to-Q8 / Group-16 NVFP4 streaming for DFlash2 on SM12.1a
def _dflash_quantize_rows_q8_into(src_bf16: torch.Tensor, dst_q8: torch.Tensor, dst_sc: torch.Tensor, row_off: int = 0) -> None:
    N = src_bf16.shape[0]
    dev = dst_q8.device
    blk = 512
    for i in range(0, N, blk):
        j = min(i + blk, N)
        wf = src_bf16[i:j].to(device=dev, dtype=torch.float32)
        amax = wf.abs().amax(dim=-1).clamp_min(1e-8)
        sc = (amax / 127.0).to(torch.float16)
        dst_sc[row_off + i : row_off + j].copy_(sc)
        dst_q8[row_off + i : row_off + j].copy_(
            (wf / sc.float().unsqueeze(-1)).round().clamp(-127.0, 127.0).to(torch.int8)
        )

def _dflash_quantize_row_slice_q8_into(src_bf16_full: torch.Tensor, dst_q8: torch.Tensor, dst_sc: torch.Tensor, col_start: int, col_len: int) -> None:
    N = src_bf16_full.shape[0]
    dev = dst_q8.device
    blk = 512
    for i in range(0, N, blk):
        j = min(i + blk, N)
        chunk_full = src_bf16_full[i:j]
        amax = chunk_full.abs().amax(dim=-1).float().clamp_min(1e-8)
        sc_cpu = (amax / 127.0).to(torch.float16)
        dst_sc[i:j].copy_(sc_cpu.to(device=dev))
        loc = chunk_full[:, col_start : col_start + col_len].to(device=dev, dtype=torch.float32)
        sc_gpu = dst_sc[i:j].float().unsqueeze(-1)
        dst_q8[i:j].copy_((loc / sc_gpu).round().clamp(-127.0, 127.0).to(torch.int8))

class _OnlineQ8Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device: torch.device):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.q8_weight = nn.Parameter(
            torch.empty((out_features, in_features), device=device, dtype=torch.int8),
            requires_grad=False,
        )
        self.q8_scale = nn.Parameter(
            torch.ones((out_features,), device=device, dtype=torch.float16),
            requires_grad=False,
        )
        self.q8_weight.weight_loader = self._load_weight

    def _load_weight(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        _dflash_quantize_rows_q8_into(loaded_weight, self.q8_weight.data, self.q8_scale.data, row_off=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, x.shape[-1]).contiguous()
        M = x2d.shape[0]
        if M == 0:
            return x2d.new_empty((*orig_shape, self.out_features))
        nv_w = getattr(self, "_nvfp4_w", None)
        if nv_w is not None:
            from sglang.srt.layers.quantization.jangt_kimi_k31 import nvfp4_linear_fast
            out = nvfp4_linear_fast(x2d, nv_w, self._nvfp4_s, getattr(self, "_nvfp4_swiz_t", None))
            return out.reshape(*orig_shape, self.out_features)
        from sglang.srt.layers.quantization.jangt_kimi_k31 import get_jangt_ext
        ext = get_jangt_ext()
        if M <= 16:
            out = ext.q8_gemv(self.q8_weight, self.q8_scale, x2d)
        else:
            out = ext.q8_linear_int8_prefill(self.q8_weight, self.q8_scale, x2d)
        return out.reshape(*orig_shape, self.out_features)

def _convert_sglang_linear_to_streaming_q8(mod: nn.Module) -> int:
    if mod is None or not hasattr(mod, "weight") or mod.weight is None or not isinstance(mod.weight, torch.Tensor):
        return 0
    if mod.weight.ndim != 2 or mod.weight.dtype not in (torch.bfloat16, torch.float16):
        return 0
    from sglang.srt.layers.quantization.jangt_kimi_k31 import JangtQ8LinearMethod, _tp_rank_size
    from sglang.srt.layers.linear import ColumnParallelLinear, MergedColumnParallelLinear, RowParallelLinear

    w = mod.weight.data
    N, K = int(w.shape[0]), int(w.shape[1])
    dev = w.device
    orig_bytes = w.numel() * w.element_size()
    del mod._parameters["weight"]
    del w

    q8_w = nn.Parameter(torch.empty((N, K), device=dev, dtype=torch.int8), requires_grad=False)
    q8_s = nn.Parameter(torch.ones((N,), device=dev, dtype=torch.float16), requires_grad=False)
    is_row = isinstance(mod, RowParallelLinear)
    is_merged = isinstance(mod, MergedColumnParallelLinear)
    is_col = isinstance(mod, ColumnParallelLinear) and not is_merged
    out_sizes = list(getattr(mod, "output_partition_sizes", [N]))

    def _streaming_loader(param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id=None):
        tp_rank, tp_size = _tp_rank_size(mod)
        if is_merged and loaded_shard_id is not None:
            sid = int(loaded_shard_id)
            off = sum(out_sizes[:sid])
            sz = out_sizes[sid]
            src_off = tp_rank * sz
            _dflash_quantize_rows_q8_into(
                loaded_weight.narrow(0, src_off, sz), q8_w.data, q8_s.data, row_off=off
            )
        elif is_col:
            sz = q8_w.shape[0]
            _dflash_quantize_rows_q8_into(
                loaded_weight.narrow(0, tp_rank * sz, sz), q8_w.data, q8_s.data, row_off=0
            )
        elif is_row:
            sz = q8_w.shape[1]
            _dflash_quantize_row_slice_q8_into(loaded_weight, q8_w.data, q8_s.data, tp_rank * sz, sz)
        else:
            _dflash_quantize_rows_q8_into(loaded_weight, q8_w.data, q8_s.data, row_off=0)

    q8_w.weight_loader = _streaming_loader
    mod.register_parameter("q8_weight", q8_w)
    mod.register_parameter("q8_scale", q8_s)
    mod.quant_method = JangtQ8LinearMethod()
    return orig_bytes - (q8_w.numel() + q8_s.numel() * 2)

def _convert_dflash_layer_to_streaming_q8(layer: nn.Module) -> int:
    if __import__("os").environ.get("KIMI_DFLASH2_Q8", "1") != "1":
        return 0
    saved = 0
    mlp = getattr(layer, "mlp", None)
    if mlp is not None:
        for attr in ("gate_up_proj", "down_proj"):
            saved += _convert_sglang_linear_to_streaming_q8(getattr(mlp, attr, None))
    attn = getattr(layer, "self_attn", None)
    if attn is not None:
        for attr in ("o_proj", "q_b_proj"):
            saved += _convert_sglang_linear_to_streaming_q8(getattr(attn, attr, None))
    return saved

def _upgrade_dflash_model_to_nvfp4(model: nn.Module) -> int:
    if __import__("os").environ.get("KIMI_DFLASH2_NVFP4", "1") != "1":
        return 0
    from sglang.srt.layers.quantization.jangt_kimi_k31 import convert_linear_to_online_nvfp4
    saved = convert_linear_to_online_nvfp4(getattr(model, "fc", None))
    for lyr in model.layers:
        mlp = getattr(lyr, "mlp", None)
        if mlp is not None:
            saved += convert_linear_to_online_nvfp4(getattr(mlp, "gate_up_proj", None))
            saved += convert_linear_to_online_nvfp4(getattr(mlp, "down_proj", None))
        attn = getattr(lyr, "self_attn", None)
        if attn is not None:
            saved += convert_linear_to_online_nvfp4(getattr(attn, "o_proj", None))
            saved += convert_linear_to_online_nvfp4(getattr(attn, "q_b_proj", None))
    return saved
'''

old_mlp = """        else:
            gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x"""

new_mlp = """        else:
            gate_up, _ = self.gate_up_proj(x)
        if (
            hasattr(self.down_proj, "_nvfp4_w")
            and isinstance(self.act_fn, SiluAndMul)
            and gate_up.dim() == 2
            and gate_up.dtype == torch.bfloat16
        ):
            from sglang.srt.layers.quantization.jangt_kimi_k31 import nvfp4_silu_down_fast
            _out = nvfp4_silu_down_fast(
                gate_up, self.down_proj._nvfp4_w, self.down_proj._nvfp4_s, getattr(self.down_proj, "_nvfp4_swiz_t", None)
            )
            if _out is not None:
                if getattr(self.down_proj, "reduce_results", False) and getattr(self.down_proj, "tp_size", 1) > 1:
                    from sglang.srt.distributed import tensor_model_parallel_all_reduce
                    _out = tensor_model_parallel_all_reduce(_out)
                return _out
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x"""
assert src.count(old_mlp) == 1, "old_mlp not found"
src = src.replace(old_mlp, new_mlp, 1)

old_layers = """        self.layers = nn.ModuleList(
            [
                self.decoder_layer_cls(
                    config=config,
                    layer_id=i,
                    attention_cls=attention_cls,
                    attention_conv=grouped_conv(),
                    mlp_conv=grouped_conv(),
                    quant_config=quant_config,
                    prefix=(
                        (f"{prefix}.layers.{i}" if prefix else f"layers.{i}")
                        if self.quantizable
                        else ""
                    ),
                )
                for i in range(num_layers)
            ]
        )"""

new_layers = """        _df_layers = []
        _df_saved = 0
        for i in range(num_layers):
            _dl = self.decoder_layer_cls(
                config=config,
                layer_id=i,
                attention_cls=attention_cls,
                attention_conv=grouped_conv(),
                mlp_conv=grouped_conv(),
                quant_config=quant_config,
                prefix=(
                    (f"{prefix}.layers.{i}" if prefix else f"{prefix and prefix + '.' or ''}layers.{i}")
                    if self.quantizable
                    else ""
                ),
            )
            _df_saved += _convert_dflash_layer_to_streaming_q8(_dl)
            _df_layers.append(_dl)
        self.layers = nn.ModuleList(_df_layers)
        if _df_saved > 0:
            torch.cuda.empty_cache()"""
assert src.count(old_layers) == 1, "old_layers not found"
src = src.replace(old_layers, new_layers, 1)

old_fc = """        elif self.fc_tp_columns is not None:
            start, end = self.fc_tp_columns
            self.fc = nn.Linear(
                self.num_context_features * hidden_size, end - start, bias=False
            )"""

new_fc = """        elif self.fc_tp_columns is not None:
            start, end = self.fc_tp_columns
            if __import__("os").environ.get("KIMI_DFLASH2_Q8", "1") == "1":
                self.fc = _OnlineQ8Linear(
                    self.num_context_features * hidden_size,
                    end - start,
                    device=torch.empty((), dtype=torch.bfloat16).device,
                )
            else:
                self.fc = nn.Linear(
                    self.num_context_features * hidden_size, end - start, bias=False
                )"""
assert src.count(old_fc) == 1, "old_fc not found"
src = src.replace(old_fc, new_fc, 1)

old_res = """        def resolve_param_name(name: str) -> Optional[str]:
            if name in params_dict:
                return name"""

new_res = """        def resolve_param_name(name: str) -> Optional[str]:
            if name in params_dict:
                return name
            if name.endswith(".weight"):
                _q8n = name[:-7] + ".q8_weight"
                if _q8n in params_dict:
                    return _q8n
                if name.startswith("model.") and _q8n[len("model."):] in params_dict:
                    return _q8n[len("model."):]
                if ("model." + _q8n) in params_dict:
                    return "model." + _q8n"""
assert src.count(old_res) == 1, "old_res not found"
src = src.replace(old_res, new_res, 1)

old_fc_chk = '                if resolved_name.endswith("fc.weight"):'
new_fc_chk = '                if resolved_name.endswith(("fc.weight", "fc.q8_weight")):'
assert src.count(old_fc_chk) == 1, "old_fc_chk not found"
src = src.replace(old_fc_chk, new_fc_chk, 1)

old_post = '        for layer in self.layers:\n            if isinstance(layer.self_attn, DFlashMLAAttention):\n                layer.self_attn.absorb_kv_b_proj()'
new_post = (
    old_post
    + '\n        _nv_df = _upgrade_dflash_model_to_nvfp4(self)'
    + '\n        import gc as _df_gc; _df_gc.collect(); torch.cuda.empty_cache()'
    + '\n        logger.info("[kimi-dflash2] Streaming DFlash2 ready (NVFP4 extra saved=%.1f MiB/Spark)", _nv_df / (1024**2))'
)
assert src.count(old_post) == 1, "old_post not found"
src = src.replace(old_post, new_post, 1)

src = f"{MARK}\n" + src + HELPER
ast.parse(src)
open(path, "w", encoding="utf-8").write(src)
print("[kimi-dflash2-q8] patched dflash.py v3 direct-to-Q8/NVFP4 + fused silu_down (AST OK)")

                                                                                   
_spec_p = os.path.join(ROOT, "srt/speculative/spec_tp_sync.py")
if os.path.exists(_spec_p):
    _ss = open(_spec_p, "r", encoding="utf-8").read()
    _bad = (
        "                _i32 = values.to(torch.int32).contiguous()\n"
        "                _g = self._tp_group.all_gather(_i32.view(torch.float32)[None], dim=0)\n"
        "                _r0 = _g[0].view(torch.int32).view_as(values)\n"
        "                values.copy_(_r0.to(values.dtype))"
    )
    _good = (
        "                _i32 = values.to(torch.int32).reshape(-1)\n"
        "                _lo = (_i32 & 0xFFFF).to(torch.float32)\n"
        "                _hi = ((_i32 >> 16) & 0xFFFF).to(torch.float32)\n"
        "                _pk = torch.cat((_lo, _hi), dim=0).contiguous()\n"
        "                _g = self._tp_group.all_gather(_pk[None], dim=0)\n"
        "                _n = _i32.numel()\n"
        "                _r_lo = _g[0, :_n].to(torch.int32)\n"
        "                _r_hi = _g[0, _n:].to(torch.int32)\n"
        "                _r0 = (_r_lo | (_r_hi << 16)).view_as(values)\n"
        "                values.copy_(_r0.to(values.dtype))"
    )
    if _bad in _ss:
        _ss = _ss.replace(_bad, _good, 1)
        ast.parse(_ss)
        open(_spec_p, "w", encoding="utf-8").write(_ss)
        print("[kimi-dflash2-q8] fixed SpecTpSync.sync lossless u16x2 float32 pack!")

                                                                          
_dw_p = os.path.join(ROOT, "srt/speculative/dflash_worker_v2.py")
if os.path.exists(_dw_p):
    _dws = open(_dw_p, "r", encoding="utf-8").read()
    _dw_old = (
        "        if not (\n"
        "            bs == 1\n"
        "            and self._batched_small_copy\n"
        "            and try_small_copy(\n"
        "                [draft_tokens[:, 0], draft_tokens[:, 1:]], [block_ids[:, 0], draft_next]\n"
        "            )\n"
        "        ):\n"
        "            draft_tokens[:, 0].copy_(block_ids[:, 0])\n"
        "            draft_tokens[:, 1:].copy_(draft_next)"
    )
    _dw_new = _dw_old + "\n        self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, draft_tokens)"
    assert _dws.count(_dw_old) == 1, "dflash_worker_v2 draft_tokens anchor count != 1"
    _dws = _dws.replace(_dw_old, _dw_new, 1)
    ast.parse(_dws)
    open(_dw_p, "w", encoding="utf-8").write(_dws)
    print("[kimi-dflash2-q8] patched dflash_worker_v2.py draft_tokens TP sync!")
