from __future__ import annotations
import ctypes
import importlib.util
import json
import logging
import os
import threading
import weakref
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sglang.srt.distributed.parallel_state import get_tp_group
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput, StandardDispatchOutput
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase, LinearMethodBase, QuantizationConfig, QuantizeMethodBase
logger = logging.getLogger(__name__)
_EXT = None
_NVFP4_LIB = None
_FI = None
_CODEBOOK_STATS: Optional[Tuple[float, float, float, float]] = None
_NVFP4_WS: Dict[Tuple[int, int], torch.Tensor] = {}
_NVFP4_GS: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
_NVFP4_PREP: Dict[Tuple[int, int], torch.Tensor] = {}
_NVFP4_DEQ: Dict[Tuple[int, int], torch.Tensor] = {}
_NVFP4_ACT_CACHE: Dict[Tuple[int, int], Tuple] = {}
_FIN_LOCK = threading.Lock()
_EMPTY_I32: Dict[int, torch.Tensor] = {}

def get_jangt_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    candidates = [os.environ.get('KIMI_JANGT_EXT_SO', ''), '/kimi_patch/bin/jangt_sm121.so', '/kimi_patch/bin/jangt_sm121.so']
    for path in candidates:
        if path and os.path.isfile(path):
            spec = importlib.util.spec_from_file_location('jangt_sm121', path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXT = mod
            logger.info('[jangt_kimi_k31] loaded precompiled SM12.1a extension: %s', path)
            return _EXT
    raise RuntimeError(f'jangt_sm121.so not found in {candidates}')

def get_nvfp4_lib():
    global _NVFP4_LIB
    if _NVFP4_LIB is not None:
        return _NVFP4_LIB if _NVFP4_LIB is not False else None
    candidates = [os.environ.get('KIMI_NVFP4_SO', ''), '/kimi_patch/bin/hy4_nvfp4_gemv_sm121.so', '/kimi_patch/bin/hy4_nvfp4_gemv_sm121.so']
    for path in candidates:
        if path and os.path.isfile(path):
            lib = ctypes.CDLL(path)
            lib.hy4_nvfp4_gemv_sm121_launch.restype = ctypes.c_int
            lib.hy4_nvfp4_gemv_sm121_launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
            lib.hy4_nvfp4_gated_oproj_sm121_launch.restype = ctypes.c_int
            lib.hy4_nvfp4_gated_oproj_sm121_launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            lib.hy4_nvfp4_silu_down_sm121_launch.restype = ctypes.c_int
            lib.hy4_nvfp4_silu_down_sm121_launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            lib.hy4_quant_to_nvfp4_launch.restype = ctypes.c_int
            lib.hy4_quant_to_nvfp4_launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
            lib.hy4_dequant_nvfp4_to_bf16_launch.restype = ctypes.c_int
            lib.hy4_dequant_nvfp4_to_bf16_launch.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
            if hasattr(lib, 'hy4_bf16_prep_gs_launch'):
                lib.hy4_bf16_prep_gs_launch.restype = ctypes.c_int
                lib.hy4_bf16_prep_gs_launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            _NVFP4_LIB = lib
            logger.info('[jangt_kimi_k31] loaded precompiled SM12.1a NVFP4 lib: %s', path)
            return _NVFP4_LIB
    _NVFP4_LIB = False
    return None

def _get_fi():
    global _FI
    if _FI is not None:
        return _FI if _FI is not False else None
    if os.environ.get('KIMI_NVFP4_MM_FP4', '1') != '1':
        _FI = False
        return None
    try:
        import flashinfer
        if hasattr(flashinfer, 'mm_fp4') and hasattr(flashinfer, 'nvfp4_quantize') and hasattr(flashinfer, 'nvfp4_block_scale_interleave'):
            _FI = flashinfer
            return _FI
    except Exception:
        pass
    _FI = False
    return None

def _skey(dev: torch.device) -> Tuple[int, int]:
    return (dev.index or 0, int(torch.cuda.current_stream(dev).cuda_stream))

def _nvfp4_ws(dev: torch.device, min_bytes: int=524288) -> torch.Tensor:
    sk = _skey(dev)
    b = _NVFP4_WS.get(sk)
    if b is None or b.numel() < min_bytes:
        b = torch.empty((max(min_bytes, 524288),), dtype=torch.uint8, device=dev)
        _NVFP4_WS[sk] = b
    return b

def _nvfp4_gs(dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    sk = _skey(dev)
    p = _NVFP4_GS.get(sk)
    if p is None:
        p = (torch.zeros((2,), dtype=torch.int32, device=dev), torch.ones((2,), dtype=torch.float32, device=dev))
        _NVFP4_GS[sk] = p
    return p

def _nvfp4_prep_buf(dev: torch.device, numel: int) -> torch.Tensor:
    sk = _skey(dev)
    b = _NVFP4_PREP.get(sk)
    if b is None or b.numel() < numel:
        b = torch.empty((max(numel, 8388608),), dtype=torch.bfloat16, device=dev)
        _NVFP4_PREP[sk] = b
    return b[:numel]

def _nvfp4_deq_buf(dev: torch.device, numel: int) -> torch.Tensor:
    sk = _skey(dev)
    b = _NVFP4_DEQ.get(sk)
    if b is None or b.numel() < numel:
        b = torch.empty((numel,), dtype=torch.bfloat16, device=dev)
        _NVFP4_DEQ[sk] = b
    return b[:numel]

def quant_bf16_to_nvfp4(w_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    lib = get_nvfp4_lib()
    assert lib is not None, 'hy4_nvfp4_gemv_sm121.so missing'
    wc = w_bf16.contiguous()
    assert wc.dtype == torch.bfloat16
    n, k = wc.shape
    assert k & 15 == 0
    wp = torch.empty((n, k // 2), dtype=torch.uint8, device=wc.device)
    sc = torch.empty((n, k // 16), dtype=torch.uint8, device=wc.device)
    stream = torch.cuda.current_stream(wc.device).cuda_stream
    rc = lib.hy4_quant_to_nvfp4_launch(ctypes.c_void_p(wc.data_ptr()), ctypes.c_void_p(0), ctypes.c_void_p(wp.data_ptr()), ctypes.c_void_p(sc.data_ptr()), n, k, 0, 0, ctypes.c_void_p(stream))
    assert rc == 0, f'hy4_quant_to_nvfp4_launch failed: {rc}'
    fi = _get_fi()
    swiz_t = None
    if fi is not None and n % 128 == 0 and (k % 64 == 0):
        k_sf_pad = ((k >> 4) + 3) // 4 * 4
        swiz_t = fi.nvfp4_block_scale_interleave(sc).view(n, k_sf_pad).t()
    return (wp, sc, swiz_t)

def _nvfp4_mm_fp4_prefill(x_bf16: torch.Tensor, w_packed: torch.Tensor, scales_e4m3: torch.Tensor, s_b_swiz_t: Optional[torch.Tensor]=None, prep_mode: int=0, x1_bf16: Optional[torch.Tensor]=None) -> Optional[torch.Tensor]:
    fi = _get_fi()
    lib = get_nvfp4_lib()
    if fi is None or lib is None or (not hasattr(lib, 'hy4_bf16_prep_gs_launch')):
        return None
    n, kh = w_packed.shape
    k = kh * 2
    m = x_bf16.shape[0]
    if k & 63 != 0 or n & 127 != 0:
        return None
    sk = _skey(x_bf16.device)
    capturing = torch.cuda.is_current_stream_capturing()
    stream = sk[1]
    a_fp4 = a_sf = inv_gs = None
    if prep_mode == 0 and x_bf16.is_contiguous() and (not capturing):
        sig = (int(x_bf16.data_ptr()), int(x_bf16._version), m, k)
        cached = _NVFP4_ACT_CACHE.get(sk)
        if cached is not None and cached[0]() is x_bf16 and (cached[1] == sig):
            a_fp4, a_sf, inv_gs = (cached[2], cached[3], cached[4])
    if a_fp4 is None:
        st, gs = _nvfp4_gs(x_bf16.device)
        xc0 = x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous()
        if prep_mode == 0:
            rc = lib.hy4_bf16_prep_gs_launch(ctypes.c_void_p(xc0.data_ptr()), None, None, ctypes.c_void_p(st.data_ptr()), ctypes.c_void_p(gs.data_ptr()), 0, m, k, ctypes.c_void_p(stream))
            if rc != 0:
                return None
            y_src = xc0
        elif prep_mode == 1:
            assert x1_bf16 is not None
            xc1 = x1_bf16 if x1_bf16.is_contiguous() else x1_bf16.contiguous()
            y_src = _nvfp4_prep_buf(x_bf16.device, m * k).view(m, k)
            rc = lib.hy4_bf16_prep_gs_launch(ctypes.c_void_p(xc0.data_ptr()), ctypes.c_void_p(xc1.data_ptr()), ctypes.c_void_p(y_src.data_ptr()), ctypes.c_void_p(st.data_ptr()), ctypes.c_void_p(gs.data_ptr()), 1, m, k, ctypes.c_void_p(stream))
            if rc != 0:
                return None
        else:
            y_src = _nvfp4_prep_buf(x_bf16.device, m * k).view(m, k)
            rc = lib.hy4_bf16_prep_gs_launch(ctypes.c_void_p(xc0.data_ptr()), None, ctypes.c_void_p(y_src.data_ptr()), ctypes.c_void_p(st.data_ptr()), ctypes.c_void_p(gs.data_ptr()), 2, m, k, ctypes.c_void_p(stream))
            if rc != 0:
                return None
        a_fp4, a_sf = fi.nvfp4_quantize(y_src, gs[0:1])
        inv_gs = gs[1:2]
        if prep_mode == 0 and x_bf16.is_contiguous() and (not capturing):
            inv_gs = inv_gs.clone()
            try:
                _NVFP4_ACT_CACHE[sk] = (weakref.ref(x_bf16), (int(x_bf16.data_ptr()), int(x_bf16._version), m, k), a_fp4, a_sf, inv_gs)
            except TypeError:
                _NVFP4_ACT_CACHE.pop(sk, None)
    if s_b_swiz_t is None:
        k_sf_pad = ((k >> 4) + 3) // 4 * 4
        s_b_swiz_t = fi.nvfp4_block_scale_interleave(scales_e4m3).view(n, k_sf_pad).t()
    return fi.mm_fp4(a_fp4, w_packed.t(), a_sf, s_b_swiz_t, inv_gs, torch.bfloat16, backend='cutlass')

def nvfp4_linear_fast(x2d: torch.Tensor, w_packed: torch.Tensor, scales_e4m3: torch.Tensor, s_b_swiz_t: Optional[torch.Tensor]=None) -> torch.Tensor:
    m, k = x2d.shape
    n = w_packed.shape[0]
    if m == 0:
        return x2d.new_empty((0, n))
    lib = get_nvfp4_lib()
    if lib is not None and 1 <= m <= 8 and (x2d.dtype == torch.bfloat16) and (k & 511 == 0):
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x2d.device)
        split_k = 1
        if m == 1 and n <= 1536 and (k >= 6144) and ((k >> 4) % 256 == 0):
            split_k = 4
        elif m == 1 and n <= 3072 and (k >= 6144) and ((k >> 4) % 128 == 0):
            split_k = 2
        ws_bytes = max(split_k * n * 4, m * k * 2)
        ws = _nvfp4_ws(x2d.device, ws_bytes)
        stream = torch.cuda.current_stream(x2d.device).cuda_stream
        rc = lib.hy4_nvfp4_gemv_sm121_launch(ctypes.c_void_p(x2d.data_ptr()), ctypes.c_void_p(w_packed.data_ptr()), ctypes.c_void_p(scales_e4m3.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(ws.data_ptr()), m, n, k, split_k, ctypes.c_void_p(stream))
        if rc == 0:
            return out
    out_fp4 = _nvfp4_mm_fp4_prefill(x2d, w_packed, scales_e4m3, s_b_swiz_t=s_b_swiz_t, prep_mode=0)
    if out_fp4 is not None:
        return out_fp4
    assert lib is not None
    w_bf16 = _nvfp4_deq_buf(w_packed.device, n * k).view(n, k)
    stream = torch.cuda.current_stream(w_packed.device).cuda_stream
    rc = lib.hy4_dequant_nvfp4_to_bf16_launch(ctypes.c_void_p(w_packed.data_ptr()), ctypes.c_void_p(scales_e4m3.data_ptr()), ctypes.c_void_p(w_bf16.data_ptr()), n, k, ctypes.c_void_p(stream))
    assert rc == 0
    return F.linear(x2d.to(torch.bfloat16), w_bf16)

def nvfp4_gated_oproj_fast(attn: torch.Tensor, gate: torch.Tensor, w_packed: torch.Tensor, scales_e4m3: torch.Tensor, s_b_swiz_t: Optional[torch.Tensor]=None) -> Optional[torch.Tensor]:
    m, k = attn.shape
    n = w_packed.shape[0]
    if not (attn.dtype == torch.bfloat16 and gate.dtype == torch.bfloat16 and (k & 1023 == 0)):
        return None
    if m > 8:
        return _nvfp4_mm_fp4_prefill(attn, w_packed, scales_e4m3, s_b_swiz_t=s_b_swiz_t, prep_mode=1, x1_bf16=gate)
    if m <= 0:
        return attn.new_empty((0, n))
    lib = get_nvfp4_lib()
    if lib is None:
        return None
    ac = attn if attn.is_contiguous() else attn.contiguous()
    gc = gate if gate.is_contiguous() else gate.contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=ac.device)
    ws = _nvfp4_ws(ac.device, m * k * 2)
    stream = torch.cuda.current_stream(ac.device).cuda_stream
    rc = lib.hy4_nvfp4_gated_oproj_sm121_launch(ctypes.c_void_p(ac.data_ptr()), ctypes.c_void_p(gc.data_ptr()), ctypes.c_void_p(w_packed.data_ptr()), ctypes.c_void_p(scales_e4m3.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(ws.data_ptr()), m, n, k, ctypes.c_void_p(stream))
    return out if rc == 0 else None

def nvfp4_silu_down_fast(gate_up: torch.Tensor, w_packed: torch.Tensor, scales_e4m3: torch.Tensor, s_b_swiz_t: Optional[torch.Tensor]=None) -> Optional[torch.Tensor]:
    m, k2 = gate_up.shape
    k = k2 // 2
    n = w_packed.shape[0]
    if not (k2 == 2 * k and w_packed.shape[1] == k // 2 and (gate_up.dtype == torch.bfloat16) and (k & 511 == 0)):
        return None
    if m > 8:
        return _nvfp4_mm_fp4_prefill(gate_up, w_packed, scales_e4m3, s_b_swiz_t=s_b_swiz_t, prep_mode=2)
    if m <= 0:
        return gate_up.new_empty((0, n))
    lib = get_nvfp4_lib()
    if lib is None:
        return None
    guc = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=guc.device)
    ws = _nvfp4_ws(guc.device, m * k * 2)
    stream = torch.cuda.current_stream(guc.device).cuda_stream
    rc = lib.hy4_nvfp4_silu_down_sm121_launch(ctypes.c_void_p(guc.data_ptr()), ctypes.c_void_p(w_packed.data_ptr()), ctypes.c_void_p(scales_e4m3.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(ws.data_ptr()), m, n, k, ctypes.c_void_p(stream))
    return out if rc == 0 else None

def convert_linear_to_online_nvfp4(mod: nn.Module) -> int:
    if mod is None or hasattr(mod, '_nvfp4_w'):
        return 0
    if get_nvfp4_lib() is None:
        return 0
    ext = get_jangt_ext()
    if hasattr(mod, 'q8_weight') and hasattr(mod, 'q8_scale') and (mod.q8_weight.numel() > 0):
        n, k = (int(mod.q8_weight.shape[0]), int(mod.q8_weight.shape[1]))
        if n % 128 != 0 or k % 512 != 0:
            return 0
        old_bytes = mod.q8_weight.numel() + mod.q8_scale.numel() * 2
        w_bf16 = ext.q8_dequant_bf16(mod.q8_weight.data, mod.q8_scale.data)
        wp, sc, swiz_t = quant_bf16_to_nvfp4(w_bf16)
        del w_bf16
        dev = wp.device
        mod.q8_weight.data = torch.empty((0,), dtype=torch.int8, device=dev)
        mod.q8_scale.data = torch.empty((0,), dtype=torch.float16, device=dev)
        mod.register_buffer('_nvfp4_w', wp, persistent=False)
        mod.register_buffer('_nvfp4_s', sc, persistent=False)
        mod._nvfp4_swiz_t = swiz_t
        new_bytes = wp.numel() + sc.numel() + (swiz_t.numel() if swiz_t is not None else 0)
        return old_bytes - new_bytes
    if hasattr(mod, 'q6_packed') and hasattr(mod, 'q6_scale') and (mod.q6_packed.numel() > 0):
        n = int(mod.q6_packed.shape[0])
        k = int(mod.q6_packed.shape[1]) * 4 // 3
        if n % 128 != 0 or k % 512 != 0:
            return 0
        old_bytes = mod.q6_packed.numel() + mod.q6_scale.numel() * 2 + mod.q6_bias.numel() * 2
        w_bf16 = ext.q6_dequant_bf16(mod.q6_packed.data, mod.q6_scale.data, mod.q6_bias.data)
        wp, sc, swiz_t = quant_bf16_to_nvfp4(w_bf16)
        del w_bf16
        dev = wp.device
        mod.q6_packed.data = torch.empty((0,), dtype=torch.uint8, device=dev)
        mod.q6_scale.data = torch.empty((0,), dtype=torch.float16, device=dev)
        mod.q6_bias.data = torch.empty((0,), dtype=torch.float16, device=dev)
        mod.register_buffer('_nvfp4_w', wp, persistent=False)
        mod.register_buffer('_nvfp4_s', sc, persistent=False)
        mod._nvfp4_swiz_t = swiz_t
        new_bytes = wp.numel() + sc.numel() + (swiz_t.numel() if swiz_t is not None else 0)
        return old_bytes - new_bytes
    return 0

def get_codebook_stats() -> Tuple[float, float, float, float]:
    global _CODEBOOK_STATS
    if _CODEBOOK_STATS is None:
        s = np.arange(4096, dtype=np.uint32)
        h = s * np.uint32(636231159) & np.uint32(4294967295)
        p = h & np.uint32(2415890431) | np.uint32(805318656)
        vals = p.view(np.float16).reshape(4096, 2).astype(np.float32)
        _CODEBOOK_STATS = (float(vals[:, 0].mean()), float(vals[:, 1].mean()), float(1.0 / vals[:, 0].std()), float(1.0 / vals[:, 1].std()))
    return _CODEBOOK_STATS

def kpat(kb: float) -> Tuple[int, int]:
    k = round(float(kb) * 4) / 4
    tbl = {0.5: (1, 1), 0.75: (2, 1), 1.0: (2, 2), 1.25: (3, 2), 1.5: (3, 3), 2.0: (4, 4)}
    if k not in tbl:
        raise ValueError(f'Unsupported JANGT bitrate K={kb}')
    return tbl[k]

def _tp_rank_size(layer: nn.Module) -> Tuple[int, int]:
    grp = getattr(layer, 'tp_group', None)
    if grp is not None:
        return (grp.rank_in_group, grp.world_size)
    if hasattr(layer, 'tp_rank') and hasattr(layer, 'tp_size'):
        return (int(layer.tp_rank), int(layer.tp_size))
    tp = get_tp_group()
    return (tp.rank_in_group, tp.world_size)

def _situ_glu_ref(gate: torch.Tensor, up: torch.Tensor, beta: float=4.0, lin_beta: float=25.0) -> torch.Tensor:
    g = gate.float()
    u = up.float()
    sg = beta * torch.tanh(g / beta) * torch.sigmoid(g)
    su = lin_beta * torch.tanh(u / lin_beta) if lin_beta > 0.0 else u
    return (sg * su).to(gate.dtype)
_MOE_SCRATCH: Dict[Tuple[int, int, int], Dict[str, Any]] = {}

def _get_moe_scratch(dev: torch.device, K_in: int, N_ff: int, max_T: int=64, top_k: int=16) -> Dict[str, Any]:
    req_T = max(64, int(max_T))
    key = (dev.index or 0, K_in, N_ff)
    buf = _MOE_SCRATCH.get(key)
    if buf is None or buf['max_T'] < req_T:
        max_M = req_T * top_k
        buf = {'max_T': req_T, 'x_h2': torch.empty((max_M, K_in), device=dev, dtype=torch.float16), 'x_sc': torch.empty((max_M,), device=dev, dtype=torch.float32), 'x_bias': torch.empty((max_M,), device=dev, dtype=torch.float32), 'mid_pre': torch.empty((max_M, N_ff), device=dev, dtype=torch.bfloat16), 'm_h2': torch.empty((max_M, N_ff), device=dev, dtype=torch.float16), 'm_sc': torch.empty((max_M,), device=dev, dtype=torch.float32), 'm_bias': torch.empty((max_M,), device=dev, dtype=torch.float32), 'grp_meta': torch.empty((max_M, 4), device=dev, dtype=torch.int32), 'd_num_groups': torch.empty((1,), device=dev, dtype=torch.int32)}
        _MOE_SCRATCH[key] = buf
    return buf

class JangtQ8LinearMethod(LinearMethodBase):

    def __init__(self, pre_tp_split: Optional[str]=None):
        super().__init__()
        self.pre_tp_split = pre_tp_split

    def create_weights(self, layer: nn.Module, input_size_per_partition: int, output_partition_sizes: List[int], input_size: int, output_size: int, params_dtype: torch.dtype, **extra_weight_attrs):
        out_per_part = sum(output_partition_sizes)
        tp_rank, tp_size = _tp_rank_size(layer)
        pre = self.pre_tp_split if self.pre_tp_split in ('col', 'row') and tp_size > 1 else None
        alloc_out = out_per_part
        alloc_in = input_size_per_partition
        if pre == 'col':
            assert alloc_out % tp_size == 0, f'pre_tp_split col: {alloc_out} % {tp_size} != 0'
            alloc_out = alloc_out // tp_size
            layer._jangt_tp_split = 'col'
            layer._jangt_tp_rank = tp_rank
            layer._jangt_tp_size = tp_size
        elif pre == 'row':
            assert alloc_in % tp_size == 0, f'pre_tp_split row: {alloc_in} % {tp_size} != 0'
            alloc_in = alloc_in // tp_size
            layer._jangt_tp_split = 'row'
            layer._jangt_tp_rank = tp_rank
            layer._jangt_tp_size = tp_size
            layer._jangt_tp_reduce = True
        q8_w = nn.Parameter(torch.empty((alloc_out, alloc_in), dtype=torch.int8), requires_grad=False)
        q8_s = nn.Parameter(torch.ones((alloc_out,), dtype=torch.float16), requires_grad=False)
        layer._jangt_out_sizes = list(output_partition_sizes)
        layer._jangt_in_part = alloc_in
        layer._jangt_in_full = input_size
        layer._jangt_out_full = output_size
        from sglang.srt.layers.linear import ColumnParallelLinear, MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear
        is_row = isinstance(layer, RowParallelLinear) or pre == 'row'
        is_merged = isinstance(layer, MergedColumnParallelLinear) and pre is None
        is_col = isinstance(layer, (ColumnParallelLinear, QKVParallelLinear)) and (not is_merged) or pre == 'col'

        def _make_loader(is_scale: bool):

            def _load(param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id=None):
                tp_rank, tp_size = _tp_rank_size(layer)
                if is_merged and loaded_shard_id is not None:
                    sid = int(loaded_shard_id)
                    off = sum(output_partition_sizes[:sid])
                    sz = output_partition_sizes[sid]
                    src_off = tp_rank * sz
                    param.data.narrow(0, off, sz).copy_(loaded_weight.narrow(0, src_off, sz))
                elif is_col:
                    sz = param.shape[0]
                    param.data.copy_(loaded_weight.narrow(0, tp_rank * sz, sz))
                elif is_row:
                    if is_scale:
                        param.data.copy_(loaded_weight)
                    else:
                        sz = param.shape[1]
                        param.data.copy_(loaded_weight.narrow(1, tp_rank * sz, sz))
                else:
                    param.data.copy_(loaded_weight)
            return _load
        q8_w.weight_loader = _make_loader(is_scale=False)
        q8_s.weight_loader = _make_loader(is_scale=True)
        layer.register_parameter('q8_weight', q8_w)
        layer.register_parameter('q8_scale', q8_s)

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor]=None, skip_tp_gather: bool=False) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        M, K = x2d.shape
        split_mode = getattr(layer, '_jangt_tp_split', None)
        nv_w = getattr(layer, '_nvfp4_w', None)
        if split_mode == 'row':
            r = layer._jangt_tp_rank
            kp = nv_w.shape[1] * 2 if nv_w is not None else layer.q8_weight.shape[1]
            x2d = x2d[:, r * kp:(r + 1) * kp].contiguous()
            K = kp
        if nv_w is not None:
            out = nvfp4_linear_fast(x2d, nv_w, layer._nvfp4_s, getattr(layer, '_nvfp4_swiz_t', None))
        else:
            ext = get_jangt_ext()
            if M == 0:
                out = x2d.new_empty((0, layer.q8_weight.shape[0]))
            elif M <= 8 and layer.q8_weight.shape[0] <= 1024 and (K >= 2048) and (K % 512 == 0) and (x2d.dtype == torch.bfloat16):
                out = ext.q8_gemv_fast(layer.q8_weight, layer.q8_scale, x2d)
            elif M <= 16 and K % 128 == 0 and (x2d.dtype == torch.bfloat16):
                out = ext.q8_gemv(layer.q8_weight, layer.q8_scale, x2d)
            elif M > 16 and K % 16 == 0 and (layer.q8_weight.shape[0] % 8 == 0) and (x2d.dtype == torch.bfloat16) and (os.environ.get('KIMI_Q8_PREFILL_BF16', '0') != '1'):
                out = ext.q8_linear_int8_prefill(layer.q8_weight, layer.q8_scale, x2d)
            else:
                w = ext.q8_dequant_bf16(layer.q8_weight, layer.q8_scale)
                out = F.linear(x2d, w)
        if split_mode == 'col' and (not skip_tp_gather):
            out = get_tp_group().all_gather(out, dim=-1)
        elif split_mode == 'row' and getattr(layer, '_jangt_tp_reduce', True):
            out = get_tp_group().all_reduce(out)
        if bias is not None:
            out = out + bias
        return out.reshape(*orig_shape[:-1], out.shape[-1])

class JangtQ6LinearMethod(LinearMethodBase):

    def create_weights(self, layer: nn.Module, input_size_per_partition: int, output_partition_sizes: List[int], input_size: int, output_size: int, params_dtype: torch.dtype, **extra_weight_attrs):
        assert input_size_per_partition % 64 == 0, f'Q6 requires K%64==0, got {input_size_per_partition}'
        out_per_part = sum(output_partition_sizes)
        q6_p = nn.Parameter(torch.empty((out_per_part, input_size_per_partition * 3 // 4), dtype=torch.uint8), requires_grad=False)
        q6_s = nn.Parameter(torch.ones((out_per_part, input_size_per_partition // 64), dtype=torch.float16), requires_grad=False)
        q6_b = nn.Parameter(torch.zeros((out_per_part, input_size_per_partition // 64), dtype=torch.float16), requires_grad=False)
        from sglang.srt.layers.linear import ColumnParallelLinear, MergedColumnParallelLinear, RowParallelLinear
        is_row = isinstance(layer, RowParallelLinear)
        is_merged = isinstance(layer, MergedColumnParallelLinear)
        is_col = isinstance(layer, ColumnParallelLinear) and (not is_merged)

        def _make_loader():

            def _load(param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id=None):
                tp_rank, tp_size = _tp_rank_size(layer)
                if is_merged and loaded_shard_id is not None:
                    sid = int(loaded_shard_id)
                    off = sum(output_partition_sizes[:sid])
                    sz = output_partition_sizes[sid]
                    param.data.narrow(0, off, sz).copy_(loaded_weight.narrow(0, tp_rank * sz, sz))
                elif is_col:
                    sz = param.shape[0]
                    param.data.copy_(loaded_weight.narrow(0, tp_rank * sz, sz))
                elif is_row:
                    sz = param.shape[1]
                    param.data.copy_(loaded_weight.narrow(1, tp_rank * sz, sz))
                else:
                    param.data.copy_(loaded_weight)
            return _load
        ld = _make_loader()
        q6_p.weight_loader = ld
        q6_s.weight_loader = ld
        q6_b.weight_loader = ld
        layer.register_parameter('q6_packed', q6_p)
        layer.register_parameter('q6_scale', q6_s)
        layer.register_parameter('q6_bias', q6_b)

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor]=None, prep_mode: int=0, beta: float=4.0, lin_beta: float=25.0) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        M = x2d.shape[0]
        nv_w = getattr(layer, '_nvfp4_w', None)
        if nv_w is not None:
            K = nv_w.shape[1] * 2
            if prep_mode == 1:
                x2d = get_jangt_ext().situ_glu_sm121(x2d, beta, lin_beta) if x2d.dtype == torch.bfloat16 and K & 1 == 0 else _situ_glu_ref(x2d[:, :K], x2d[:, K:], beta, lin_beta)
            out = nvfp4_linear_fast(x2d, nv_w, layer._nvfp4_s, getattr(layer, '_nvfp4_swiz_t', None))
        else:
            ext = get_jangt_ext()
            K = layer.q6_packed.shape[1] * 4 // 3
            if M == 0:
                out = x2d.new_empty((0, layer.q6_packed.shape[0]))
            elif M <= 16 and K % 64 == 0 and (x2d.dtype == torch.bfloat16):
                out = ext.q6_gemv(layer.q6_packed, layer.q6_scale, layer.q6_bias, x2d, prep_mode, beta, lin_beta)
            else:
                if prep_mode == 1:
                    x2d = _situ_glu_ref(x2d[:, :K], x2d[:, K:], beta, lin_beta)
                w = ext.q6_dequant_bf16(layer.q6_packed, layer.q6_scale, layer.q6_bias)
                out = F.linear(x2d, w)
        if bias is not None:
            out = out + bias
        return out.reshape(*orig_shape[:-1], out.shape[-1])

class JangtRaggedMoEMethod(FusedMoEMethodBase):

    def __init__(self, quant_config: 'JangtKimiK31QuantConfig'):
        super().__init__()
        self.quant_config = quant_config

    def create_moe_runner(self, layer: nn.Module, moe_runner_config: Any):
        self.runner = None
        layer._jangt_beta = float(getattr(moe_runner_config, 'gemm1_alpha', 4.0) or 4.0)
        lb = getattr(moe_runner_config, 'gemm1_clamp_limit', 25.0)
        layer._jangt_lin_beta = float(lb) if lb is not None else 25.0

    def get_moe_runner_backend(self, layer: nn.Module):
        return None

    def create_weights(self, layer: nn.Module, num_experts: int, hidden_size: int, intermediate_size_per_partition: int, params_dtype: torch.dtype, **extra_weight_attrs):
        _r = getattr(layer, 'moe_tp_rank', None)
        _s = getattr(layer, 'moe_tp_size', None)
        tp_rank = int(_r) if _r is not None else int(get_tp_group().rank_in_group)
        tp_size = int(_s) if _s is not None else int(get_tp_group().world_size)
        layer._jt_tp_rank = tp_rank
        layer._jt_tp_size = tp_size
        layer._jt_num_experts = int(num_experts)
        layer._jt_K_in = int(hidden_size)
        layer._jt_N_ff_local = int(intermediate_size_per_partition)
        layer._jt_lock = threading.Lock()
        layer._jt_stage_w1: Dict[int, torch.Tensor] = {}
        layer._jt_stage_w3: Dict[int, torch.Tensor] = {}
        layer._jt_stage_w2: Dict[int, torch.Tensor] = {}
        layer._jt_stage_w1_sc: Dict[int, torch.Tensor] = {}
        layer._jt_stage_w3_sc: Dict[int, torch.Tensor] = {}
        layer._jt_stage_w2_sc: Dict[int, torch.Tensor] = {}
        layer._jt_stage_w1_inv: Dict[int, torch.Tensor] = {}
        layer._jt_stage_w2_inv: Dict[int, torch.Tensor] = {}
        layer._jt_kbits: Optional[torch.Tensor] = None
        layer._jt_su_gu: Optional[torch.Tensor] = None
        layer._jt_su_dn: Optional[torch.Tensor] = None
        layer._jt_finalized = False

    @staticmethod
    def _slice_w2_packed(t: torch.Tensor, r: int, tp: int, p0: int, p1: int) -> torch.Tensor:
        if tp == 1:
            return t.contiguous() if t.device.type == 'cpu' else t.cpu().contiguous()
        assert 24 % tp == 0, f'Unsupported tp={tp} for JANGT w2 bit-slicing'
        words_per_part = 24 // tp * (p0 + p1)
        w_off = r * words_per_part
        w_loc = words_per_part + 1
        tc = t if t.device.type == 'cpu' else t.cpu()
        if w_off + w_loc <= tc.shape[1]:
            return tc[:, w_off:w_off + w_loc].contiguous().clone()
        pad = w_off + w_loc - tc.shape[1]
        return F.pad(tc[:, w_off:], (0, pad)).contiguous()

    @staticmethod
    def _slice_w2_packed_direct(t: torch.Tensor, r: int, tp: int) -> torch.Tensor:
        tc = t if t.device.type == 'cpu' else t.cpu()
        if tp == 1:
            return tc.clone().contiguous()
        cols = int(tc.shape[1])
        assert (cols - 2) % tp == 0, f'Unexpected w2 packed cols={cols} for tp={tp}'
        words_per_part = (cols - 2) // tp
        w_off = r * words_per_part
        w_loc = words_per_part + 1
        if w_off + w_loc <= cols:
            return tc[:, w_off:w_off + w_loc].clone().contiguous()
        pad = w_off + w_loc - cols
        return F.pad(tc[:, w_off:], (0, pad)).contiguous()

    def _maybe_auto_finalize(self, layer: nn.Module) -> None:
        if layer._jt_finalized:
            return
        dev = getattr(layer, '_jt_target_device', None)
        if dev is None:
            return
        E = layer._jt_num_experts
        if len(layer._jt_stage_w1) == E and len(layer._jt_stage_w3) == E and (len(layer._jt_stage_w2) == E) and (len(layer._jt_stage_w1_sc) == E) and (len(layer._jt_stage_w3_sc) == E) and (len(layer._jt_stage_w2_sc) == E) and (len(layer._jt_stage_w1_inv) == E) and (len(layer._jt_stage_w2_inv) == E) and (layer._jt_kbits is not None) and (layer._jt_su_gu is not None) and (layer._jt_su_dn is not None):
            with _FIN_LOCK:
                if layer._jt_finalized:
                    return
                self.finalize_layer(layer, dev)
                cls = type(self)
                cls._auto_fin_count = getattr(cls, '_auto_fin_count', 0) + 1
                if cls._auto_fin_count % 16 == 0:
                    torch.cuda.empty_cache()

    def load_expert_tensor(self, layer: nn.Module, subname: str, tensor: torch.Tensor) -> None:
        r = layer._jt_tp_rank
        tp = layer._jt_tp_size
        n_ff_loc = layer._jt_N_ff_local
        r0, r1 = (r * n_ff_loc, (r + 1) * n_ff_loc)
        tc = tensor if tensor.device.type == 'cpu' else tensor.cpu()
        if subname == 'jt_kbits':
            val = tc.float().clone()
            with layer._jt_lock:
                layer._jt_kbits = val
                self._maybe_auto_finalize(layer)
            return
        if subname == 'jt_su_gu':
            val = tc.float().clone()
            with layer._jt_lock:
                layer._jt_su_gu = val
                self._maybe_auto_finalize(layer)
            return
        if subname == 'jt_su_dn':
            val = tc[r0:r1].float().clone().contiguous()
            with layer._jt_lock:
                layer._jt_su_dn = val
                self._maybe_auto_finalize(layer)
            return
        parts = subname.split('.')
        if len(parts) != 3:
            return
        e = int(parts[0])
        proj = parts[1]
        kind = parts[2]
        val = None
        target_dict = None
        if proj == 'w1':
            if kind == 'jt_packed':
                val = tc[r0:r1, :-1].clone().contiguous()
                target_dict = layer._jt_stage_w1
            elif kind == 'jt_scale':
                val = tc[r0:r1].to(torch.float16).clone().contiguous()
                target_dict = layer._jt_stage_w1_sc
            elif kind == 'jt_inv_dpre':
                val = tc.to(torch.float16).clone().contiguous()
                target_dict = layer._jt_stage_w1_inv
        elif proj == 'w3':
            if kind == 'jt_packed':
                val = tc[r0:r1, :-1].clone().contiguous()
                target_dict = layer._jt_stage_w3
            elif kind == 'jt_scale':
                val = tc[r0:r1].to(torch.float16).clone().contiguous()
                target_dict = layer._jt_stage_w3_sc
        elif proj == 'w2':
            if kind == 'jt_packed':
                val = self._slice_w2_packed_direct(tc, r, tp)
                target_dict = layer._jt_stage_w2
            elif kind == 'jt_scale':
                val = tc.to(torch.float16).clone().contiguous()
                target_dict = layer._jt_stage_w2_sc
            elif kind == 'jt_inv_dpre':
                val = tc[r0:r1].to(torch.float16).clone().contiguous()
                target_dict = layer._jt_stage_w2_inv
        if target_dict is not None and val is not None:
            with layer._jt_lock:
                target_dict[e] = val
                if len(target_dict) == layer._jt_num_experts:
                    self._maybe_auto_finalize(layer)

    def finalize_layer(self, layer: nn.Module, device: torch.device) -> None:
        if layer._jt_finalized:
            return
        E = layer._jt_num_experts
        r = layer._jt_tp_rank
        tp = layer._jt_tp_size
        assert layer._jt_kbits is not None, 'Missing jt_kbits on JANGT MoE layer'
        assert layer._jt_su_gu is not None and layer._jt_su_dn is not None
        kbits = layer._jt_kbits.tolist()
        su_gu = layer._jt_su_gu
        su_dn = layer._jt_su_dn
        p0s, p1s, w1_W, w2_W = ([], [], [], [])
        w1_offs, w3_offs, w2_offs = ([], [], [])
        w1_flat, w3_flat, w2_flat = ([], [], [])
        w1_sc_list, w3_sc_list, w2_sc_list, w1_inv_list, w2_inv_list = ([], [], [], [], [])
        tot_w1 = tot_w3 = tot_w2 = 0
        for e in range(E):
            p0, p1 = kpat(kbits[e])
            p0s.append(p0)
            p1s.append(p1)
            t1 = layer._jt_stage_w1.pop(e)
            t3 = layer._jt_stage_w3.pop(e)
            t2 = layer._jt_stage_w2.pop(e)
            words_per_part = 24 // tp * (p0 + p1)
            expected_w2 = words_per_part + 1 if tp > 1 else t2.shape[1]
            if tp > 1 and t2.shape[1] != expected_w2:
                t2 = self._slice_w2_packed(t2, r, tp, p0, p1)
            w1_W.append(int(t1.shape[1]))
            w2_W.append(int(t2.shape[1]))
            w1_offs.append(tot_w1)
            tot_w1 += t1.numel()
            w1_flat.append(t1.reshape(-1))
            w3_offs.append(tot_w3)
            tot_w3 += t3.numel()
            w3_flat.append(t3.reshape(-1))
            w2_offs.append(tot_w2)
            tot_w2 += t2.numel()
            w2_flat.append(t2.reshape(-1))
            w1_sc_list.append(layer._jt_stage_w1_sc.pop(e))
            w3_sc_list.append(layer._jt_stage_w3_sc.pop(e))
            w2_sc_list.append(layer._jt_stage_w2_sc.pop(e))
            w1_inv_list.append(layer._jt_stage_w1_inv.pop(e))
            w2_inv_list.append(layer._jt_stage_w2_inv.pop(e))
        jt_arena = torch.cat(w1_flat + w3_flat + w2_flat).to(device=device, non_blocking=True).contiguous()
        del w1_flat, w3_flat, w2_flat
        base_ptr = jt_arena.data_ptr()
        base_w3 = tot_w1
        base_w2 = tot_w1 + tot_w3
        w1_ptrs = [base_ptr + o1 * 4 for o1 in w1_offs]
        w3_ptrs = [base_ptr + (base_w3 + o3) * 4 for o3 in w3_offs]
        w2_ptrs = [base_ptr + (base_w2 + o2) * 4 for o2 in w2_offs]
        su_gu_gpu = su_gu.to(device=device, non_blocking=True).unsqueeze(0)
        su_dn_gpu = su_dn.to(device=device, non_blocking=True).unsqueeze(0)
        w1_inv_gpu = (torch.stack(w1_inv_list).to(device=device, non_blocking=True).float() * su_gu_gpu).to(torch.float16).contiguous()
        w2_inv_gpu = (torch.stack(w2_inv_list).to(device=device, non_blocking=True).float() * su_dn_gpu).to(torch.float16).contiguous()
        layer.register_buffer('jt_arena', jt_arena, persistent=False)
        layer.register_buffer('jt_w1_ptrs', torch.tensor(w1_ptrs, device=device, dtype=torch.int64), persistent=False)
        layer.register_buffer('jt_w3_ptrs', torch.tensor(w3_ptrs, device=device, dtype=torch.int64), persistent=False)
        layer.register_buffer('jt_w2_ptrs', torch.tensor(w2_ptrs, device=device, dtype=torch.int64), persistent=False)
        layer.register_buffer('jt_w1_W', torch.tensor(w1_W, device=device, dtype=torch.int32), persistent=False)
        layer.register_buffer('jt_w2_W', torch.tensor(w2_W, device=device, dtype=torch.int32), persistent=False)
        layer.register_buffer('jt_p0', torch.tensor(p0s, device=device, dtype=torch.int32), persistent=False)
        layer.register_buffer('jt_p1', torch.tensor(p1s, device=device, dtype=torch.int32), persistent=False)
        layer.register_buffer('jt_w1_scale', torch.stack(w1_sc_list).to(device=device, non_blocking=True).contiguous(), persistent=False)
        layer.register_buffer('jt_w3_scale', torch.stack(w3_sc_list).to(device=device, non_blocking=True).contiguous(), persistent=False)
        layer.register_buffer('jt_w2_scale', torch.stack(w2_sc_list).to(device=device, non_blocking=True).contiguous(), persistent=False)
        layer.register_buffer('jt_w1_inv_su', w1_inv_gpu, persistent=False)
        layer.register_buffer('jt_w2_inv_su', w2_inv_gpu, persistent=False)
        layer._jt_stage_w1.clear()
        layer._jt_stage_w3.clear()
        layer._jt_stage_w2.clear()
        layer._jt_stage_w1_sc.clear()
        layer._jt_stage_w3_sc.clear()
        layer._jt_stage_w2_sc.clear()
        layer._jt_stage_w1_inv.clear()
        layer._jt_stage_w2_inv.clear()
        layer._jt_kbits = None
        layer._jt_su_gu = None
        layer._jt_su_dn = None
        layer._jt_finalized = True

    def apply(self, layer: nn.Module, dispatch_output: StandardDispatchOutput) -> StandardCombineInput:
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        topk_weights = topk_output.topk_weights
        topk_ids = topk_output.topk_ids
        T, K_in = x.shape
        if T == 0:
            return StandardCombineInput(hidden_states=x.new_empty((0, K_in)))
        ext = get_jangt_ext()
        mu0, mu1, inv_sd0, inv_sd1 = get_codebook_stats()
        beta = getattr(layer, '_jangt_beta', 4.0)
        lin_beta = getattr(layer, '_jangt_lin_beta', 25.0)
        N_ff = layer._jt_N_ff_local
        top_k = topk_ids.shape[1]
        if not x.is_contiguous():
            x = x.contiguous()
        ids_i32 = topk_ids.to(torch.int32).contiguous() if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous() else topk_ids
        w_f32 = topk_weights.to(torch.float32).contiguous() if topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous() else topk_weights
        if T <= 64:
            sc = _get_moe_scratch(x.device, K_in, N_ff, max_T=max(64, T), top_k=top_k)
            y_lat = torch.empty((T, K_in), device=x.device, dtype=torch.bfloat16)
            if T <= 32 and hasattr(ext, 'jangt_moe_v7'):
                ext.jangt_moe_v7(x, ids_i32, w_f32, layer.jt_w1_ptrs, layer.jt_w3_ptrs, layer.jt_w2_ptrs, layer.jt_w1_W, layer.jt_w2_W, layer.jt_p0, layer.jt_p1, layer.jt_w1_scale, layer.jt_w3_scale, layer.jt_w2_scale, layer.jt_w1_inv_su, layer.jt_w2_inv_su, sc['x_h2'], sc['x_sc'], sc['x_bias'], sc['mid_pre'], sc['m_h2'], sc['m_sc'], sc['m_bias'], sc['grp_meta'], sc['d_num_groups'], y_lat, mu0, mu1, inv_sd0, inv_sd1, beta, lin_beta)
            elif T <= 32 and hasattr(ext, 'jangt_moe_v6'):
                ext.jangt_moe_v6(x, ids_i32, w_f32, layer.jt_w1_ptrs, layer.jt_w3_ptrs, layer.jt_w2_ptrs, layer.jt_w1_W, layer.jt_w2_W, layer.jt_p0, layer.jt_p1, layer.jt_w1_scale, layer.jt_w3_scale, layer.jt_w2_scale, layer.jt_w1_inv_su, layer.jt_w2_inv_su, sc['x_h2'], sc['x_sc'], sc['x_bias'], sc['mid_pre'], sc['m_h2'], sc['m_sc'], sc['m_bias'], sc['grp_meta'], sc['d_num_groups'], y_lat, mu0, mu1, inv_sd0, inv_sd1, beta, lin_beta)
            else:
                ext.jangt_moe_v4b(x, ids_i32, w_f32, layer.jt_w1_ptrs, layer.jt_w3_ptrs, layer.jt_w2_ptrs, layer.jt_w1_W, layer.jt_w2_W, layer.jt_p0, layer.jt_p1, layer.jt_w1_scale, layer.jt_w3_scale, layer.jt_w2_scale, layer.jt_w1_inv_su, layer.jt_w2_inv_su, sc['x_h2'], sc['x_sc'], sc['x_bias'], sc['mid_pre'], sc['m_h2'], sc['m_sc'], sc['m_bias'], y_lat, mu0, mu1, inv_sd0, inv_sd1, beta, lin_beta)
            return StandardCombineInput(hidden_states=y_lat)
        if hasattr(ext, 'jangt_moe_prefill_fp8_tc') and os.environ.get('KIMI_MOE_PREFILL_BF16', '0') != '1':
            di = x.device.index or 0
            emp = _EMPTY_I32.get(di)
            if emp is None:
                emp = torch.empty((0,), device=x.device, dtype=torch.int32)
                _EMPTY_I32[di] = emp
            s_exp, order = torch.sort(ids_i32.reshape(-1))
            y_lat = ext.jangt_moe_prefill_fp8_tc(x, emp, s_exp, w_f32.reshape(-1), order, layer.jt_w1_ptrs, layer.jt_w3_ptrs, layer.jt_w2_ptrs, layer.jt_w1_W, layer.jt_w2_W, layer.jt_p0, layer.jt_p1, layer.jt_w1_scale, layer.jt_w3_scale, layer.jt_w2_scale, layer.jt_w1_inv_su, layer.jt_w2_inv_su, mu0, mu1, inv_sd0, inv_sd1, beta, lin_beta)
            return StandardCombineInput(hidden_states=y_lat)
        flat_tok = torch.arange(T, device=x.device, dtype=torch.int32).repeat_interleave(top_k)
        flat_exp = ids_i32.reshape(-1)
        flat_w = w_f32.reshape(-1)
        order = torch.argsort(flat_exp)
        s_exp = flat_exp[order].contiguous()
        s_tok = flat_tok[order].contiguous()
        s_w = flat_w[order].contiguous()
        y_lat = ext.jangt_moe_prefill_fused_mma_nosync(x, s_tok, s_exp, s_w, layer.jt_w1_ptrs, layer.jt_w3_ptrs, layer.jt_w2_ptrs, layer.jt_w1_W, layer.jt_w2_W, layer.jt_p0, layer.jt_p1, layer.jt_w1_scale, layer.jt_w3_scale, layer.jt_w2_scale, layer.jt_w1_inv_su, layer.jt_w2_inv_su, mu0, mu1, inv_sd0, inv_sd1, beta, lin_beta)
        return StandardCombineInput(hidden_states=y_lat)

class JangtBF16LinearMethod(UnquantizedLinearMethod):

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor]=None) -> torch.Tensor:
        w = layer.weight
        if x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and (w.ndim == 2):
            orig_shape = x.shape
            K = orig_shape[-1]
            M = x.numel() // K
            N = w.shape[0]
            if 1 <= M <= 8 and N <= 16384 and w.is_contiguous():
                ext = get_jangt_ext()
                x2d = x.reshape(M, K)
                if not x2d.is_contiguous():
                    x2d = x2d.contiguous()
                out = None
                if N <= 256 and K & 7 == 0 and hasattr(ext, 'bf16_gemv_smalln'):
                    out = ext.bf16_gemv_smalln(w, x2d, False)
                elif K & 255 == 0 and N & 1 == 0:
                    out = ext.bf16_gemv(w, x2d, False)
                if out is not None:
                    if bias is not None:
                        out = out + bias
                    return out.reshape(*orig_shape[:-1], N)
        return super().apply(layer, x, bias)

class JangtKimiK31QuantConfig(QuantizationConfig):
    supports_kimi_k3_quantized_latent_projections = True

    def __init__(self, shared_bits: int=6, head_embed_bf16: bool=True, **cfg: Any):
        super().__init__()
        self.shared_bits = int(shared_bits)
        self.head_embed_bf16 = bool(head_embed_bf16)
        self.cfg = cfg
        self._q8_prefixes: set[str] = set()
        self._q6_prefixes: set[str] = set()
        self._index_loaded = False

    def _ensure_index(self) -> None:
        if self._index_loaded:
            return
        self._index_loaded = True
        candidates = [os.environ.get('KIMI_JANGT_MODEL_DIR', ''), '/model', os.path.expanduser('~/models/Kimi-K3.1-Pro-CYBER-JANGT')]
        idx_path = None
        for d in candidates:
            p = os.path.join(d, 'model.safetensors.index.json') if d else ''
            if p and os.path.isfile(p):
                idx_path = p
                break
        if idx_path is None:
            logger.warning('[jangt_kimi_k31] model.safetensors.index.json not found in %s', candidates)
            return
        wm = json.load(open(idx_path, 'r', encoding='utf-8')).get('weight_map', {})
        for raw_k in wm:
            if '.experts.' in raw_k:
                continue
            k = raw_k.replace('language_model.', '').replace('block_sparse_moe', 'mlp')
            if k.endswith('.q8_weight'):
                self._q8_prefixes.add(k[:-len('.q8_weight')])
            elif k.endswith('.q6_packed'):
                self._q6_prefixes.add(k[:-len('.q6_packed')])
        logger.info('[jangt_kimi_k31] indexed %s -> %d Q8 modules, %d Q6 modules', idx_path, len(self._q8_prefixes), len(self._q6_prefixes))

    def get_name(self) -> str:
        return 'jangt_kimi_k31'

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'JangtKimiK31QuantConfig':
        return cls(shared_bits=int(config.get('shared_bits', 6)), head_embed_bf16=bool(config.get('head_embed_bf16', True)), **{k: v for k, v in config.items() if k not in ('shared_bits', 'head_embed_bf16')})

    def _classify_prefix(self, prefix: str) -> str:
        self._ensure_index()
        p = prefix.replace('language_model.', '').replace('block_sparse_moe', 'mlp')
        if p in self._q8_prefixes:
            return 'q8'
        if p in self._q6_prefixes:
            return 'q6'
        if p.endswith('.fused_qkvg_proj'):
            if p[:-len('.fused_qkvg_proj')] + '.q_proj' in self._q8_prefixes:
                return 'q8'
        elif p.endswith('.fused_qkv_a_proj_with_mqa'):
            if p[:-len('.fused_qkv_a_proj_with_mqa')] + '.q_a_proj' in self._q8_prefixes:
                return 'q8'
        elif p.endswith('.gate_up_proj'):
            cand_p = p[:-len('.gate_up_proj')] + '.gate_proj'
            if cand_p in self._q6_prefixes:
                return 'q6'
            if cand_p in self._q8_prefixes:
                return 'q8'
        return 'bf16'

    def get_quant_method(self, layer: nn.Module, prefix: str) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        if isinstance(layer, FusedMoE):
            return JangtRaggedMoEMethod(self)
        if isinstance(layer, LinearBase):
            enc = self._classify_prefix(prefix)
            if enc == 'q8':
                pre_split = None
                if os.environ.get('KIMI_JANGT_TP_SPLIT_REPL', '1') == '1':
                    if prefix.endswith('.routed_expert_down_proj'):
                        pre_split = 'col'
                    elif prefix.endswith('.routed_expert_up_proj'):
                        pre_split = 'row'
                return JangtQ8LinearMethod(pre_tp_split=pre_split)
            if enc == 'q6':
                return JangtQ6LinearMethod()
            return JangtBF16LinearMethod()
        return None

    def get_scaled_act_names(self) -> List[str]:
        return []

def tp_shard_q8_replicated_linear(layer: nn.Module, mode: str, reduce_results: bool=True) -> None:
    if not isinstance(getattr(layer, 'quant_method', None), JangtQ8LinearMethod):
        return
    tp = get_tp_group()
    if tp.world_size <= 1:
        return
    if getattr(layer, '_jangt_tp_split', None) == mode:
        if mode == 'row':
            layer._jangt_tp_reduce = reduce_results
        return
    r, ws = (tp.rank_in_group, tp.world_size)
    w = layer.q8_weight.data
    s = layer.q8_scale.data
    if mode == 'col':
        assert w.shape[0] % ws == 0
        sz = w.shape[0] // ws
        layer.q8_weight = nn.Parameter(w.narrow(0, r * sz, sz).clone().contiguous(), requires_grad=False)
        layer.q8_scale = nn.Parameter(s.narrow(0, r * sz, sz).clone().contiguous(), requires_grad=False)
        layer._jangt_tp_split = 'col'
    elif mode == 'row':
        assert w.shape[1] % ws == 0
        sz = w.shape[1] // ws
        layer.q8_weight = nn.Parameter(w.narrow(1, r * sz, sz).clone().contiguous(), requires_grad=False)
        layer._jangt_tp_split = 'row'
        layer._jangt_tp_rank = r
        layer._jangt_tp_reduce = reduce_results

def fused_gate_and_down_allgather(hidden_states: torch.Tensor, gate: nn.Module, down_proj: nn.Module) -> Tuple[torch.Tensor, torch.Tensor]:
    T = hidden_states.shape[0]
    ext = get_jangt_ext()
    x2d = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    if 1 <= T <= 8 and x2d.dtype == torch.bfloat16 and (x2d.shape[1] & 255 == 0):
        if gate.weight.shape[0] <= 256 and hasattr(ext, 'bf16_gemv_smalln'):
            gate_loc = ext.bf16_gemv_smalln(gate.weight, x2d, True)
        else:
            gate_loc = ext.bf16_gemv(gate.weight, x2d, True)
    else:
        from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
        gate_loc = linear_bf16_fp32(x2d, gate.weight)
    down_loc = down_proj.quant_method.apply(down_proj, x2d, bias=down_proj.bias, skip_tp_gather=True)
    tp = get_tp_group()
    ws = tp.world_size
    if T <= 64 and ws > 1:
        e_loc = gate_loc.shape[1]
        d_loc = down_loc.shape[1]
        packed = torch.cat((gate_loc, down_loc.float()), dim=-1).contiguous()
        gathered = tp.all_gather(packed, dim=-1)
        g3 = gathered.view(T, ws, e_loc + d_loc)
        router_logits = g3[:, :, :e_loc].reshape(T, ws * e_loc).contiguous()
        routed_input = g3[:, :, e_loc:].reshape(T, ws * d_loc).to(x2d.dtype).contiguous()
        return (router_logits, routed_input)
    router_logits = tp.all_gather(gate_loc.contiguous(), dim=-1) if ws > 1 else gate_loc
    routed_input = tp.all_gather(down_loc.contiguous(), dim=-1) if ws > 1 else down_loc
    return (router_logits, routed_input)
