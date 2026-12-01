#!/usr/bin/env python3
from __future__ import annotations

import ast
import os
import shutil

import sglang

ROOT = os.path.dirname(sglang.__file__)
MARK = "# KIMI_JANGT_SM121_PATCH"

def patch_file(rel: str, edits: list[tuple[str, str]]) -> None:
    path = os.path.join(ROOT, rel)
    src = open(path, "r", encoding="utf-8").read()
    if MARK in src:
        print(f"[kimi-jangt] already patched: {rel}")
        return
    for old, new in edits:
        n = src.count(old)
        assert n == 1, f"[kimi-jangt] anchor found {n}x (expected 1) in {rel}:\n{old[:240]}"
        src = src.replace(old, new, 1)
    src = f"{MARK}\n" + src
    ast.parse(src)
    open(path, "w", encoding="utf-8").write(src)
    print(f"[kimi-jangt] patched {rel} ({len(edits)} edits)")

src_mod = os.environ.get("KIMI_JANGT_MODULE_SRC", "/kimi_patch/runtime/jangt_kimi_k31.py")
if not os.path.isfile(src_mod):
    src_mod = "/kimi_patch/runtime/jangt_kimi_k31.py"
dst_mod = os.path.join(ROOT, "srt/layers/quantization/jangt_kimi_k31.py")
shutil.copy2(src_mod, dst_mod)
print(f"[kimi-jangt] installed {dst_mod}")

patch_file(
    "srt/layers/quantization/__init__.py",
    [
        (
            'from sglang.srt.layers.quantization.inkling2 import Inkling2QuantConfig\n\n# Base quantization methods\nBASE_QUANTIZATION_METHODS: Dict[str, Type[QuantizationConfig]] = {\n    "inkling2": Inkling2QuantConfig,',
            'from sglang.srt.layers.quantization.inkling2 import Inkling2QuantConfig\nfrom sglang.srt.layers.quantization.jangt_kimi_k31 import JangtKimiK31QuantConfig\n\n# Base quantization methods\nBASE_QUANTIZATION_METHODS: Dict[str, Type[QuantizationConfig]] = {\n    "inkling2": Inkling2QuantConfig,\n    "jangt_kimi_k31": JangtKimiK31QuantConfig,',
        ),
    ],
)

                                                                                                                           
patch_file(
    "srt/layers/quantization/unquant.py",
    [
        (
            "    def apply(\n        self,\n        layer: torch.nn.Module,\n        x: torch.Tensor,\n        bias: Optional[torch.Tensor] = None,\n    ) -> torch.Tensor:\n        if (\n            getattr(layer, \"small_m_rowmajor\", False)",
            "    def apply(\n        self,\n        layer: torch.nn.Module,\n        x: torch.Tensor,\n        bias: Optional[torch.Tensor] = None,\n    ) -> torch.Tensor:\n"
            "        if (\n"
            "            bias is None\n"
            "            and x.is_cuda\n"
            "            and x.dtype == torch.bfloat16\n"
            "            and type(layer.weight.data) is torch.Tensor\n"
            "            and layer.weight.dtype == torch.bfloat16\n"
            "            and (x.shape[-1] & 255) == 0\n"
            "        ):\n"
            "            _xm = x.numel() // x.shape[-1]\n"
            "            if 1 <= _xm <= 8:\n"
            "                from sglang.srt.layers.quantization.jangt_kimi_k31 import get_jangt_ext\n"
            "                _x2 = x.reshape(_xm, x.shape[-1])\n"
            "                if not _x2.is_contiguous():\n"
            "                    _x2 = _x2.contiguous()\n"
            "                _y = get_jangt_ext().bf16_gemv(layer.weight, _x2, False)\n"
            "                return _y.reshape(*x.shape[:-1], _y.shape[-1])\n"
            "        if (\n            getattr(layer, \"small_m_rowmajor\", False)",
        ),
    ],
)

patch_file(
    "srt/models/kimi_k3.py",
    [
        (
            'def _get_k3_dense_weight(module: nn.Module) -> torch.Tensor:\n    """Return a dense weight with serialized block-FP8 or MXFP8 scales applied."""\n    weight = module.weight.data',
            'def _get_k3_dense_weight(module: nn.Module) -> torch.Tensor:\n    """Return a dense weight with serialized block-FP8, MXFP8, or JANGT Q8 scales applied."""\n    if hasattr(module, "q8_weight") and hasattr(module, "q8_scale"):\n        from sglang.srt.layers.quantization.jangt_kimi_k31 import get_jangt_ext\n        return get_jangt_ext().q8_dequant_bf16(module.q8_weight.data, module.q8_scale.data)\n    weight = module.weight.data',
        ),
        (
            '    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:\n        gate_up, _ = self.gate_up_proj(hidden_states)\n        hidden_states = self.act_fn(gate_up)\n        hidden_states, _ = self.down_proj(hidden_states)\n        return hidden_states',
            '    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:\n        gate_up, _ = self.gate_up_proj(hidden_states)\n        if (\n            (hasattr(self.down_proj, "q6_packed") or hasattr(self.down_proj, "_nvfp4_w"))\n            and isinstance(self.act_fn, SituAndMul)\n            and gate_up.dim() == 2\n            and 0 < gate_up.shape[0] <= 16\n            and gate_up.dtype == torch.bfloat16\n        ):\n            beta = float(getattr(self.act_fn, "beta", 4.0) or 4.0)\n            lb = getattr(self.act_fn, "linear_beta", 25.0)\n            lin_beta = float(lb) if lb is not None else -1.0\n            hidden_states = self.down_proj.quant_method.apply(\n                self.down_proj, gate_up, bias=self.down_proj.bias, prep_mode=1, beta=beta, lin_beta=lin_beta\n            )\n            if self.down_proj.reduce_results and self.down_proj.tp_size > 1:\n                from sglang.srt.distributed.parallel_state import get_tp_group\n                hidden_states = get_tp_group().all_reduce(hidden_states)\n            return hidden_states\n        hidden_states = self.act_fn(gate_up)\n        hidden_states, _ = self.down_proj(hidden_states)\n        return hidden_states',
        ),
        (
            '            and self.shared_experts.down_proj.weight.dtype\n            in (torch.bfloat16, torch.float16)',
            '            and hasattr(self.shared_experts.down_proj, "weight")\n            and self.shared_experts.down_proj.weight.dtype\n            in (torch.bfloat16, torch.float16)',
        ),
                                                                                                                             
        (
            "            # fp32 logits reach the radix router from moe_fused_gate.\n"
            "            router_logits = self.gate(hidden_states)\n"
            "            topk_output = self.topk(hidden_states, router_logits)",
            "            if (\n"
            "                getattr(self.gate, \"_jangt_tp_gate\", False)\n"
            "                and self.use_latent_moe\n"
            "                and getattr(self.routed_expert_down_proj, \"_jangt_tp_split\", None) == \"col\"\n"
            "            ):\n"
            "                from sglang.srt.layers.quantization.jangt_kimi_k31 import fused_gate_and_down_allgather\n"
            "                router_logits, routed_input = fused_gate_and_down_allgather(\n"
            "                    hidden_states, self.gate, self.routed_expert_down_proj\n"
            "                )\n"
            "                topk_output = self.topk(hidden_states, router_logits)\n"
            "            else:\n"
            "                router_logits = self.gate(hidden_states)\n"
            "                topk_output = self.topk(hidden_states, router_logits)",
        ),
        (
            '            latent = self._reduce_latent(expert_output)\n            # up_proj is replicated, so the routed output is now fully reduced.\n            out, _ = self.routed_expert_up_proj(latent)\n        wait_and_finalize_shared_experts()\n        if shared_output is not None:\n            # tp1 shared experts (SP-MoE) are complete per-rank; TP-sharded\n            # ones need the partial-sum reduction.\n            if (\n                self.tp_size > 1\n                and not self._shared_experts_tp1\n                and not self._shared_experts_tp_comm\n            ):\n                shared_output = self._reduce_shared(shared_output)\n            out = _add3(out, shared_output, prefix_sum)\n            return out',
            '            latent = self._reduce_latent(expert_output)\n            out, _ = self.routed_expert_up_proj(latent)\n        wait_and_finalize_shared_experts()\n        if shared_output is not None:\n            _up_fused_ar = (\n                getattr(self.routed_expert_up_proj, "_jangt_tp_split", None) == "row"\n                and not getattr(self.routed_expert_up_proj, "_jangt_tp_reduce", True)\n                and self.tp_size > 1\n                and not self._shared_experts_tp1\n                and not self._shared_experts_tp_comm\n            )\n            if _up_fused_ar:\n                out = self._reduce_shared(out + shared_output)\n                out = out if prefix_sum is None else out + prefix_sum\n                return out\n            if (\n                self.tp_size > 1\n                and not self._shared_experts_tp1\n                and not self._shared_experts_tp_comm\n            ):\n                shared_output = self._reduce_shared(shared_output)\n            out = _add3(out, shared_output, prefix_sum)\n            return out\n        elif (\n            getattr(self.routed_expert_up_proj, "_jangt_tp_split", None) == "row"\n            and not getattr(self.routed_expert_up_proj, "_jangt_tp_reduce", True)\n            and self.tp_size > 1\n        ):\n            out = self._reduce_shared(out)',
        ),
                                                                              
        (
            "                if gate_input is not None and not isinstance(x, tuple):\n"
            "                    gate = self._compute_output_gate(gate_input)",
            "                if gate_input is not None and not isinstance(x, tuple):\n"
            "                    gate = self._compute_output_gate(gate_input)\n"
            "                    if (\n"
            "                        not self._return_pre_o_proj\n"
            "                        and hasattr(self.o_proj, \"_nvfp4_w\")\n"
            "                        and getattr(self.o_proj, \"bias\", None) is None\n"
            "                        and x.dim() == 2\n"
            "                        and gate.shape == x.shape\n"
            "                    ):\n"
            "                        from sglang.srt.layers.quantization.jangt_kimi_k31 import nvfp4_gated_oproj_fast\n"
            "                        _gout = nvfp4_gated_oproj_fast(\n"
            "                            x, gate, self.o_proj._nvfp4_w, self.o_proj._nvfp4_s, getattr(self.o_proj, \"_nvfp4_swiz_t\", None)\n"
            "                        )\n"
            "                        if _gout is not None:\n"
            "                            if getattr(self.o_proj, \"reduce_results\", False) and getattr(self.o_proj, \"tp_size\", 1) > 1:\n"
            "                                from sglang.srt.distributed.parallel_state import get_tp_group\n"
            "                                _gout = get_tp_group().all_reduce(_gout)\n"
            "                            return _gout, None",
        ),
        (
            '            # MLA: fuse q_a_proj + kv_a_proj_with_mqa → fused_qkv_a_proj_with_mqa\n            if ".q_a_proj." in name or ".kv_a_proj_with_mqa." in name:',
            '            # JANGT routed expert streaming loader (per-layer UMA-safe TP-sliced compaction!)\n            if ".mlp.experts." in name and ".jt_" in name:\n                _parts = name.split(".mlp.experts.")\n                _lid = int(_parts[0].split(".layers.")[1])\n                _sub = _parts[1]\n                _moe_exp = self.model.layers[_lid].mlp.experts\n                _moe_exp._jt_target_device = self.model.embed_tokens.weight.device\n                _moe_exp.quant_method.load_expert_tensor(_moe_exp, _sub, loaded_weight)\n                loaded_params.add(name)\n                continue\n\n            # MLA: fuse q_a_proj + kv_a_proj_with_mqa → fused_qkv_a_proj_with_mqa\n            if ".q_a_proj." in name or ".kv_a_proj_with_mqa." in name:',
        ),
        (
            '        # Post-load: absorb kv_b_proj into w_kc and w_vc for MLA layers',
            '        # Post-load: finalize JANGT MoE layers & TP-shard replicated Q8 projections\n        import os as _jt_os\n        from sglang.srt.layers.quantization.jangt_kimi_k31 import (\n            JangtRaggedMoEMethod,\n            tp_shard_q8_replicated_linear,\n        )\n        _jt_dev = self.model.embed_tokens.weight.device\n        _do_tp_split = _jt_os.environ.get("KIMI_JANGT_TP_SPLIT_REPL", "1") == "1"\n        _split_qkv_a = _jt_os.environ.get("KIMI_SPLIT_QKV_A", "0") == "1"\n        for _lyr in self.model.layers:\n            if isinstance(_lyr, PPMissingLayer):\n                continue\n            _mlp = getattr(_lyr, "mlp", None)\n            if _mlp is not None and hasattr(_mlp, "experts"):\n                _qm = getattr(_mlp.experts, "quant_method", None)\n                if isinstance(_qm, JangtRaggedMoEMethod) and not getattr(_mlp.experts, "_jt_finalized", False):\n                    _qm.finalize_layer(_mlp.experts, _jt_dev)\n                if _do_tp_split:\n                    if getattr(_mlp, "routed_expert_down_proj", None) is not None:\n                        tp_shard_q8_replicated_linear(_mlp.routed_expert_down_proj, mode="col")\n                    if getattr(_mlp, "routed_expert_up_proj", None) is not None:\n                        _has_sh = getattr(_mlp, "shared_experts", None) is not None\n                        tp_shard_q8_replicated_linear(_mlp.routed_expert_up_proj, mode="row", reduce_results=not _has_sh)\n            _attn = getattr(_lyr, "self_attn", None)\n            if _do_tp_split and _split_qkv_a and _attn is not None and hasattr(_attn, "fused_qkv_a_proj_with_mqa"):\n                tp_shard_q8_replicated_linear(_attn.fused_qkv_a_proj_with_mqa, mode="col")\n        import gc as _jt_gc; _jt_gc.collect(); torch.cuda.empty_cache()\n\n        # Post-load: absorb kv_b_proj into w_kc and w_vc for MLA layers',
        ),
        (
            '            self_attn.w_vc = bind_or_assign(\n                self_attn.w_vc, w_vc.contiguous().transpose(1, 2)\n            )',
            '            self_attn.w_vc = bind_or_assign(\n                self_attn.w_vc, w_vc.contiguous().transpose(1, 2)\n            )\n            if hasattr(self_attn.kv_b_proj, "q8_weight"):\n                self_attn.kv_b_proj.q8_weight.data = torch.empty((0,), device=_jt_dev, dtype=torch.int8)\n                torch.cuda.empty_cache()',
        ),
                                                                                                
                                                                                                                
        (
            '            o_proj_weight = getattr(layer.self_attn.o_proj, "weight", None)\n            if o_proj_weight is None:\n                o_proj_weight = layer.self_attn.o_proj.qweight',
            '            o_proj_weight = getattr(layer.self_attn.o_proj, "weight", None)\n            if o_proj_weight is None:\n                o_proj_weight = getattr(layer.self_attn.o_proj, "qweight", None)\n            if o_proj_weight is None:\n                o_proj_weight = getattr(layer.self_attn.o_proj, "q8_weight", None)',
        ),
        (
            '        if (\n            not self._ep_front_eligible\n            or self.alt_stream is None',
            '        if (\n            not self._ep_front_eligible\n            or getattr(self.gate, "_jangt_tp_gate", False)\n            or self.alt_stream is None',
        ),
        (
            '        self.vision_tower = KimiK3VisionTower(config.vision_config)\n        self.mm_projector = KimiK3MultiModalProjector(config.vision_config)',
            '        if getattr(config, "language_only", False) or __import__("os").environ.get("KIMI_LANGUAGE_ONLY", "0") == "1":\n            config.language_only = True\n            self.vision_tower = None\n            self.mm_projector = None\n        else:\n            self.vision_tower = KimiK3VisionTower(config.vision_config)\n            self.mm_projector = KimiK3MultiModalProjector(config.vision_config)',
        ),
        (
            '                rank0_log("Precompiled the Kimi-K3 KDA prefill kernel.")\n            break',
            '                rank0_log("Precompiled the Kimi-K3 KDA prefill kernel.")\n            break\n'
            '        _nv_mode = _jt_os.environ.get("KIMI_ONLINE_NVFP4", "0").strip().lower()\n'
            '        if _nv_mode in ("1", "attn", "all"):\n'
            '            from sglang.srt.layers.quantization.jangt_kimi_k31 import convert_linear_to_online_nvfp4\n'
            '            _nv_saved = 0\n'
            '            for _li, _lyr in enumerate(self.model.layers):\n'
            '                if _li == 0 or isinstance(_lyr, PPMissingLayer):\n'
            '                    continue\n'
            '                _sa = getattr(_lyr, "self_attn", None)\n'
            '                if _sa is not None:\n'
            '                    for _an in ("fused_qkvg_proj", "o_proj", "g_proj", "q_b_proj"):\n'
            '                        _nv_saved += convert_linear_to_online_nvfp4(getattr(_sa, _an, None))\n'
            '                if _nv_mode in ("1", "all"):\n'
            '                    _ml = getattr(_lyr, "mlp", None)\n'
            '                    if _ml is not None:\n'
            '                        _nv_saved += convert_linear_to_online_nvfp4(getattr(_ml, "routed_expert_down_proj", None))\n'
            '                        _sh = getattr(_ml, "shared_experts", None)\n'
            '                        if _sh is not None:\n'
            '                            _nv_saved += convert_linear_to_online_nvfp4(getattr(_sh, "gate_up_proj", None))\n'
            '                            _nv_saved += convert_linear_to_online_nvfp4(getattr(_sh, "down_proj", None))\n'
            '                if (_li % 8) == 0:\n'
            '                    torch.cuda.empty_cache()\n'
            '            _jt_gc.collect(); torch.cuda.empty_cache()\n'
            '            logger.info("[kimi-jangt] Online Group-16 NVFP4 (%s) reclaimed %.2f GiB/Spark!", _nv_mode, _nv_saved / (1024 ** 3))',
        ), ("        if is_kimi_k31(config) and get_parallel().attn_dcp_size > 1:\n            set_dsa_shards_index_k()", "        if is_kimi_k31(config) and get_parallel().attn_dcp_size > 1 and (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12):\n            set_dsa_shards_index_k()"),
    ],
)

patch_file(
    "srt/arg_groups/kimi_k3_hook.py",
    [
        (
            '    if cfg.linear_attn_verify_backend is None and not get_platform().is_gfx95:\n        declare_resolution(\n            server_args,\n            "apply_kimi_k3_spec_backend_defaults",\n            linear_attn_verify_backend="nv_cutedsl",\n        )',
            '    if cfg.linear_attn_verify_backend is None and not get_platform().is_gfx95:\n        _v_backend = "triton" if get_platform().is_sm120 else "nv_cutedsl"\n        declare_resolution(\n            server_args,\n            "apply_kimi_k3_spec_backend_defaults",\n            linear_attn_verify_backend=_v_backend,\n        )',
        ),
        (
            '    if (\n        cfg.linear_attn_decode_backend is None\n        and cfg.mamba_ssm_dtype == "bfloat16"\n        and get_platform().is_sm100\n    ):',
            '    if (\n        cfg.linear_attn_decode_backend is None\n        and cfg.mamba_ssm_dtype == "bfloat16"\n        and (get_platform().is_sm100 or get_platform().is_sm120)\n    ):',
        ),
    ],
)

patch_file(
    "srt/arg_groups/overrides.py",
    [
        (
            """def _kimi_k31_dsa_backends(view: Any) -> dict:
    if get_platform().is_hip:""",
            """def _kimi_k31_dsa_backends(view: Any) -> dict:
    if get_platform().is_hip or get_platform().is_sm120:""",
        ),
    ],
)

patch_file(
    "kernels/ops/attention/dsa/triton_sparse_mla.py",
    [
        (
            """    block_k = _sparse_mla_block_k(kv)
    if kv_scaled and is_gfx95_supported():
        return min(block_k, 32)
    return block_k""",
            """    block_k = _sparse_mla_block_k(kv)
    if kv_scaled and (is_gfx95_supported() or (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12)):
        return min(block_k, 32)
    return block_k""",
        ),
        (
            """            PIPE_STAGES=1 if use_topk_length else 3,""",
            """            PIPE_STAGES=1 if use_topk_length else (2 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12) else 3),""",
        ),
    ],
)

patch_file(
    "srt/mem_cache/mamba_slot_fused.py",
    [
        (
            "    fused_copy_conv_slots(desc, indices[:1], indices[1:])",
            "    fused_copy_conv_slots(desc, indices[:1], indices[1:])\n    fused_clear_conv_slots(desc, indices[:1])",
        ),
    ],
)

patch_file(
    "srt/model_loader/weight_utils.py",
    [
        (
            '        else:\n'
            '            with safetensors.safe_open(st_file, framework="pt", device="cpu") as f:\n'
            '                for name in f.keys():\n'
            '                    yield name, f.get_tensor(name)',
            '        elif os.environ.get("SGLANG_HY4_UMA_FADVISE", "1") == "1" and ("dflash" in st_file or os.path.getsize(st_file) > (4700 << 20)):\n'
            '            import ctypes as _st_ct, json as _st_json, struct as _st_struct\n'
            '            _ST_DT = {\n'
            '                "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,\n'
            '                "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8,\n'
            '                "U8": torch.uint8, "BOOL": torch.bool, "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,\n'
            '            }\n'
            '            _fadv = getattr(os, "posix_fadvise", None)\n'
            '            _dont = getattr(os, "POSIX_FADV_DONTNEED", None)\n'
            '            with open(st_file, "rb") as _fh:\n'
            '                _fd = _fh.fileno()\n'
            '                _hlen = _st_struct.unpack("<Q", _fh.read(8))[0]\n'
            '                _hdr = _st_json.loads(_fh.read(_hlen))\n'
            '                _base = 8 + _hlen\n'
            '                _items = [(v["data_offsets"][0], v["data_offsets"][1], k, v["dtype"], v["shape"]) for k, v in _hdr.items() if k != "__metadata__"]\n'
            '                _items.sort(key=lambda x: x[0])\n'
            '                _evict_from = 0\n'
            '                for _s0, _s1, _name, _dts, _shp in _items:\n'
            '                    _nb = _s1 - _s0\n'
            '                    _dt = _ST_DT[_dts]\n'
            '                    if _nb == 0:\n'
            '                        _t = torch.empty(_shp, dtype=_dt)\n'
            '                    else:\n'
            '                        _fh.seek(_base + _s0)\n'
            '                        _buf = bytearray(_nb)\n'
            '                        _mv = memoryview(_buf)\n'
            '                        _got = 0\n'
            '                        _chk = 64 << 20\n'
            '                        while _got < _nb:\n'
            '                            _end = min(_nb, _got + _chk)\n'
            '                            _r = _fh.readinto(_mv[_got:_end])\n'
            '                            if not _r:\n'
            '                                raise EOFError(f"Short read on {st_file}: {_name}")\n'
            '                            if _fadv is not None and _dont is not None and _r >= (32 << 20):\n'
            '                                try:\n'
            '                                    _fadv(_fd, _base + _s0 + _got, _r, _dont)\n'
            '                                except OSError:\n'
            '                                    pass\n'
            '                            _got += _r\n'
            '                        del _mv\n'
            '                        _t = torch.frombuffer(_buf, dtype=_dt).reshape(_shp)\n'
            '                    yield _name, _t\n'
            '                    del _t\n'
            '                    if _nb > 0:\n'
            '                        del _buf\n'
            '                    if _fadv is not None and _dont is not None and (_s1 - _evict_from) >= (64 << 20):\n'
            '                        try:\n'
            '                            _fadv(_fd, _base + _evict_from, _s1 - _evict_from, _dont)\n'
            '                        except OSError:\n'
            '                            pass\n'
            '                        _evict_from = _s1\n'
            '                if _fadv is not None and _dont is not None:\n'
            '                    try:\n'
            '                        _fadv(_fd, 0, 0, _dont)\n'
            '                    except OSError:\n'
            '                        pass\n'
            '            try:\n'
            '                _st_ct.CDLL("libc.so.6").malloc_trim(0)\n'
            '            except Exception:\n'
            '                pass\n'
            '        else:\n'
            '            with safetensors.safe_open(st_file, framework="pt", device="cpu") as f:\n'
            '                for name in f.keys():\n'
            '                    yield name, f.get_tensor(name)',
        ),
    ],
)

patch_file(
    "srt/model_executor/model_runner.py",
    [
        (
            "        warmup_bf16_gemms(self.model, max_m)",
            "        warmup_bf16_gemms(self.model, max_m)\n"
            "        import gc as _wgc; _wgc.collect(); torch.cuda.empty_cache()",
        ),
    ],
)

patch_file(
    "srt/models/deepseek_v2.py",
    [
        (
            "        self.weight = nn.Parameter(\n"
            "            torch.empty(\n"
            "                (config.n_routed_experts, config.hidden_size),\n"
            "                dtype=(\n"
            "                    torch.float32\n"
            "                    if getattr(config, \"router_fp32\", False)\n"
            "                    else torch.get_default_dtype()\n"
            "                ),\n"
            "            )\n"
            "        )",
            "        import os as _gt_os\n"
            "        from sglang.srt.distributed.parallel_state import get_tp_group as _gt_tp\n"
            "        _gt_grp = _gt_tp()\n"
            "        _gt_ws = _gt_grp.world_size\n"
            "        _gate_tp = (\n"
            "            _gt_os.environ.get(\"KIMI_JANGT_TP_SPLIT_REPL\", \"1\") == \"1\"\n"
            "            and config.n_routed_experts >= 256\n"
            "            and _gt_ws > 1\n"
            "            and (config.n_routed_experts % _gt_ws) == 0\n"
            "        )\n"
            "        self._jangt_tp_gate = _gate_tp\n"
            "        _gate_rows = (\n"
            "            config.n_routed_experts // _gt_ws\n"
            "            if _gate_tp\n"
            "            else config.n_routed_experts\n"
            "        )\n"
            "        self.weight = nn.Parameter(\n"
            "            torch.empty(\n"
            "                (_gate_rows, config.hidden_size),\n"
            "                dtype=(\n"
            "                    torch.float32\n"
            "                    if getattr(config, \"router_fp32\", False)\n"
            "                    else torch.get_default_dtype()\n"
            "                ),\n"
            "            )\n"
            "        )\n"
            "        if _gate_tp:\n"
            "            _gr = _gt_grp.rank_in_group\n"
            "            def _gate_wl(param, loaded_weight):\n"
            "                _sz = param.shape[0]\n"
            "                param.data.copy_(loaded_weight.narrow(0, _gr * _sz, _sz))\n"
            "            self.weight.weight_loader = _gate_wl",
        ),
        (
            "        return logits",
            "        if getattr(self, \"_jangt_tp_gate\", False):\n"
            "            from sglang.srt.distributed.parallel_state import get_tp_group as _gt_tp\n"
            "            logits = _gt_tp().all_gather(logits.contiguous(), dim=-1)\n"
            "        return logits",
        ),
    ],
)

patch_file(
    "srt/model_executor/model_runner_components/cuda_graph_setup.py",
    [
        (
            "    runner = GraphRunnerCls(model_runner)",
            "    runner = GraphRunnerCls(model_runner)\n"
            "    import gc as _cg_gc; _cg_gc.collect(); torch.cuda.empty_cache()",
        ),
    ],
)

print("[kimi-jangt] ALL patches applied & AST-verified cleanly!")
