#!/usr/bin/env python3
from __future__ import annotations

import ast
import os

import sglang

ROOT = os.path.dirname(sglang.__file__)
MARK = "# HY4_UMA_FADVISE"
PATH = os.path.join(ROOT, "srt/model_loader/weight_utils.py")

EDITS = [
    (
        """    prefetch_handle = None
    if prefetch and not disable_mmap:""",
        """    if os.environ.get("SGLANG_HY4_UMA_FADVISE", "1") == "1":
        prefetch = False
    prefetch_handle = None
    if prefetch and not disable_mmap:""",
    ),
    (
        """        if drop_cache_after_load:
            _drop_file_cache_after_load(st_file)""",
        """        if drop_cache_after_load or os.environ.get("SGLANG_HY4_UMA_FADVISE", "1") == "1":
            _drop_file_cache_after_load(st_file)""",
    ),
    (
        """            with safetensors.safe_open(st_file, framework="pt", device="cpu") as f:
                result = {k: f.get_tensor(k) for k in f.keys()}
        return result""",
        """            with safetensors.safe_open(st_file, framework="pt", device="cpu") as f:
                result = {k: f.get_tensor(k) for k in f.keys()}
        if os.environ.get("SGLANG_HY4_UMA_FADVISE", "1") == "1":
            _drop_file_cache_after_load(st_file)
        return result""",
    ),
]

src = open(PATH).read()
if MARK in src:
    print("[hy4-uma-fadvise] weight_utils.py already patched")
else:
    for old, new in EDITS:
        n = src.count(old)
        assert n >= 1, f"[hy4-uma-fadvise] anchor found {n}x:\n{old}"
        src = src.replace(old, new)
    src = f"{MARK}\n" + src
    ast.parse(src)
    open(PATH, "w").write(src)
    print("[hy4-uma-fadvise] patched weight_utils.py (single + multi-thread safetensors fadvise)")

                                                                                                   
DWL = os.path.join(ROOT, "srt/models/deepseek_common/deepseek_weight_loader.py")
dwl_src = open(DWL).read()
if MARK in dwl_src:
    print("[hy4-uma-fadvise] deepseek_weight_loader.py already patched")
else:
    old_async = "                use_async_loading = should_async_load(loaded_weight)"
    new_async = (
        '                use_async_loading = (\n'
        '                    False\n'
        '                    if __import__("os").environ.get("SGLANG_HY4_UMA_FADVISE", "1") == "1"\n'
        '                    else should_async_load(loaded_weight)\n'
        '                )'
    )
    assert dwl_src.count(old_async) == 1, f"anchor count {dwl_src.count(old_async)} in deepseek_weight_loader.py"
    dwl_src = f"{MARK}\n" + dwl_src.replace(old_async, new_async)
    ast.parse(dwl_src)
    open(DWL, "w").write(dwl_src)
    print("[hy4-uma-fadvise] patched deepseek_weight_loader.py (sync UMA copy, zero tensor queue spike)")

                                                                                                       
VL_PATH = os.path.join(ROOT, "srt/models/hunyuan_v4_vl.py")
if os.path.exists(VL_PATH):
    vl_src = open(VL_PATH).read()
    if MARK not in vl_src:
        old_vit = "        embeddings = self.visual(pixel_values, grid_thw)\n        return torch.cat(embeddings, dim=0)"
        new_vit = (
            "        _vit_cache = getattr(self, '_hy4_vit_lru', None)\n"
            "        if _vit_cache is None:\n"
            "            _vit_cache = {}\n"
            "            self._hy4_vit_lru = _vit_cache\n"
            "        _hkeys = [getattr(it, 'hash', None) for it in items]\n"
            "        _ckey = (tuple(_hkeys), tuple(tuple(g) for g in grid_thw)) if all(k is not None for k in _hkeys) else None\n"
            "        if _ckey is not None and _ckey in _vit_cache:\n"
            "            del pixel_values\n"
            "            return _vit_cache[_ckey].to(device=self.visual.device if hasattr(self.visual, 'device') else 'cuda', non_blocking=True)\n"
            "        embeddings = self.visual(pixel_values, grid_thw)\n"
            "        out_emb = torch.cat(embeddings, dim=0)\n"
            "        if _ckey is not None and out_emb.numel() * 2 <= 8 * 1024 * 1024:\n"
            "            if len(_vit_cache) >= 16:\n"
            "                _vit_cache.pop(next(iter(_vit_cache)))\n"
            "            _vit_cache[_ckey] = out_emb.detach().cpu()\n"
            "        del embeddings, pixel_values\n"
            "        if not torch.cuda.is_current_stream_capturing():\n"
            "            torch.cuda.empty_cache()\n"
            "            try:\n"
            "                __import__('ctypes').CDLL('libc.so.6').malloc_trim(0)\n"
            "            except Exception:\n"
            "                pass\n"
            "        return out_emb"
        )
        assert vl_src.count(old_vit) == 1, f"anchor count {vl_src.count(old_vit)} in hunyuan_v4_vl.py"
        vl_src = f"{MARK}\n" + vl_src.replace(old_vit, new_vit, 1)
        ast.parse(vl_src)
        open(VL_PATH, "w").write(vl_src)
        print("[hy4-uma-fadvise] patched hunyuan_v4_vl.py (post-ViT empty_cache)")

                                                                                                      
FF_PATH = os.path.join(ROOT, "srt/mem_cache/storage/fast_file/fast_file_store.py")
if os.path.exists(FF_PATH):
    ff_src = open(FF_PATH).read()
    if MARK not in ff_src:
        old_r = "                self._readv_exact(fd, buffers)\n            finally:"
        new_r = (
            "                self._readv_exact(fd, buffers)\n"
            "                if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED') and os.environ.get('SGLANG_HY4_UMA_FADVISE', '1') == '1':\n"
            "                    try:\n"
            "                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)\n"
            "                    except OSError:\n"
            "                        pass\n"
            "            finally:"
        )
        old_w = "                self._writev_exact(fd, buffers)\n            finally:"
        new_w = (
            "                self._writev_exact(fd, buffers)\n"
            "                if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED') and os.environ.get('SGLANG_HY4_UMA_FADVISE', '1') == '1':\n"
            "                    try:\n"
            "                        os.fdatasync(fd)\n"
            "                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)\n"
            "                    except OSError:\n"
            "                        pass\n"
            "            finally:"
        )
        assert ff_src.count(old_r) == 1 and ff_src.count(old_w) == 1, "fast_file_store.py anchors mismatch"
        ff_src = f"{MARK}\n" + ff_src.replace(old_r, new_r, 1).replace(old_w, new_w, 1)
        ast.parse(ff_src)
        open(FF_PATH, "w").write(ff_src)
        print("[hy4-uma-fadvise] patched fast_file_store.py (NVMe POSIX_FADV_DONTNEED zero UMA page-cache)")

                                                                                            
                                                                                                            
PH_PATH = os.path.join(ROOT, "srt/mem_cache/pool_host/base.py")
if os.path.exists(PH_PATH):
    ph_src = open(PH_PATH).read()
    if MARK not in ph_src:
        old_res = "HICACHE_HOST_MEMORY_RESERVE_BYTES: int = 10 * (1024**3)"
        new_res = (
            "HICACHE_HOST_MEMORY_RESERVE_BYTES: int = (\n"
            "    int(__import__('os').environ.get('SGLANG_HY4_HICACHE_RESERVE_MB', '1024')) * (1024**2)\n"
            "    if __import__('os').environ.get('SGLANG_HY4_UMA_FADVISE', '1') == '1'\n"
            "    else 10 * (1024**3)\n"
            ")"
        )
        assert ph_src.count(old_res) == 1, "pool_host/base.py reserve anchor mismatch"
        ph_src = f"{MARK}\n" + ph_src.replace(old_res, new_res, 1)
        ast.parse(ph_src)
        open(PH_PATH, "w").write(ph_src)
        print("[hy4-uma-fadvise] patched pool_host/base.py (UMA 1 GiB HiCache reserve vs discrete 10 GiB)")

                                                                                                    
                                                                                
MLA_HOST_PATH = os.path.join(ROOT, "srt/mem_cache/pool_host/mla.py")
if os.path.exists(MLA_HOST_PATH):
    mh_src = open(MLA_HOST_PATH).read()
    if MARK not in mh_src:
        old_pf1 = 'elif self.layout in ("page_first", "page_first_kv_split"):'
        new_pf1 = 'elif self.layout in ("page_first", "page_first_direct", "page_first_kv_split"):'
        old_pf2 = 'if self.layout == "page_first_kv_split":'
        new_pf2 = 'if self.layout in ("page_first", "page_first_direct", "page_first_kv_split"):'
        assert mh_src.count(old_pf1) == 1 and mh_src.count(old_pf2) >= 1, "pool_host/mla.py anchors mismatch"
        mh_src = f"{MARK}\n" + mh_src.replace(old_pf1, new_pf1, 1).replace(old_pf2, new_pf2, 1)
        ast.parse(mh_src)
        open(MLA_HOST_PATH, "w").write(mh_src)
        print("[hy4-uma-fadvise] patched pool_host/mla.py (page_first_direct transpose fix)")

                                                                                          
HCS_PATH = os.path.join(ROOT, "srt/mem_cache/hicache_storage.py")
if os.path.exists(HCS_PATH):
    hcs_src = open(HCS_PATH).read()
    if MARK not in hcs_src:
        old_hg = '                if f.readinto(buf) != expected:\n                    raise IOError(f"Short read for {suffixed}")'
        new_hg = (
            '                if f.readinto(buf) != expected:\n'
            '                    raise IOError(f"Short read for {suffixed}")\n'
            '                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED") and os.environ.get("SGLANG_HY4_UMA_FADVISE", "1") == "1":\n'
            '                    try:\n'
            '                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)\n'
            '                    except OSError:\n'
            '                        pass'
        )
        old_hs = '            value.contiguous().view(dtype=torch.uint8).numpy().tofile(tmp_path)\n            os.replace(tmp_path, tensor_path)'
        new_hs = (
            '            with open(tmp_path, "wb", buffering=0) as _wf:\n'
            '                _wf.write(memoryview(value.contiguous().view(dtype=torch.uint8).numpy()))\n'
            '                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED") and os.environ.get("SGLANG_HY4_UMA_FADVISE", "1") == "1":\n'
            '                    try:\n'
            '                        os.fdatasync(_wf.fileno())\n'
            '                        os.posix_fadvise(_wf.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)\n'
            '                    except OSError:\n'
            '                        pass\n'
            '            os.replace(tmp_path, tensor_path)'
        )
        assert hcs_src.count(old_hg) == 1 and hcs_src.count(old_hs) == 1, "hicache_storage.py anchors mismatch"
        hcs_src = f"{MARK}\n" + hcs_src.replace(old_hg, new_hg, 1).replace(old_hs, new_hs, 1)
        ast.parse(hcs_src)
        open(HCS_PATH, "w").write(hcs_src)
        print("[hy4-uma-fadvise] patched hicache_storage.py (HiCacheFile DCP NVMe POSIX_FADV_DONTNEED)")

                                                                                                                       
HC_CUH_PATH = os.path.join(ROOT, "kernels/jit/csrc/kvcacheio/hicache.cuh")
if os.path.exists(HC_CUH_PATH):
    cuh_src = open(HC_CUH_PATH).read()
    if "HY4_HICACHE_400B" not in cuh_src:
        old_cuh = (
            "#ifdef USE_ROCM\n"
            "  return group_fits(bytes, lanes_per_worker, 128)  ? 128u\n"
            "         : group_fits(bytes, lanes_per_worker, 64) ? 64u\n"
            "         : group_fits(bytes, lanes_per_worker, 32) ? 32u\n"
            "         : group_fits(bytes, lanes_per_worker, 16) ? 16u\n"
            "                                                   : 0u;\n"
            "#else\n"
            "  return group_fits(bytes, lanes_per_worker, 128) ? 128u : 0u;\n"
            "#endif"
        )
        new_cuh = (
            "  // HY4_HICACHE_400B: allow 64/32/16B vectorized PTX L1::no_allocate copy groups on SM12.1 CUDA\n"
            "  return group_fits(bytes, lanes_per_worker, 128)  ? 128u\n"
            "         : group_fits(bytes, lanes_per_worker, 64) ? 64u\n"
            "         : group_fits(bytes, lanes_per_worker, 32) ? 32u\n"
            "         : group_fits(bytes, lanes_per_worker, 16) ? 16u\n"
            "                                                   : 0u;"
        )
        assert cuh_src.count(old_cuh) == 1, "hicache.cuh pick_group_bytes anchor mismatch"
        open(HC_CUH_PATH, "w").write(cuh_src.replace(old_cuh, new_cuh, 1))
        print("[hy4-uma-fadvise] patched hicache.cuh (400B/656B SM12.1 vectorized PTX HiCache)")

HC_PY_PATH = os.path.join(ROOT, "kernels/ops/kvcache/hicache.py")
if os.path.exists(HC_PY_PATH):
    hcp_src = open(HC_PY_PATH).read()
    if MARK not in hcp_src:
        old_gb = "GROUP_BYTES = (128, 64, 32, 16) if _is_hip else (128,)"
        new_gb = "GROUP_BYTES = (128, 64, 32, 16)"
        old_unr = "    if is_gfx95_supported() and not _tiles_across_lanes(element_size, unroll):"
        new_unr = "    if not _tiles_across_lanes(element_size, unroll):"
        assert hcp_src.count(old_gb) == 1 and hcp_src.count(old_unr) == 1, "kernels/ops/kvcache/hicache.py anchors mismatch"
        hcp_src = f"{MARK}\n" + hcp_src.replace(old_gb, new_gb, 1).replace(old_unr, new_unr, 1)
        ast.parse(hcp_src)
        open(HC_PY_PATH, "w").write(hcp_src)
        print("[hy4-uma-fadvise] patched kernels/ops/kvcache/hicache.py (enabled 400B/656B JIT HiCache on CUDA)")

                                                                                                        
                                                              
DEV_PATH = os.path.join(ROOT, "srt/utils/device.py")
if os.path.exists(DEV_PATH):
    dev_src = open(DEV_PATH).read()
    if MARK not in dev_src:
        old_fb = "            total = torch.cuda.mem_get_info(i)[1] // 1024 // 1024  # unit: MiB"
        new_fb = (
            "            _p = torch.cuda.get_device_properties(i)\n"
            "            total = (psutil.virtual_memory().total if getattr(_p, 'is_integrated', False) else _p.total_memory) // 1024 // 1024"
        )
        assert dev_src.count(old_fb) == 1, "srt/utils/device.py _cuda_mem_fallback anchor mismatch"
        dev_src = f"{MARK}\n" + dev_src.replace(old_fb, new_fb, 1)
        ast.parse(dev_src)
        open(DEV_PATH, "w").write(dev_src)
        print("[hy4-uma-fadvise] patched srt/utils/device.py (zero-CUDA-context GB10 UMA capacity query in PID 1)")

                                                                                                                       
                                                                                                                          
                                                                               
HCC_PATH = os.path.join(ROOT, "srt/mem_cache/hybrid_cache/hybrid_cache_controller.py")
if os.path.exists(HCC_PATH):
    hcc_src = open(HCC_PATH).read()
    if MARK not in hcc_src:
        old_hps = (
            "        names = {str(name) for name in self.mem_pool_host.entry_map}\n"
            "        for group in groups:\n"
            "            names = set().union(*self._all_gather_object(sorted(names), group))\n"
            "        schema = sorted(names)"
        )
        new_hps = (
            "        names = {str(name) for name in self.mem_pool_host.entry_map}\n"
            "        if getattr(self, 'pp_size', 1) > 1 or getattr(getattr(self, 'storage_config', None), 'pp_size', 1) > 1:\n"
            "            for group in groups:\n"
            "                names = set().union(*self._all_gather_object(sorted(names), group))\n"
            "        schema = sorted(names)"
        )
        assert hcc_src.count(old_hps) == 1, "hybrid_cache_controller.py _host_pool_schema anchor mismatch"
        hcc_src = f"{MARK}\n" + hcc_src.replace(old_hps, new_hps, 1)
        ast.parse(hcc_src)
        open(HCC_PATH, "w").write(hcc_src)
        print("[hy4-uma-fadvise] patched hybrid_cache_controller.py (zero-Gloo-collective _host_pool_schema for PP=1)")
