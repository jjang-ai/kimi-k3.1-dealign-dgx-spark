#!/usr/bin/env python3
from __future__ import annotations

import ast
import os

MARK = "# HY4_ROCE_PATCH"
ROOT = "/sgl-workspace/sglang/python/sglang/srt"

def patch(path: str, edits: list[tuple[str, str]]) -> None:
    s = open(path).read()
    if MARK in s:
        print(f"[hy4-roce] {os.path.basename(path)}: already patched")
        return
    for a, b in edits:
        n = s.count(a)
        assert n == 1, f"{path}: anchor found {n}x:\n{a}"
        s = s.replace(a, b)
    s = s.rstrip("\n") + f"\n{MARK}\n"
    ast.parse(s)
    open(path, "w").write(s)
    print(f"[hy4-roce] {os.path.basename(path)}: patched")

PYNCCL_HELPERS = '''

_hy4_roce_runtimes = []

def hy4_roce_check():
    """Raise if any RoCE runtime timed out (called after each step's results are synchronized)."""
    for rt in _hy4_roce_runtimes:
        rt.check_health()

def _hy4_roce_build(group, device):
    import importlib
    import json

    mod = importlib.import_module(os.environ.get("SGLANG_ROCE_MODULE", "b12x.comm.roce_ring"))
    max_size = int(os.environ.get("SGLANG_ROCE_MAX_SIZE", "262144"))
    gather = min(int(os.environ.get("SGLANG_ROCE_GATHER", "0") or 0), max_size)
    rt = mod.AllReduce.from_exchange_group(
        exchange_group=group, device=device, max_size=max_size, max_gather_bytes=gather,
    )
    rt.prepare((torch.bfloat16, torch.float32), padded_gather=gather > 0)
    _hy4_roce_runtimes.append(rt)
    logger.info("HY4_ROCE_READY %s", json.dumps({k: v for k, v in rt.stats().items()
                                                  if isinstance(v, (int, float, str, bool))}))
    return rt

class PyNcclCommunicator:'''

PYNCCL_METHODS = '''        self.disabled = True

    # ---- HY4_ROCE: RoCE one-shot route for small all-reduces ----
    def attach_roce(self, group, device_group=None):
        self.roce = None
        self._roce_logged = False
        if self.world_size > 1 and self.available and os.environ.get("SGLANG_HY4_PREWARM_NCCL_SIMPLE", "1") == "1":
            # Pre-warm THIS single PyNcclCommunicator's Simple-protocol RDMA channels before weight load
            # and route eager >2 MiB collectives through PyNcclCommunicator so ProcessGroupNCCL never
            # initializes a duplicate ncclComm_t (reclaiming +1.35 GiB/rank = +5.40 GiB across 4 Sparks!).
            with self.change_state(enable=True):
                _pw = torch.zeros((524288,), dtype=torch.float32, device=self.device)
                _pw_out = torch.empty((524288 * self.world_size,), dtype=torch.float32, device=self.device)
                self.all_reduce(_pw)
                self.all_gather(_pw_out, _pw)
            torch.cuda.synchronize(self.device)
            del _pw, _pw_out
            torch.cuda.empty_cache()
            logger.info("[hy4-roce] pre-warmed single PyNcclCommunicator Simple RDMA channels (+1.35 GiB/rank saved!)")
        if os.environ.get("SGLANG_ROCE_ALLREDUCE", "0") != "1" or self.world_size == 1:
            return
        self.roce = _hy4_roce_build(group, self.device)

    def roce_capture(self, stream):
        if getattr(self, "_roce_shared", False):
            return nullcontext()
        rt = getattr(self, "roce", None)
        return rt.capture(stream=stream) if rt is not None else nullcontext()

    def should_roce(self, tensor, op=ReduceOp.SUM):
        rt = getattr(self, "roce", None)
        if rt is None:
            return False
        ok = (op == ReduceOp.SUM and tensor.dtype in (torch.bfloat16, torch.float32)
              and rt.should_allreduce(tensor))
        if ok and not self._roce_logged:
            logger.info("HY4_ROCE_ROUTE rank=%d dtype=%s bytes=%d", self.rank, tensor.dtype,
                        tensor.numel() * tensor.element_size())
            self._roce_logged = True
        return ok

    def roce_gather_ok(self, output_tensor, input_tensor):
        rt = getattr(self, "roce", None)
        if rt is None or rt.max_gather_bytes <= 0 or input_tensor.dim() == 0:
            return False
        if not output_tensor.is_contiguous() or output_tensor.numel() != input_tensor.numel() * self.world_size:
            return False
        if input_tensor.numel() * input_tensor.element_size() > rt.max_gather_bytes:
            return False
        return rt.should_all_gather(input_tensor, 0)

    def roce_all_gather(self, output_tensor, input_tensor):
        out = output_tensor.view(self.world_size * input_tensor.shape[0], *input_tensor.shape[1:])
        self.roce.all_gather(input_tensor, dim=0, out=out, stream=self._resolve_stream())
        if not getattr(self, "_roce_gather_logged", False):
            logger.info("HY4_ROCE_GATHER_ROUTE rank=%d dtype=%s bytes=%d", self.rank, input_tensor.dtype,
                        input_tensor.numel() * input_tensor.element_size())
            self._roce_gather_logged = True

    def roce_rs_ok(self, output_tensor, input_tensor):
        rt = getattr(self, "roce", None)
        if rt is None or not hasattr(rt, "should_reduce_scatter") or input_tensor.dim() == 0:
            return False
        if not output_tensor.is_contiguous() or output_tensor.numel() * self.world_size != input_tensor.numel():
            return False
        return rt.should_reduce_scatter(input_tensor, 0)

    def roce_reduce_scatter(self, output_tensor, input_tensor):
        out = output_tensor.view(input_tensor.shape[0] // self.world_size, *input_tensor.shape[1:])
        self.roce.reduce_scatter(input_tensor, dim=0, out=out, stream=self._resolve_stream())
        if not getattr(self, "_roce_rs_logged", False):
            logger.info("HY4_ROCE_RS_ROUTE rank=%d dtype=%s bytes=%d", self.rank, input_tensor.dtype,
                        input_tensor.numel() * input_tensor.element_size())
            self._roce_rs_logged = True

    def _resolve_stream(self) -> torch.cuda.Stream:'''

PYNCCL_EDITS = [
    ("import logging\nfrom contextlib import contextmanager\n",
     "import logging\nimport os\nfrom contextlib import contextmanager, nullcontext\n"),
    ("\n\nclass PyNcclCommunicator:", PYNCCL_HELPERS),
    ("        self.disabled = True\n\n    def _resolve_stream(self) -> torch.cuda.Stream:", PYNCCL_METHODS),
    ("        stream = self._resolve_stream()\n        self.nccl.ncclAllReduce(\n"
     "            buffer_type(tensor.data_ptr()),\n",
     "        stream = self._resolve_stream()\n"
     "        if self.should_roce(tensor, op):\n"
     "            self.roce.all_reduce(tensor, out=tensor, stream=stream)\n"
     "            return\n"
     "        self.nccl.ncclAllReduce(\n"
     "            buffer_type(tensor.data_ptr()),\n"),
    ("        stream = self._resolve_stream()\n        self.nccl.ncclAllReduce(\n"
     "            buffer_type(in_tensor.data_ptr()),  # sendbuff\n",
     "        stream = self._resolve_stream()\n"
     "        if self.should_roce(in_tensor, op):\n"
     "            return self.roce.all_reduce(in_tensor, out=out_tensor, stream=stream)\n"
     "        self.nccl.ncclAllReduce(\n"
     "            buffer_type(in_tensor.data_ptr()),  # sendbuff\n"),
    ("        stream = self._resolve_stream()\n\n        if sizes is not None:\n"
     "            split_offset = 0\n\n            self.nccl.ncclGroupStart()\n            for root, split_size in enumerate(sizes):\n                dst_slice = output_tensor[",
     "        if sizes is None and self.roce_gather_ok(output_tensor, input_tensor):\n"
     "            self.roce_all_gather(output_tensor, input_tensor)\n"
     "            return\n"
     "        stream = self._resolve_stream()\n\n        if sizes is not None:\n"
     "            split_offset = 0\n\n            self.nccl.ncclGroupStart()\n            for root, split_size in enumerate(sizes):\n                dst_slice = output_tensor["),
    ("        stream = self._resolve_stream()\n\n        if sizes is not None:\n"
     "            split_offset = 0\n            self.nccl.ncclGroupStart()\n            for root, split_size in enumerate(sizes):\n                chunk = input_tensor[",
     "        if sizes is None and op == ReduceOp.SUM and self.roce_rs_ok(output_tensor, input_tensor):\n"
     "            self.roce_reduce_scatter(output_tensor, input_tensor)\n"
     "            return\n"
     "        stream = self._resolve_stream()\n\n        if sizes is not None:\n"
     "            split_offset = 0\n            self.nccl.ncclGroupStart()\n            for root, split_size in enumerate(sizes):\n                chunk = input_tensor["),
]

PS_EDITS = [
    ("                is_symmetric_memory_enabled=self.is_symmetric_memory_enabled(),\n"
     "            )\n\n        self.pymscclpp_comm: Optional[PyMscclppCommunicator] = None\n",
     "                is_symmetric_memory_enabled=self.is_symmetric_memory_enabled(),\n"
     "            )\n"
     "            if group_name == \"tp\":\n"
     "                self.pynccl_comm.attach_roce(self.cpu_group, self.device_group)\n"
     "            else:\n"
     "                self.pynccl_comm.roce = None\n"
     "\n        self.pymscclpp_comm: Optional[PyMscclppCommunicator] = None\n"),
    ("            with maybe_pynccl_context, maybe_pymscclpp_context:\n"
     "                yield graph_capture_context\n",
     "            maybe_roce_context = (\n"
     "                pynccl_comm.roce_capture(stream) if pynccl_comm is not None else nullcontext()\n"
     "            )\n"
     "            with maybe_pynccl_context, maybe_pymscclpp_context, maybe_roce_context:\n"
     "                yield graph_capture_context\n"),
    ("        torch_symm_mem_comm = self.torch_symm_mem_comm\n"
     "        if pynccl_comm is not None and not pynccl_comm.disabled:\n"
     "            pynccl_comm.all_reduce(input_)\n",
     "        torch_symm_mem_comm = self.torch_symm_mem_comm\n"
     "        if (pynccl_comm is not None and pynccl_comm.disabled\n"
     "                and getattr(pynccl_comm, \"roce\", None) is not None and pynccl_comm.should_roce(input_)):\n"
     "            pynccl_comm.roce.all_reduce(input_, out=input_, stream=pynccl_comm._resolve_stream())\n"
     "        elif pynccl_comm is not None and pynccl_comm.available:\n"
     "            with pynccl_comm.change_state(enable=True):\n"
     "                pynccl_comm.all_reduce(input_)\n"),
    ("        pynccl_comm = self.get_available_pynccl_comm()\n"
     "        if pynccl_comm is not None and (\n"
     "            not pynccl_comm.disabled or self.is_symmetric_memory_enabled()\n"
     "        ):\n"
     "            self.debug_check_symmetric_mempool(\n"
     "                self, {\"output\": output}, \"all_gather_into_tensor\"\n"
     "            )\n",
     "        pynccl_comm = self.get_available_pynccl_comm()\n"
     "        if (pynccl_comm is not None and pynccl_comm.disabled\n"
     "                and getattr(pynccl_comm, \"roce\", None) is not None\n"
     "                and pynccl_comm.roce_gather_ok(output, input)):\n"
     "            pynccl_comm.roce_all_gather(output, input)\n"
     "            return\n"
     "        if pynccl_comm is not None and pynccl_comm.available:\n"
     "            self.debug_check_symmetric_mempool(\n"
     "                self, {\"output\": output}, \"all_gather_into_tensor\"\n"
     "            )\n"),
    ("        pynccl_comm = self.get_available_pynccl_comm()\n"
     "        if pynccl_comm is not None and (\n"
     "            not pynccl_comm.disabled or self.is_symmetric_memory_enabled()\n"
     "        ):\n"
     "            self.debug_check_symmetric_mempool(\n"
     "                self, {\"output\": output, \"input\": input}, \"reduce_scatter_tensor\"\n"
     "            )\n",
     "        pynccl_comm = self.get_available_pynccl_comm()\n"
     "        if (pynccl_comm is not None and pynccl_comm.disabled\n"
     "                and getattr(pynccl_comm, \"roce\", None) is not None\n"
     "                and pynccl_comm.roce_rs_ok(output, input)):\n"
     "            pynccl_comm.roce_reduce_scatter(output, input)\n"
     "            return output\n"
     "        if pynccl_comm is not None and pynccl_comm.available:\n"
     "            self.debug_check_symmetric_mempool(\n"
     "                self, {\"output\": output, \"input\": input}, \"reduce_scatter_tensor\"\n"
     "            )\n"),
    ("        pynccl_comm = self.get_available_pynccl_comm()\n"
     "        if pynccl_comm is not None and not pynccl_comm.disabled:\n"
     "            pynccl_comm.all_to_all_single(output, input)\n",
     "        pynccl_comm = self.get_available_pynccl_comm()\n"
     "        if pynccl_comm is not None and pynccl_comm.available:\n"
     "            with pynccl_comm.change_state(enable=True):\n"
     "                pynccl_comm.all_to_all_single(output, input)\n"),
    ("        pynccl_comm = self.get_available_pynccl_comm()\n"
     "        if pynccl_comm is not None and not pynccl_comm.disabled:\n"
     "            pynccl_comm.broadcast(input_, src=src)\n",
     "        pynccl_comm = self.get_available_pynccl_comm()\n"
     "        if pynccl_comm is not None and pynccl_comm.available and input_.is_cuda:\n"
     "            with pynccl_comm.change_state(enable=True):\n"
     "                pynccl_comm.broadcast(input_, src=src)\n"),
    ("        _DCP = init_model_parallel_group(\n"
     "            dcp_group_ranks,\n",
     "        _DCP = _TP if decode_context_parallel_size == tensor_model_parallel_size else init_model_parallel_group(\n"
     "            dcp_group_ranks,\n"),
    ("        gathered_configs = [None for _ in range(world_size)]\n"
     "        torch.distributed.all_gather_object(gathered_configs, local_config)\n",
     "        gathered_configs = [None for _ in range(world_size)]\n"
     "        torch.distributed.all_gather_object(\n"
     "            gathered_configs, local_config, group=_WORLD.cpu_group if _WORLD is not None else None\n"
     "        )\n"),
]

BRP = f"{ROOT}/managers/scheduler_components/batch_result_processor.py"

def patch_brp() -> None:
    s = open(BRP).read()
    if MARK in s:
        print("[hy4-roce] batch_result_processor.py: already patched")
        return
    n = s.count("result.copy_done.synchronize()\n")
    assert n >= 1, "no copy_done.synchronize() in batch_result_processor"
    s = s.replace("result.copy_done.synchronize()\n", "result.copy_done.synchronize(); _hy4_roce_check()\n")
    anchor = "import torch\n"
    assert s.count(anchor) >= 1
    s = s.replace(
        anchor,
        anchor
        + "from sglang.srt.distributed.device_communicators.pynccl import "
        "hy4_roce_check as _hy4_roce_check\n",
        1,
    )
    s = s.rstrip("\n") + f"\n{MARK}\n"
    ast.parse(s)
    open(BRP, "w").write(s)
    print(f"[hy4-roce] batch_result_processor.py: patched ({n} health checks)")

def patch_spec_tp_sync() -> None:
    p = f"{ROOT}/speculative/spec_tp_sync.py"
    if not os.path.exists(p):
        return
    s = open(p).read()
    if MARK in s:
        print("[hy4-roce] spec_tp_sync.py: already patched")
        return
    anchor = (
        "    def sync(self, site: SpecTpSyncSite, values: torch.Tensor) -> torch.Tensor:\n"
        "        if site in self._sites:\n"
        "            self._tp_group.broadcast(values, src=0)\n"
        "        return values\n"
    )
    assert s.count(anchor) == 1, f"anchor count {s.count(anchor)} in spec_tp_sync.py"
    rep = (
        "    def sync(self, site: SpecTpSyncSite, values: torch.Tensor) -> torch.Tensor:\n"
        "        if site in self._sites:\n"
        "            _pynccl = getattr(self._tp_group, \"pynccl_comm\", None)\n"
        "            if (\n"
        "                _pynccl is not None\n"
        "                and getattr(_pynccl, \"roce\", None) is not None\n"
        "                and values.is_cuda\n"
        "                and values.numel() <= 1024\n"
        "                and values.dtype in (torch.int32, torch.int64)\n"
        "            ):\n"
        "                _i32 = values.to(torch.int32).contiguous()\n"
        "                _g = self._tp_group.all_gather(_i32.view(torch.float32)[None], dim=0)\n"
        "                _r0 = _g[0].view(torch.int32).view_as(values)\n"
        "                values.copy_(_r0.to(values.dtype))\n"
        "                return values\n"
        "            self._tp_group.broadcast(values, src=0)\n"
        "        return values\n"
    )
    s = s.replace(anchor, rep).rstrip("\n") + f"\n{MARK}\n"
    ast.parse(s)
    open(p, "w").write(s)
    print("[hy4-roce] spec_tp_sync.py: patched (RoCE float32 all_gather for small syncs)")

if __name__ == "__main__":
    patch(f"{ROOT}/distributed/device_communicators/pynccl.py", PYNCCL_EDITS)
    patch(f"{ROOT}/distributed/parallel_state.py", PS_EDITS)
    patch_brp()
    patch_spec_tp_sync()
