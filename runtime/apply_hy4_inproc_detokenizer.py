#!/usr/bin/env python3
from __future__ import annotations

import ast
import os

import sglang

ROOT = os.path.dirname(sglang.__file__)
MARK = "# HY4_INPROC_DETOKENIZER"
P = os.path.join(ROOT, "srt/entrypoints/engine.py")

ANCHOR = """        if get_serving().detokenizer_worker_num <= 1:
            proc = mp.Process(
                target=run_detokenizer_process_func,
                args=(server_args, port_args),
            )
            proc.start()
            processes.append(proc)
            names.append("detokenizer")
            return processes, names"""

REPLACEMENT = """        if get_serving().detokenizer_worker_num <= 1:
            import os as _hy4_os
            if _hy4_os.environ.get("SGLANG_HY4_INPROC_DETOKENIZER", "1") == "1":
                import threading as _hy4_threading
                import traceback as _hy4_tb
                import sglang.srt.managers.detokenizer_manager as _hy4_dm
                from sglang.srt.managers.detokenizer_manager import DetokenizerManager as _Hy4DetokMgr

                # Avoid duplicate Prometheus 'sglang:process_cpu_seconds' registration in PID 1
                if hasattr(_hy4_dm, "start_cpu_monitor_thread"):
                    _hy4_dm.start_cpu_monitor_thread = lambda *a, **kw: None

                _ready = _hy4_threading.Event()
                _err = []

                def _hy4_detok_thread():
                    mgr = None
                    try:
                        mgr = _Hy4DetokMgr(server_args, port_args)
                        _ready.set()
                        mgr.event_loop()
                    except Exception as _e:
                        _err.append(_e)
                        _ready.set()
                        logger.error(f"[hy4_inproc_detok] DetokenizerManager thread error: {_hy4_tb.format_exc()}")
                        if mgr is not None:
                            mgr.maybe_clear_socket_mapping()

                _t = _hy4_threading.Thread(target=_hy4_detok_thread, name="hy4-inproc-detokenizer", daemon=True)
                _t.start()
                _ready.wait(timeout=30.0)
                if _err:
                    raise _err[0]
                logger.info("[hy4_inproc_detok] DetokenizerManager running in-process thread (saved ~1.21 GiB RSS on rank 0)")
                return processes, names
            proc = mp.Process(
                target=run_detokenizer_process_func,
                args=(server_args, port_args),
            )
            proc.start()
            processes.append(proc)
            names.append("detokenizer")
            return processes, names"""

ANCHOR_WORKER = """        # Launch scheduler processes
        # Passed only when there is one: this hook is an override point, and a
        # subclass written against the three-argument signature must keep working.
        launch_kwargs = (
            {"placement_group": placement_group} if placement_group is not None else {}
        )
        scheduler_init_result, scheduler_procs = cls._launch_scheduler_processes(
            server_args, port_args, run_scheduler_process_func, **launch_kwargs
        )"""

REPLACEMENT_WORKER = """        # HY4_INPROC_WORKER: On single-GPU follower nodes (node_rank >= 1), run the single
        # Scheduler directly in PID 1 instead of spawning a second ~1.4 GiB Python+PyTorch child!
        import os as _hy4_wos
        if (
            _hy4_wos.environ.get("SGLANG_HY4_INPROC_WORKER", "1") == "1"
            and get_parallel().node_rank >= 1
            and get_parallel().num_dp_ranks <= 1
            and get_parallel().pp_size == 1
            and not envs.SGLANG_RUST_SERVER.get()
            and placement_group is None
        ):
            _pp_rng, _tp_rng, _pp_per, _tp_per = _calculate_rank_ranges(get_parallel().node_rank)
            if len(_pp_rng) == 1 and len(_tp_rng) == 1:
                _pp_r = next(iter(_pp_rng))
                _tp_r = next(iter(_tp_rng))
                _gpu_id = (
                    get_device().base_gpu_id
                    + ((_pp_r % _pp_per) * _tp_per)
                    + (_tp_r % _tp_per) * get_device().gpu_id_step
                )
                _host = get_serving().host
                _port = get_serving().port
                _metrics = get_observability().enable_metrics
                _node_r = get_parallel().node_rank

                class _Hy4InProcPipe:
                    def send(self, _info):
                        launch_dummy_health_check_server(_host, _port, _metrics)

                restore_context(context_before_publish)
                logger.info(
                    "[hy4_inproc_worker] Running TP%d scheduler directly in PID 1 "
                    "(saved ~1.4 GiB duplicate Python+PyTorch RSS on node_rank=%d)",
                    _tp_r,
                    _node_r,
                )
                run_scheduler_process_func(
                    server_args, port_args, _gpu_id, _tp_r, _pp_r, None, _Hy4InProcPipe()
                )
                raise SystemExit(0)

        # Launch scheduler processes
        # Passed only when there is one: this hook is an override point, and a
        # subclass written against the three-argument signature must keep working.
        launch_kwargs = (
            {"placement_group": placement_group} if placement_group is not None else {}
        )
        scheduler_init_result, scheduler_procs = cls._launch_scheduler_processes(
            server_args, port_args, run_scheduler_process_func, **launch_kwargs
        )"""

src = open(P).read()
if MARK in src:
    print("[hy4-inproc-detok] engine.py already patched")
else:
    n = src.count(ANCHOR)
    assert n == 1, f"[hy4-inproc-detok] anchor found {n}x in engine.py"
    n2 = src.count(ANCHOR_WORKER)
    assert n2 == 1, f"[hy4-inproc-detok] worker anchor found {n2}x in engine.py"
    src = f"{MARK}\n" + src.replace(ANCHOR, REPLACEMENT).replace(ANCHOR_WORKER, REPLACEMENT_WORKER)
    ast.parse(src)
    open(P, "w").write(src)
    print("[hy4-inproc-detok] patched engine.py (in-proc detokenizer on rank0 -1.21 GiB + in-proc worker on rank>=1 -1.4 GiB)")
