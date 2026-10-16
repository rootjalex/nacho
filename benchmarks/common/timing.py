"""Timing helpers shared by the benchmark scripts.

A GPU measurement runs config.GPU_WARMUP_COUNT untimed warmup call(s), then
config.GPU_ITER_COUNT timed calls on the same, warm operands (no cache flushing in
between), and reports the minimum. A host measurement runs config.WARMUP_COUNT untimed
iterations, then config.ITER_COUNT timed ones, and reports a trimmed mean, dropping
config.TRIM samples from each tail.
"""

import argparse
import gc
import time

import numpy as np
import torch

import config


def flush_gpu_state():
    """Drop cached allocations and push stale data out of L2 between measurements."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.empty(int(40 * (1024 ** 2)), dtype=torch.int8, device="cuda").zero_()
    torch.cuda.synchronize()


def _trimmed_mean(times):
    return float(np.sort(np.array(times))[config.TRIM:-config.TRIM].mean())


def gpu_time(fn):
    """Run fn() on the GPU; return (last result, minimum ms) from CUDA events.

    config.GPU_WARMUP_COUNT untimed calls first, then config.GPU_ITER_COUNT timed calls on
    the same operands, with nothing flushed between them, so every timed call runs warm.
    The reported time is the fastest of them.
    """
    for _ in range(config.GPU_WARMUP_COUNT):
        fn()
    torch.cuda.synchronize()
    times = []
    result = None
    for _ in range(config.GPU_ITER_COUNT):
        if result is not None:
            del result
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True, blocking=True)
        start.record()
        result = fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return result, min(times)


def cpu_time(fn):
    """Run fn() on the host; return (last result, trimmed mean ms)."""
    for _ in range(config.WARMUP_COUNT):
        fn()
    times = []
    result = None
    for _ in range(config.ITER_COUNT):
        if result is not None:
            del result
        started = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - started) * 1000)
    return result, _trimmed_mean(times)


def timer_for(device):
    return gpu_time if device == "cuda" else cpu_time


def launch_args(device):
    """Trailing arguments the generated GPU kernels take, empty on the CPU.

    Spliced into a call as `kernel(a, b, *launch_args(device))`. The generated wrappers
    carry their own defaults, so passing these explicitly is what keeps every script on
    the geometry in config rather than on whatever the compiler emitted.
    """
    return (config.NUM_BLOCKS, config.THREADS_PER_BLOCK) if device == "cuda" else ()


def parse_sweep_args(description, end_default=1600, gpu_only=False, add_arguments=None):
    """The argument set every matrix-pair sweep takes.

    end_default varies per benchmark: the reductions run out of memory well before the end
    of the matrix list, so they stop earlier. gpu_only drops the device choice for kernels
    generated only for CUDA. add_arguments, if given, is called with the parser to add a
    benchmark's own flags.
    """
    parser = argparse.ArgumentParser(description=description)
    if not gpu_only:
        parser.add_argument("--device", choices=["cpu", "cuda", "both"], default="both",
                            help="which device's benchmark to run (default: both)")
    parser.add_argument("--start", type=int, default=0,
                        help="first index into the matrix list (default: 0)")
    parser.add_argument("--end", type=int, default=end_default,
                        help=f"one past the last index into the matrix list "
                             f"(default: {end_default})")
    parser.add_argument("--no-plot", action="store_true",
                        help="print results without writing figures or .npz files")
    if add_arguments is not None:
        add_arguments(parser)
    args = parser.parse_args()
    if gpu_only:
        args.device = "cuda"
    args.devices = ["cpu", "cuda"] if args.device == "both" else [args.device]
    return args
