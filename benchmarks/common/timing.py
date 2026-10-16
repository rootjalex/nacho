"""Timing helpers shared by the benchmark scripts.

A GPU measurement runs config.GPU_WARMUP_COUNT untimed warmup call(s), then
config.GPU_ITER_COUNT timed calls on the same, warm operands (no cache flushing in
between), and reports the minimum. A host measurement runs config.WARMUP_COUNT untimed
iterations, then config.ITER_COUNT timed ones, and reports a trimmed mean, dropping
config.TRIM samples from each tail.
"""

import argparse
import functools
import gc
import time

import numpy as np
import torch

import config


@functools.lru_cache(maxsize=None)
def _l2_flush_bytes(device):
    """Bytes to write to flush device's L2: its L2 size, as CUDA reports it
    (cudaDevAttrL2CacheSize)."""
    l2_bytes = torch.cuda.get_device_properties(device).L2_cache_size
    if l2_bytes <= 0:
        raise RuntimeError(f"CUDA reports no L2 cache size for device {device}")
    return l2_bytes


def flush_gpu_state():
    """Drop cached allocations and push stale data out of the current GPU's L2.

    The flush writes a buffer sized from the device's own L2 (see _l2_flush_bytes), so it
    holds on any architecture: 64 MiB on a GPU with a 64 MiB L2, for example. Called
    between matrices, never between the timed calls of one measurement."""
    gc.collect()
    torch.cuda.empty_cache()
    device = torch.cuda.current_device()
    torch.empty(_l2_flush_bytes(device), dtype=torch.int8, device=device).zero_()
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


def gpu_launch(launch_config):
    """(num_blocks, threads_per_block) to launch a GPU kernel with: config.FIXED_LAUNCH if
    set (both NACHO_NUM_BLOCKS and NACHO_THREADS_PER_BLOCK given), otherwise the kernel's
    occupancy-guided configuration, from launch_config() (e.g.
    nacho.gpu_spmv_dense_x_f32_launch_config)."""
    if config.FIXED_LAUNCH is not None:
        return tuple(config.FIXED_LAUNCH)
    return tuple(launch_config())


def launch_args(device):
    """Trailing launch arguments for a generated kernel call, empty on the CPU.

    Spliced into a call as `kernel(a, b, *launch_args(device))`. On the GPU this is
    config.FIXED_LAUNCH if set (both NACHO_NUM_BLOCKS and NACHO_THREADS_PER_BLOCK given),
    otherwise nothing, so the wrapper launches at the kernel's occupancy-guided
    configuration.
    """
    if device == "cuda" and config.FIXED_LAUNCH is not None:
        return tuple(config.FIXED_LAUNCH)
    return ()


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
