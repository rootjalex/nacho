#pragma once

// Support header included by every nacho-generated kernel header.
//
// The code generator assumes a small set of primitives exist: fixed-width integer
// types, an unqualified min()/max(), and — on the GPU path — the CUDA runtime and
// CUB. This header is the single place those assumptions are satisfied, so the
// generated headers stay free of target-specific includes.
//
// One header serves both targets: a generated *_cpu.h is compiled by the host
// compiler, a generated *_gpu.h by nvcc.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef __CUDACC__

#include <cub/cub.cuh>
#include <cuda/std/tuple>
#include <cuda_runtime.h>

#include <initializer_list>
#include <stdexcept>
#include <string>

// Contracting a scatter reduction sorts the products and sums runs of equal keys.
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scatter.h>
#include <thrust/transform.h>

// min/max come from the CUDA headers as device builtins.

namespace nacho_std = cuda::std;

// Reductions accumulate concurrently into one location.
template <typename T>
__device__ inline void nacho_atomic_add(T *address, T value) {
    atomicAdd(address, value);
}

// Every generated device allocation goes through NACHO_CUDA_MALLOC. An unchecked failure
// leaves the pointer unset, and the kernel that writes through it then reports an illegal
// address, which also poisons the CUDA context; this throws first, naming the buffer.
inline void nacho_cuda_malloc(void **address, size_t bytes, cudaStream_t stream,
                              const char *buffer, const char *file, int line) {
    const cudaError_t error = cudaMallocAsync(address, bytes, stream);
    if (error != cudaSuccess) {
        (void)cudaGetLastError();  // an allocation failure is not sticky; clear it
        size_t free_bytes = 0, total_bytes = 0;
        cudaMemGetInfo(&free_bytes, &total_bytes);
        throw std::runtime_error(
            std::string("nacho: cudaMallocAsync of ") + std::to_string(bytes) + " bytes for " +
            buffer + " failed at " + file + ":" + std::to_string(line) + ": " +
            cudaGetErrorString(error) + " (" + std::to_string(free_bytes >> 20) + " of " +
            std::to_string(total_bytes >> 20) + " MiB free)");
    }
}

#define NACHO_CUDA_MALLOC(address, bytes, stream) \
    nacho_cuda_malloc((void **)(address), (bytes), (stream), #address, __FILE__, __LINE__)

// A grid and block size for an entry point's num_blocks / threads_per_block arguments.
struct NachoLaunchConfig {
    int32_t num_blocks;
    int32_t threads_per_block;
};

inline void nacho_check_cuda(cudaError_t error, const char *what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("nacho: ") + what + ": " + cudaGetErrorString(error));
    }
}

// A kernel an entry point launches with its threads_per_block (and, except for the
// contraction kernels, its num_blocks).
struct NachoKernel {
    const char *name;
    const void *function;
    bool compute;  // a compute_* kernel, as opposed to partition/precompute/contraction
};

// The occupancy-guided launch configuration for an entry point on the current device.
// cudaOccupancyMaxPotentialBlockSize is queried separately for every kernel in `kernels`:
// the block size that maximizes its theoretical occupancy, and the minimum grid that
// fills every SM at that block size. If all kernels agree, that is the configuration.
// If they do not, the compute kernels' recommendation is used, since they do the
// per-nonzero work; if the compute kernels themselves disagree, this throws, listing
// every kernel's recommendation.
//
// The chosen block size is then checked, not adjusted: it must be within every kernel's
// maxThreadsPerBlock and a whole number of warps (reduce_values_kernel is
// warp-synchronous). Theoretical occupancy only: not a workload-dependent or empirically
// tuned choice.
inline NachoLaunchConfig nacho_occupancy_launch(const char *entry,
                                                std::initializer_list<NachoKernel> kernels) {
    std::string recommendations;
    bool have_all = false, all_agree = true, have_compute = false, compute_agree = true;
    NachoLaunchConfig all = {0, 0}, compute = {0, 0};
    for (const NachoKernel &kernel : kernels) {
        int min_grid = 0, block = 0;
        nacho_check_cuda(cudaOccupancyMaxPotentialBlockSize(&min_grid, &block, kernel.function, 0, 0),
                         "cudaOccupancyMaxPotentialBlockSize");
        const NachoLaunchConfig recommended = {min_grid, block};
        recommendations += std::string("\n  ") + kernel.name + ": minGridSize=" +
                           std::to_string(min_grid) + " blockSize=" + std::to_string(block);
        auto same = [&](const NachoLaunchConfig &other) {
            return other.num_blocks == min_grid && other.threads_per_block == block;
        };
        all_agree = all_agree && (!have_all || same(all));
        if (!have_all) { all = recommended; have_all = true; }
        if (kernel.compute) {
            compute_agree = compute_agree && (!have_compute || same(compute));
            if (!have_compute) { compute = recommended; have_compute = true; }
        }
    }
    if (!have_all) {
        throw std::runtime_error(std::string("nacho: ") + entry + " launches no kernels");
    }
    if (!all_agree && !(have_compute && compute_agree)) {
        throw std::runtime_error(std::string("nacho: ") + entry +
                                 ": kernels' occupancy recommendations differ and there is no "
                                 "single compute-kernel recommendation to use:" + recommendations);
    }
    const NachoLaunchConfig chosen = all_agree ? all : compute;

    if (chosen.threads_per_block % 32 != 0) {
        throw std::runtime_error(std::string("nacho: ") + entry +
                                 ": recommended block size is not a multiple of 32:" + recommendations);
    }
    for (const NachoKernel &kernel : kernels) {
        cudaFuncAttributes attributes;
        nacho_check_cuda(cudaFuncGetAttributes(&attributes, kernel.function), "cudaFuncGetAttributes");
        if (chosen.threads_per_block > attributes.maxThreadsPerBlock) {
            throw std::runtime_error(std::string("nacho: ") + entry + ": block size " +
                                     std::to_string(chosen.threads_per_block) + " exceeds " +
                                     kernel.name + "'s maxThreadsPerBlock of " +
                                     std::to_string(attributes.maxThreadsPerBlock) + ":" +
                                     recommendations);
        }
    }
    return chosen;
}

// Computes the launch configuration once. Nacho runs on a single device, and each
// generated entry point passes its own lambda type, so each gets its own copy.
template <typename Compute>
inline NachoLaunchConfig nacho_cached_launch_config(Compute compute) {
    static const NachoLaunchConfig config = compute();
    return config;
}

#else

#include <algorithm>
#include <atomic>
#include <tuple>

// Generated kernels call min()/max() unqualified. nvcc supplies these; the host
// compiler does not, so pull the standard ones into scope.
using std::max;
using std::min;

namespace nacho_std = std;

// Host counterpart of the device atomicAdd. Floating point has no lock-free fetch-add, so
// this is the usual compare-exchange loop.
template <typename T>
inline void nacho_atomic_add(T *address, T value) {
    std::atomic_ref<T> target(*address);
    T expected = target.load(std::memory_order_relaxed);
    while (!target.compare_exchange_weak(expected, expected + value,
                                         std::memory_order_relaxed)) {
    }
}

#endif // __CUDACC__
