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
