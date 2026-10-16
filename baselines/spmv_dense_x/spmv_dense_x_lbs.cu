// Load-balanced search (LBS) SpMV on CSC(A). SpMV is not coiterative, so each
// nonzero's contribution is independent and the whole product is a single
// kernel. It runs on the caller's grid (the benchmark passes nacho's), and the
// threads stride over the nonzeros: thread t handles nonzeros t, t + T,
// t + 2T, ..., for T threads in all. For each, it recovers the owning column by
// binary searching the column offsets, then scatters into y with an atomic add.
// Every thread gets the same number of nonzeros, within one, regardless of
// column length skew.

#include "cuda_utils/cuda_utils.h"
#include "spmv_dense_x/spmv_dense_x_baselines.h"

#include <cuda_runtime.h>

#include <utility>

namespace {

// Largest j in [0, k) with colOffs[j] <= p. Empty columns share an offset with
// the next column, so taking the largest such j lands on the column whose range
// [colOffs[j], colOffs[j + 1]) actually contains p.
__device__ __forceinline__ int owning_column(const int *__restrict__ colOffs,
                                             int k, int64_t p) {
    int lo = 0, hi = k - 1;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (colOffs[mid] <= p) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

__global__ void spmv_lbs_kernel(int k, const int *__restrict__ colOffs,
                                const int *__restrict__ rowInds,
                                const float *__restrict__ vals, int64_t nnz,
                                const float *__restrict__ x,
                                float *__restrict__ y) {
    // Grid-stride loop: with more nonzeros than threads, each thread takes several.
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t p = tid; p < nnz; p += stride) {
        const int j = owning_column(colOffs, k, p);
        const int i = rowInds[p];
        atomicAdd(&y[i], vals[p] * x[j]);
    }
}

} // namespace

void gpu_spmv_dense_x_lbs_f32(int m, int k, int *colOffsA, int *rowIndsA,
                              float *ValsA, int64_t nnzA, float *x, float *&y,
                              int num_blocks, int threads_per_block) {

    const cudaStream_t stream = 0;

    // y is accumulated into with atomics, so it must start at zero.
    CHECK_CUDA(cudaMallocAsync(&y, sizeof(float) * m, stream));
    CHECK_CUDA(cudaMemsetAsync(y, 0, sizeof(float) * m, stream));

    if (nnzA == 0)
        return;

    spmv_lbs_kernel<<<num_blocks, threads_per_block, 0, stream>>>(
        k, colOffsA, rowIndsA, ValsA, nnzA, x, y);
    CHECK_CUDA(cudaGetLastError());
}

void gpu_spmv_dense_x_lbs_launch_config(int &num_blocks, int &threads_per_block) {
    // The block size cudaOccupancyMaxPotentialBlockSize recommends for the kernel, and the
    // minimum grid it reports for that block size (enough blocks to fill every SM). Computed
    // once: nacho runs on a single device.
    static const std::pair<int, int> config = [] {
        int min_grid = 0, block = 0;
        CHECK_CUDA(cudaOccupancyMaxPotentialBlockSize(&min_grid, &block, spmv_lbs_kernel, 0, 0));
        return std::make_pair(min_grid, block);
    }();
    num_blocks = config.first;
    threads_per_block = config.second;
}
