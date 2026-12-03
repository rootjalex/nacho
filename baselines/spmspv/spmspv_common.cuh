#pragma once

// Shared by the hand-written SpMSpV kernels (spmspv_esc.cu, spmspv_dense.cu,
// spmspv_hash_esc_one_pass.cu, spmspv_hash_esc_two_pass.cu, spmspv_hash_dense.cu); the host
// functions declared here are defined in spmspv_common.cu.

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <cuda_runtime.h>

namespace spmspv {

// ============================================================
// CUDA Stream and Kernel Launch Parameters
// ============================================================

constexpr cudaStream_t DEFAULT_STREAM = nullptr;
constexpr int32_t BLOCK_SIZE = 256;
constexpr int32_t WARP_SIZE = 32; // always 32 on NVIDIA GPUs.

} // namespace spmspv

// The LBS traversal uses BLOCK_SIZE, so it is included after the launch parameters.
#include "spmspv/spmspv_lbs.cuh"

namespace spmspv {

// ============================================================
// Shared Data Structures
// ============================================================

// Result of the partitioning stage (LBS stage 1)
struct Partition {
    int32_t* T;   // work offsets array of length nnz_x + 1
    int32_t W;    // total work to be done in stage 2, T[nnz_x]
};

// Sparse vector representation: crd and val are allocated with cudaMallocAsync, crd is sorted.
struct SparseVector {
    int32_t* crd = nullptr;
    float* val = nullptr;
    int32_t nnz = 0;
};

// ============================================================
// Host Functions (defined in spmspv_common.cu)
// ============================================================

Partition partition(const int32_t* __restrict__ col_offsets, const int32_t* __restrict__ x_indices, int64_t nnz_x);
void sort_by_key(const int32_t* keys, const float* vals,
                 int32_t* sorted_keys, float* sorted_vals,
                 int32_t count, int end_bit);
int32_t reduce_by_key(const int32_t* sorted_keys, const float* sorted_vals,
                      int32_t* out_keys, float* out_vals,
                      int32_t count);
int32_t sort_and_reduce(int32_t* keys, float* vals, int32_t count, int end_bit);
SparseVector compress(const float* w, int32_t m);

// ============================================================
// Execute (LBS Stage 2) - ESC / DENSE Implementations ONLY
// ============================================================

// Execute the SpMSpV operation (LBS stage 2). Each work item that Traversal assigns computes
// one entry (i, v) of the intermediate result and passes it to scatter(item, i, v), which
// writes it to the sparse workspace (ESC) or adds it to the dense one (DENSE).
template <typename Traversal, typename Scatter>
__global__ void execute(
    const int32_t* __restrict__ col_offsets, const int32_t* __restrict__ row_indices,
    const float* __restrict__ values,
    const int32_t* __restrict__ x_indices, const float* __restrict__ x_values,
    int64_t nnz_x,
    const int32_t* __restrict__ T,
    int32_t W,
    Scatter scatter
) {
    Traversal traversal;
    for (int round = 0; round < traversal.rounds(W); round++) {
        // This thread's work item in this round, and the column holding it
        Work work = traversal.work(round, W);
        int64_t q = traversal.locate_column(work, T, nnz_x);

        if (work.valid) {
            auto [i, v] = compute_contribution(col_offsets, row_indices, values,
                                               x_indices, x_values, T, q, work.item);
            scatter(work.item, i, v);
        }
    }
}

// ============================================================
// CUDA Utilities
// ============================================================

#define CHECK_CUDA(func)                                                      \
    do {                                                                      \
        const cudaError_t check_cuda_status_ = (func);                        \
        if (check_cuda_status_ != cudaSuccess) {                              \
            throw std::runtime_error(cudaGetErrorString(check_cuda_status_)); \
        }                                                                     \
    } while (false)

// Allocate GPU memory with error checking.
template <typename T>
T* gpu_alloc(size_t n) {
    void* ptr = nullptr;
    CHECK_CUDA(cudaMallocAsync(&ptr, n * sizeof(T), DEFAULT_STREAM));
    return static_cast<T*>(ptr);
}

// Free GPU memory with error checking.
inline void gpu_free(void* ptr) { CHECK_CUDA(cudaFreeAsync(ptr, DEFAULT_STREAM)); }


} // namespace spmspv
