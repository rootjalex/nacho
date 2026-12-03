// ESC: CSC SpMSpV with a sparse result, y = A x.

#include "spmspv/spmspv_baselines.h"
#include "spmspv/spmspv_common.cuh"

#include <algorithm>
#include <bit>
#include <cstdint>

#include <cuda_runtime.h>


using namespace spmspv;

namespace {

// The ESC implementation shared by both entry points below. The radix sort orders the keys over
// bits [0, end_bit); everything else is identical between the two.
void esc(int32_t m, int32_t n,
         const int32_t *col_offsets, const int32_t *row_indices, const float *values,
         int64_t nnz_a,
         const int32_t *x_indices, const float *x_values, int64_t nnz_x,
         int32_t *&y_indices, float *&y_values, int64_t &nnz_y,
         int end_bit) {
    // Initialize output pointers and nnz_y
    y_indices = nullptr;
    y_values = nullptr;
    nnz_y = 0;

    // Check for empty input vectors. If either A or x is empty, the result y is also empty.
    if (nnz_a == 0 || nnz_x == 0){
        return;
    }

    // 1. Launch partition kernel (LBS stage 1), and get the total work W to be done in stage 2
    auto [T, W] = partition(col_offsets, x_indices, nnz_x);

    // Check for empty result
    if (W == 0) {
        y_indices = nullptr;
        y_values = nullptr;
        nnz_y = 0;
        gpu_free(T);
        return;
    }

    // Allocate two arrays of length W for the keys and values of the intermediate result.
    int32_t* keys = gpu_alloc<int32_t>(W);
    float* vals = gpu_alloc<float>(W);

    // 2. Launch execute kernel (LBS stage 2) - EXPAND the intermediate result into the sparse workspace
    int num_blocks_execute = DirectTraversal::num_blocks(W);
    // Write the intermediate result to the sparse workspace
    execute<DirectTraversal><<<num_blocks_execute, BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        col_offsets, row_indices, values,
        x_indices, x_values, nnz_x, T, W,
        [=] __device__ (int item, int i, float v) { keys[item] = i; vals[item] = v; } // pass in scatter function to write to sparse workspace as a lambda function
    );
    CHECK_CUDA(cudaGetLastError());

    // 3. (Radix) SORT and REDUCE the intermediate result to get the final sparse result y.
    int32_t h_nnz_y = sort_and_reduce(keys, vals, W, end_bit);

    // Set the output pointers and nnz_y
    y_indices = keys;
    y_values = vals;
    nnz_y = h_nnz_y;

    // Free temporary storage
    gpu_free(T);
}

} // namespace

// Radix-sort bit range for row coordinates in [0, m), from the output dimension:
// the smallest b >= 1 with ((m - 1) >> b) == 0, i.e. max(1, bit_width(m - 1))
int spmspv_sparse_y_esc_end_bit(int32_t m) {
    const uint32_t max_key = m > 0 ? static_cast<uint32_t>(m - 1) : 0;
    return std::max(1, static_cast<int>(std::bit_width(max_key)));
}

// The non-specialized range: all 32 bits of the int32 key.
int spmspv_sparse_y_esc_full_bits_end_bit(int32_t) { return 32; }

// Specialized: sorts over the bits [0, m - 1] needs.
void gpu_spmspv_sparse_y_esc_f32(int32_t m, int32_t n,
                                 const int32_t *col_offsets, const int32_t *row_indices, const float *values,
                                 int64_t nnz_a,
                                 const int32_t *x_indices, const float *x_values, int64_t nnz_x,
                                 int32_t *&y_indices, float *&y_values, int64_t &nnz_y) {
    esc(m, n, col_offsets, row_indices, values, nnz_a, x_indices, x_values, nnz_x,
        y_indices, y_values, nnz_y, spmspv_sparse_y_esc_end_bit(m));
}

// Non-specialized: sorts over all 32 bits (the bitwidth ablation's control).
void gpu_spmspv_sparse_y_esc_full_bits_f32(int32_t m, int32_t n,
                                           const int32_t *col_offsets, const int32_t *row_indices, const float *values,
                                           int64_t nnz_a,
                                           const int32_t *x_indices, const float *x_values, int64_t nnz_x,
                                           int32_t *&y_indices, float *&y_values, int64_t &nnz_y) {
    esc(m, n, col_offsets, row_indices, values, nnz_a, x_indices, x_values, nnz_x,
        y_indices, y_values, nnz_y, spmspv_sparse_y_esc_full_bits_end_bit(m));
}
