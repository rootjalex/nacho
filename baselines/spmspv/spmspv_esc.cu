// ESC: CSC SpMSpV with a sparse result, y = A x.

#include "spmspv/spmspv_baselines.h"
#include "spmspv/spmspv_common.cuh"

#include <cstdint>

#include <cuda_runtime.h>


using namespace spmspv;

void gpu_spmspv_sparse_y_esc_f32(int32_t m, int32_t n,
                                 const int32_t *col_offsets, const int32_t *row_indices, const float *values,
                                 int64_t nnz_a,
                                 const int32_t *x_indices, const float *x_values, int64_t nnz_x,
                                 int32_t *&y_indices, float *&y_values, int64_t &nnz_y) {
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

    // 3. (Radix) SORT, over all 32 key bits, and REDUCE the intermediate result to get the final sparse result y.
    int32_t h_nnz_y = sort_and_reduce(keys, vals, W, 32);

    // Set the output pointers and nnz_y
    y_indices = keys;
    y_values = vals;
    nnz_y = h_nnz_y;

    // Free temporary storage
    gpu_free(T);
}
