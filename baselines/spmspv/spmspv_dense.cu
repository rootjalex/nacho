// DENSE: CSC SpMSpV with a sparse result, y = A x.

#include "spmspv/spmspv_baselines.h"
#include "spmspv/spmspv_common.cuh"


using namespace spmspv;

// Perform SpMSpV operation with a sparse result, accumulating into a dense
// workspace of length m that is then converted to the sparse y.
void gpu_spmspv_sparse_y_dense_f32(int32_t m, int32_t n,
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

    // Allocate and zero out a dense workspace
    float* dense_workspace = nullptr;
    dense_workspace = gpu_alloc<float>(m);
    CHECK_CUDA(cudaMemsetAsync(dense_workspace, 0, sizeof(float) * m, DEFAULT_STREAM));

    // 2. Launch execute kernel (LBS stage 2)
    int num_blocks_execute = DirectTraversal::num_blocks(W);
    // Accumulate the intermediate result into the dense workspace
    execute<DirectTraversal><<<num_blocks_execute, BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        col_offsets, row_indices, values,
        x_indices, x_values, nnz_x, T, W,
        [=] __device__ (int item, int i, float v) { atomicAdd(&dense_workspace[i], v); } // pass in scatter function to accumulate into dense workspace as a lambda function
    );
    CHECK_CUDA(cudaGetLastError());

    // Convert the dense workspace to sparse y.
    SparseVector y = compress(dense_workspace, m);

    y_indices = y.crd;
    y_values = y.val;
    nnz_y = y.nnz;

    // Free intermediates.
    gpu_free(dense_workspace);
    gpu_free(T);
}
