// HASH-DENSE: CSC SpMSpV with a sparse result, y = A x.
//
// HASH-ESC one-pass (spmspv_hash_esc_one_pass.cu) with DENSE's output stage (spmspv_dense.cu):
// the same block-local hash aggregation, but each flush adds the table's entries to a dense
// workspace of length m, which is then compressed into y as in DENSE.

#include "spmspv/spmspv_baselines.h"
#include "spmspv/spmspv_common.cuh"
#include "spmspv/spmspv_hash_table.cuh"

#include <cstdint>

#include <cuda_runtime.h>


using namespace spmspv;

namespace {
// The hash table implementation in spmspv_hash_table.cuh is shared with
// the other hash-based SpMSpV implementations.
// The flush function differs between implementations (anonymous namespace),
// but everything else is identical.
using namespace spmspv_hash;

// Flushes the hash table into the dense workspace: each occupied slot is added to its row.
__device__ __forceinline__ void hash_flush(
    const int32_t* __restrict__ hash_keys,
    const float* __restrict__ hash_values,
    float* __restrict__ dense_workspace,
    int32_t occupied
) {
    if (occupied == 0) {
        return;
    }

    // cooperatively flush all occupied hash slots
    for (int s = threadIdx.x; s < HASH_CAPACITY; s += blockDim.x) {
       if (hash_keys[s] != EMPTY_KEY) {
            atomicAdd(&dense_workspace[hash_keys[s]], hash_values[s]);
        }
    }
    __syncthreads();
}

} // namespace


void gpu_spmspv_sparse_y_hash_dense_f32(int32_t m, int32_t n,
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
    int num_blocks_execute = HashTraversal::num_blocks(W);
    execute_hash<HashTraversal><<<num_blocks_execute, BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        col_offsets, row_indices, values,
        x_indices, x_values, nnz_x, T, W,
        [=] __device__ (const int32_t* hash_keys, const float* hash_vals, int32_t occupied) {
            hash_flush(hash_keys, hash_vals, dense_workspace, occupied);
        }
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
