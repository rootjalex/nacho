// HASH-ESC (one-pass): CSC SpMSpV with a sparse result, y = A x.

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

// Flushes the hash table to the output arrays, at a region of them the block reserves.
__device__ __forceinline__ void hash_flush(
    const int32_t* __restrict__ hash_keys,
    const float* __restrict__ hash_values,
    int32_t* __restrict__ output_keys,
    float* __restrict__ output_values,
    int32_t* __restrict__ d_partial_count,
    int32_t occupied
) {
    if (occupied == 0) {
        return;
    }

    // The block's reserved region in the output arrays, and the next position in it.
    __shared__ int32_t flush_offset;
    __shared__ int32_t flush_counter;

    // only one thread reserves a contiguous region in global memory
    if (threadIdx.x == 0) {
        flush_offset = atomicAdd(d_partial_count, occupied);
        flush_counter = 0;
    }

    __syncthreads();

    // cooperatively flush all occupied hash slots
    for (int s = threadIdx.x; s < HASH_CAPACITY; s += blockDim.x) {
       if (hash_keys[s] != EMPTY_KEY) {
            int32_t local_pos = atomicAdd(&flush_counter, 1);
            int32_t pos = flush_offset + local_pos;
            output_keys[pos] = hash_keys[s];
            output_values[pos] = hash_values[s];
        }
    }
    __syncthreads();
}


} // namespace


void gpu_spmspv_sparse_y_hash_esc_one_pass_f32(int32_t m, int32_t n,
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

    // Allocate a device variable to hold the total number of partial contributions emitted by all blocks
    int32_t* d_partial_count = gpu_alloc<int32_t>(1);
    CHECK_CUDA(cudaMemsetAsync(d_partial_count, 0, sizeof(int32_t), DEFAULT_STREAM));

    // 2. Launch execute kernel (LBS stage 2) - EXPAND the intermediate result into the sparse workspace
    int num_blocks_execute = HashTraversal::num_blocks(W);
    execute_hash<HashTraversal><<<num_blocks_execute, BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        col_offsets, row_indices, values,
        x_indices, x_values, nnz_x, T, W,
        [=] __device__ (const int32_t* hash_keys, const float* hash_vals, int32_t occupied) {
            hash_flush(hash_keys, hash_vals, keys, vals, d_partial_count, occupied);
        }
    );
    CHECK_CUDA(cudaGetLastError());

    // 3. Retrieve the total number of partial contributions emitted by all blocks
    int32_t P = 0;
    CHECK_CUDA(cudaMemcpyAsync(&P, d_partial_count, sizeof(int32_t), cudaMemcpyDeviceToHost, DEFAULT_STREAM));
    CHECK_CUDA(cudaStreamSynchronize(DEFAULT_STREAM));

    gpu_free(d_partial_count);

    // 4. (Radix) SORT and REDUCE the intermediate result to get the final sparse result y
    int end_bit = spmspv_sparse_y_esc_end_bit(m);
    int32_t h_nnz_y = sort_and_reduce(keys, vals, P, end_bit);

    // Set the output pointers and nnz_y
    y_indices = keys;
    y_values = vals;
    nnz_y = h_nnz_y;

    // Free temporary storage
    gpu_free(T);
}
