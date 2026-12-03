// HASH-ESC (two-pass): CSC SpMSpV with a sparse result, y = A x.
//
// Symbolic phase: determine the number of entries emitted by each block.
// Numeric phase: compute and emit the actual partially aggregated entries.

#include "spmspv/spmspv_baselines.h"
#include "spmspv/spmspv_common.cuh"
#include "spmspv/spmspv_hash_table.cuh"

#include <cstdint>

#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>


using namespace spmspv;

namespace {
// The hash table implementation in spmspv_hash_table.cuh is shared with
// the other hash-based SpMSpV implementations.
// The flush function differs between implementations (anonymous namespace),
// but everything else is identical.
using namespace spmspv_hash;

// Flushes the hash table to the output arrays, at the next position of the block's region,
// which the symbolic phase sized. Unlike one-pass HASH-ESC, no global reservation counter is
// shared between blocks: block_offsets[blockIdx.x] is the block's own position.
__device__ __forceinline__ void hash_flush(
    const int32_t* __restrict__ hash_keys,
    const float* __restrict__ hash_values,
    int32_t* __restrict__ output_keys,
    float* __restrict__ output_values,
    int32_t* __restrict__ block_offsets,
    int32_t occupied
) {
    if (occupied == 0) {
        return;
    }

    // The block's reserved region in the output arrays, and the next position in it.
    __shared__ int32_t flush_offset;
    __shared__ int32_t flush_counter;

    // only one thread advances the block's position in its region
    if (threadIdx.x == 0) {
        flush_offset = block_offsets[blockIdx.x];
        block_offsets[blockIdx.x] += occupied;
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

// Execute the symbolic phase with a block-local hash table of keys only (LBS stage 2): each
// round of Traversal, every thread inserts the row i of the entry of the intermediate result
// that its work item computes into its block's table, and the table's occupied entries are
// counted and the table cleared when the next round might not fit and once at the end. Each
// block writes its count to block_counts[blockIdx.x + 1]. No numerical values are loaded or
// accumulated, and no intermediate key-value pairs are written to global memory.
template <typename Traversal>
__global__ void execute_hash_symbolic(
    const int32_t* __restrict__ col_offsets, const int32_t* __restrict__ row_indices,
    const float* __restrict__ values,
    const int32_t* __restrict__ x_indices, const float* __restrict__ x_values,
    int64_t nnz_x,
    const int32_t* __restrict__ T,
    int32_t W,
    int32_t* __restrict__ block_counts
) {
    // Initialize the hash table (keys only) in shared memory.
    __shared__ int32_t hash_keys[HASH_CAPACITY];

    clear_hash_table<false>(hash_keys, nullptr); // Clear the hash table before starting the computation

    Traversal traversal;
    int occupied = 0;
    int emitted = 0;

    for (int round = 0; round < traversal.rounds(W); round++){
        // This thread's work item in this round, and whether it is within bounds
        spmspv::Work work = traversal.work(round, W);

        int active_threads = __syncthreads_count(work.valid);
        if (active_threads == 0) {
            break;
        }

        // Check if the next round fits in the hash table.
        if (occupied + active_threads > HASH_LIMIT) {
            // Count the entries the flush would emit
            emitted += occupied;

            clear_hash_table<false>(hash_keys, nullptr); // Clear the hash table after flushing
            occupied = 0;
        }

        // The column holding this thread's item: every thread of the block looks it up.
        int64_t q = traversal.locate_column(work, T, nnz_x);

        // track whether we inserted a new key into the hash table in this round
        bool new_key = false;

        if (work.valid) {
            // Symbolic insertion: keys only. The value is unused, so its loads are not emitted.
            int i = spmspv::compute_contribution(col_offsets, row_indices, values,
                                                 x_indices, x_values, T, q, work.item).i;
            new_key = hash_insert<false>(hash_keys, nullptr, i, 0.0f);
        }
        occupied += __syncthreads_count(new_key);
    }

    // Count the final flush of the hash table after all rounds are completed
    emitted += occupied;

    // we write to blockIdx.x+1 instead of blockIdx.x so we can do an in-place inclusive scan later
    if (threadIdx.x == 0) {
        block_counts[blockIdx.x + 1] = emitted;
    }
}

} // namespace


void gpu_spmspv_sparse_y_hash_esc_two_pass_f32(int32_t m, int32_t n,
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

    // Allocate the per-block output offsets, one more than the number of blocks.
    int num_blocks_execute = HashTraversal::num_blocks(W);
    int32_t* block_offsets = gpu_alloc<int32_t>(num_blocks_execute + 1);
    CHECK_CUDA(cudaMemsetAsync(block_offsets, 0, sizeof(int32_t), DEFAULT_STREAM)); // zero the first entry for inclusive scan

    // 2. Launch symbolic execute kernel (LBS stage 2) - COUNT the entries each block's hash table emits
    execute_hash_symbolic<HashTraversal><<<num_blocks_execute, BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        col_offsets, row_indices, values,
        x_indices, x_values, nnz_x, T, W,
        block_offsets
    );
    CHECK_CUDA(cudaGetLastError());

    // 3. Scan the per-block counts to get each block's output offset
    // Query CUB temporary storage requirements
    size_t scan_temp_bytes = 0;
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(nullptr, scan_temp_bytes, block_offsets + 1, block_offsets + 1, num_blocks_execute, DEFAULT_STREAM));
    void* scan_temp_storage = nullptr;
    scan_temp_storage = gpu_alloc<char>(scan_temp_bytes);

    // Inclusive scan
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(scan_temp_storage, scan_temp_bytes, block_offsets + 1, block_offsets + 1, num_blocks_execute, DEFAULT_STREAM));

    // Free temporary storage
    gpu_free(scan_temp_storage);

    // Retrieve the total number of partial contributions emitted by all blocks, the last offset
    int32_t P = 0;
    CHECK_CUDA(cudaMemcpyAsync(&P, block_offsets + num_blocks_execute, sizeof(int32_t), cudaMemcpyDeviceToHost, DEFAULT_STREAM));
    CHECK_CUDA(cudaStreamSynchronize(DEFAULT_STREAM));

    // Allocate two arrays of length P for the keys and values of the intermediate result.
    int32_t* keys = gpu_alloc<int32_t>(P);
    float* vals = gpu_alloc<float>(P);

    // 4. Launch numeric execute kernel (LBS stage 2) - EXPAND the intermediate result into each block's region of the sparse workspace
    execute_hash<HashTraversal><<<num_blocks_execute, BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        col_offsets, row_indices, values,
        x_indices, x_values, nnz_x, T, W,
        [=] __device__ (const int32_t* hash_keys, const float* hash_vals, int32_t occupied) {
            hash_flush(hash_keys, hash_vals, keys, vals, block_offsets, occupied);
        }
    );
    CHECK_CUDA(cudaGetLastError());

    gpu_free(block_offsets);

    // 5. (Radix) SORT and REDUCE the intermediate result to get the final sparse result y
    int end_bit = spmspv_sparse_y_esc_end_bit(m);
    int32_t h_nnz_y = sort_and_reduce(keys, vals, P, end_bit);

    // Set the output pointers and nnz_y
    y_indices = keys;
    y_values = vals;
    nnz_y = h_nnz_y;

    // Free temporary storage
    gpu_free(T);
}
