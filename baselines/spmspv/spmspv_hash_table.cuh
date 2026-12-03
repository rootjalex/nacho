#pragma once

// The block-local shared-memory hash table used by the HASH implementations (HASH-ESC one-pass,
// HASH-ESC two-pass and HASH-DENSE): the table configuration, the hash function, insertion with
// linear probing, and clearing, and the execute kernel. The launch and rounds come from the
// traversal (spmspv_lbs.cuh). Each implementation has its own hash_flush, which differs only in
// where the flushed entries go.

#include "spmspv/spmspv_common.cuh"

#include <cstdint>

#include <cuda/functional>

namespace spmspv_hash {

// ============================================================
// Hash Table Configuration
// ============================================================

// The block size is spmspv::BLOCK_SIZE (spmspv_common.cuh).
constexpr int32_t HASH_CAPACITY = 1024;
constexpr int32_t HASH_LIMIT = 768;
constexpr int32_t EMPTY_KEY = -1;

// ============================================================
// Hash Function
// ============================================================

// Takes a key and returns the hash slot for that key in the hash table.
__device__ __forceinline__ uint32_t hash_slot(int32_t key) {
    uint32_t hash = cuda::hash<int32_t, cuda::hash_algorithm::xxhash_32>{}(key);
    return hash % HASH_CAPACITY;
}

// ============================================================
// Hash Table Operations
// ============================================================

// Inserts a key-value pair into the hash table. Returns true if the key is new to the table, false if it was already there.
// NUMERIC = false: insert keys only (HASH-ESC two-pass's symbolic phase).
// NUMERIC = true: insert keys and aggregate values.
template <bool NUMERIC = true>
__device__ __forceinline__ bool hash_insert(int32_t* __restrict__ hash_keys, float* __restrict__ hash_values, int32_t key, float value) {
    uint32_t slot = hash_slot(key);

    for (int32_t probe = 0; probe < HASH_CAPACITY; ++probe) {
        int32_t old_key = atomicCAS(&hash_keys[slot], EMPTY_KEY, key);

        if (old_key == EMPTY_KEY || old_key == key) {
            // We successfully inserted the key into the hash table. Only the numeric phase aggregates values.
            if constexpr (NUMERIC) {
                atomicAdd(&hash_values[slot], value);
            }
            return old_key == EMPTY_KEY; // Return true if we inserted a new key, false if we updated an existing key.
        }

        // We have a collision, so we try the next slot in the hash table.
        slot = (slot + 1) % HASH_CAPACITY;
    }
    // Insertion should never fail if the capacity check is correct.
    __trap();
    return false; // We failed to insert the key-value pair after HASH_CAPACITY probes.
}

// Clears the hash table by setting all keys to EMPTY_KEY and all values to 0.0f.
// Threads clear the hash table in a block-strided manner.
// Synchronization is used to ensure that all threads have completed clearing the hash table before proceeding.
// NUMERIC = false: clear keys only.
template <bool NUMERIC = true>
__device__ __forceinline__ void clear_hash_table(int32_t* __restrict__ hash_keys, float* __restrict__ hash_values) {
    for (int s = threadIdx.x; s < HASH_CAPACITY; s += blockDim.x) {
        hash_keys[s] = EMPTY_KEY;
        if constexpr (NUMERIC) {
            hash_values[s] = 0.0f;
        }
    }
    __syncthreads();
}

// ============================================================
// Execute (LBS Stage 2) - HASH Implementations
// ============================================================

// Execute the SpMSpV operation with a block-local hash table (LBS stage 2): each round of
// Traversal, every thread inserts the entry (i, v) of the intermediate result that its work
// item computes into its block's table, and flush(hash_keys, hash_vals, occupied) empties the
// table when the next round might not fit and once at the end.
template <typename Traversal, typename Flush>
__global__ void execute_hash(
    const int32_t* __restrict__ col_offsets, const int32_t* __restrict__ row_indices,
    const float* __restrict__ values,
    const int32_t* __restrict__ x_indices, const float* __restrict__ x_values,
    int64_t nnz_x,
    const int32_t* __restrict__ T,
    int32_t W,
    Flush flush
) {
    // Initialize the hash table in shared memory.
    __shared__ int32_t hash_keys[HASH_CAPACITY];
    __shared__ float hash_vals[HASH_CAPACITY];

    clear_hash_table(hash_keys, hash_vals); // Clear the hash table before starting the computation

    Traversal traversal;
    int occupied = 0;

    // Each round: flush first if this round's contributions might not fit, then insert them.
    for (int round = 0; round < traversal.rounds(W); round++){
        // This thread's work item in this round, and whether it is within bounds
        spmspv::Work work = traversal.work(round, W);

        int active_threads = __syncthreads_count(work.valid);
        if (active_threads == 0) {
            break;
        }

        // Check if the next round fits in the hash table.
        if (occupied + active_threads > HASH_LIMIT) {
            // Flush the hash table
            flush(hash_keys, hash_vals, occupied);

            clear_hash_table(hash_keys, hash_vals); // Clear the hash table after flushing
            occupied = 0;
        }

        // The column holding this thread's item: every thread of the block looks it up.
        int64_t q = traversal.locate_column(work, T, nnz_x);

        // track whether we inserted a new key into the hash table in this round
        bool new_key = false;

        if (work.valid) {
            auto [i, v] = spmspv::compute_contribution(col_offsets, row_indices, values,
                                                       x_indices, x_values, T, q, work.item);
            new_key = hash_insert(hash_keys, hash_vals, i, v);
        }
        occupied += __syncthreads_count(new_key);
    }

    // Final flush of the hash table after all rounds are completed
    flush(hash_keys, hash_vals, occupied);
}

} // namespace spmspv_hash
