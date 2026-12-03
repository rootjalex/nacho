#pragma once

// Shared traversal logic for both LBS stages:
//   Stage 1 (partition): traverse selected columns of A. - defined in spmspv_common.cu
//   Stage 2 (execute):   traverse intermediate contributions. - defined in spmspv_common.cuh and spmspv_hash_table.cuh
//
// Work assignment, coordinate lookup and contribution computation
// are independent of the accumulation strategy.

#include <cstdint>
#include <cuda/std/algorithm>

namespace spmspv {

// ============================================================
// 1. Work Assignment (LBS Stages 1 & 2)
// ============================================================

// The work item a thread takes in a given round.
struct Work {
    int32_t item;
    bool valid;
};

// Work assignment contract:
// - Every item in [0, n) is visited exactly once.
// - Round count is uniform across the block.
// - At most one item per thread per round.
// - Each block contains BLOCK_SIZE threads.

// ------------------------------------------------------------
// Block-tiled assignment
// ------------------------------------------------------------

// Each block b owns BLOCK_SIZE * ROUNDS consecutive items.
// In round r, each thread t processes one item (item r * BLOCK_SIZE + t).
template <int ROUNDS>
struct BlockTiled {
    // Compute the number of blocks needed to cover n items, given BLOCK_SIZE
    // threads per block and ROUNDS rounds per block.
    template <typename Count>
    static int num_blocks(Count n) {
        int items_per_block = BLOCK_SIZE * ROUNDS;
        return (n + items_per_block - 1) / items_per_block;
    }

    // Compute the number of rounds needed to cover n items, given BLOCK_SIZE
    // threads per block and ROUNDS rounds per block.
    template <typename Count>
    __device__ static constexpr int rounds(Count n) {
        return ROUNDS;
    }

    // Compute the work item for this thread in this round, and whether it is valid.
    template <typename Count>
    __device__ Work work(int round, Count n) const {
        int item = blockIdx.x * BLOCK_SIZE * ROUNDS + round * BLOCK_SIZE + threadIdx.x;
        bool valid = item < n;
        return {item, valid};
    }
};

// ------------------------------------------------------------
// Regular assignment
// ------------------------------------------------------------

// Launch enough threads to cover the iteration space, with at most one item per thread.
using RegularAssignment = BlockTiled<1>;

// ------------------------------------------------------------
// TODO: Future: Warp Tiled Assignment
// ------------------------------------------------------------
struct WarpTiled {
    // TODO: Implement WarpTiled assignment strategy.
};

// ============================================================
// 2. LBS Lookup (LBS Stage 2)
// ============================================================

// Lookup contract:
// - Called collectively by all threads in each round.
// - Results are consumed only for valid work items.
// - A lookup may retain per-thread state between rounds, e.g., the previous
// column index or binary search bounds.

// ------------------------------------------------------------
// Binary search lookup
// ------------------------------------------------------------

// A binary search of T for each item.
struct BinarySearch {
    __device__ int64_t locate_column(Work work, const int32_t* __restrict__ T, int64_t nnz_x) {
        if (!work.valid) {
            return -1;
        }
        // The selected column q whose range [T[q], T[q + 1]) holds the item.
        return cuda::std::upper_bound(T, T + nnz_x + 1, work.item) - T - 1;
    }
};

// ------------------------------------------------------------
// TODO FUTURE: Warp Bounded binary search lookup
// ------------------------------------------------------------

struct WarpBoundedBinarySearch {
    __device__ int64_t locate_column(Work work, const int32_t* __restrict__ T, int64_t nnz_x) {
        if (!work.valid) {
            return -1;
        }
        // TODO: Implement warp-bounded binary search
        return -1;
    }
};

// ============================================================
// 3. Contribution Computation (LBS Stage 2)
// ============================================================

// An intermediate contribution to output coordinate i.
struct Contribution {
    int32_t i;
    float v;
};

// Compute (i, A(i,j) * x(j)) given a work item and its selected column q.
__device__ __forceinline__ Contribution compute_contribution(
    const int32_t* __restrict__ col_offsets, const int32_t* __restrict__ row_indices,
    const float* __restrict__ values,
    const int32_t* __restrict__ x_indices, const float* __restrict__ x_values,
    const int32_t* __restrict__ T, int64_t q, int32_t item
) {
    int j = x_indices[q];
    int p = col_offsets[j] + (item - T[q]);
    int i = row_indices[p];
    float v = values[p] * x_values[q];

    return {i, v};
}


// ============================================================
// 4. Traversal Composition
// ============================================================

// A work assignment and an LBS lookup: the accumulation kernels call only these members.
template <typename Assignment, typename Lookup>
struct Traversal {
    Assignment assignment;
    Lookup lookup;

    static int num_blocks(int32_t W) {
        return Assignment::num_blocks(W);
    }

    __device__ int rounds(int32_t W) const {
        return assignment.rounds(W);
    }

    __device__ Work work(int round, int32_t W) const {
        return assignment.work(round, W);
    }

    __device__ int64_t locate_column(Work work, const int32_t* __restrict__ T, int64_t nnz_x) {
        return lookup.locate_column(work, T, nnz_x);
    }
};

// ============================================================
// Traversal Configuration
// ============================================================
// Three independently configurable traversal decisions:
//   1. Partition work assignment (LBS stage 1):  How selected columns are distributed across threads.
//   2. Execute work assignment (LBS stage 2): How intermediate contributions are distributed across threads.
//   3. Execute lookup strategy (LBS stage 2): How each thread locates the column containing its assigned contribution.
//
// Both stages share the same work-assignment policies (regular, block-tiled,
// warp-tiled, grid-strided, etc.), but can be configured independently.
// The lookup strategy is specific to stage 2 (e.g., binary search, warp bounded binary search, etc.).

// Partition: one selected column per thread.
using PartitionAssignment = RegularAssignment;

// ESC / DENSE: one contribution per thread, independent binary search.
using DirectTraversal = Traversal<RegularAssignment, BinarySearch>;

// HASH-ESC (one-pass and two-pass) / HASH-DENSE: four block-wide rounds, independent binary search.
using HashTraversal = Traversal<BlockTiled<4>, BinarySearch>;

} // namespace spmspv
