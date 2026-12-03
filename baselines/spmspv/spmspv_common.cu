#include "spmspv/spmspv_common.cuh"

#include <cub/device/device_scan.cuh>

namespace spmspv {

// ============================================================
// Partition (LBS Stage 1)
// ============================================================

// Compute the lengths of the columns of A selected by the non-zero entries of x.
// Assignment (PartitionAssignment, spmspv_lbs.cuh) gives each thread the stored entries q of x
// whose column it measures.
template <typename Assignment>
__global__ void compute_column_lengths(
    const int32_t* __restrict__ col_offsets,
    const int32_t* __restrict__ x_indices,
    int64_t nnz_x,
    int32_t* __restrict__ column_lengths
) {
    Assignment assignment;
    for (int round = 0; round < assignment.rounds(nnz_x); round++) {
        Work work = assignment.work(round, nnz_x);
        if (work.valid) {
            int q = work.item;
            column_lengths[q+1] = col_offsets[x_indices[q] + 1] - col_offsets[x_indices[q]]; // we write to q+1 instead of q so we can do an in-place inclusive scan later
        }
    }
}

// Partition the columns of the sparse matrix A based on the non-zero elements
// of the sparse vector x. Returns the array of work offsets T, where T[q] is
// the starting index of the work for the q-th non-zero element of x, and the
// total work W to be done, its last entry T[nnz_x].
Partition partition(const int32_t* __restrict__ col_offsets,
    const int32_t* __restrict__ x_indices,
    int64_t nnz_x) {
    // Get the column lengths of the sparse vector x
    int32_t* T = nullptr;
    T = gpu_alloc<int32_t>(nnz_x + 1);
    CHECK_CUDA(cudaMemsetAsync(T, 0, sizeof(int32_t), DEFAULT_STREAM)); // zero the first entry for inclusive scan
    int num_blocks = PartitionAssignment::num_blocks(nnz_x);
    compute_column_lengths<PartitionAssignment><<<num_blocks, BLOCK_SIZE, 0, DEFAULT_STREAM>>>(col_offsets, x_indices, nnz_x, T);
    CHECK_CUDA(cudaGetLastError());

    // Get the work offsets for the sparse vector x
    // 1. Query CUB temporary storage requirements
    size_t scan_temp_bytes = 0;
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(nullptr, scan_temp_bytes, T + 1, T + 1, nnz_x, DEFAULT_STREAM));
    void* scan_temp_storage = nullptr;
    scan_temp_storage = gpu_alloc<char>(scan_temp_bytes);

    // 2. Inclusive scan
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(scan_temp_storage, scan_temp_bytes, T + 1, T + 1, nnz_x, DEFAULT_STREAM));

    // Free temporary storage
    gpu_free(scan_temp_storage);

    // Get the total work to be done in stage 2, the last entry T[nnz_x] of the
    // work offsets returned by partition.
    int32_t W = 0;
    CHECK_CUDA(cudaMemcpyAsync(&W, T + nnz_x, sizeof(W), cudaMemcpyDeviceToHost, DEFAULT_STREAM));
    CHECK_CUDA(cudaStreamSynchronize(DEFAULT_STREAM));

    return {T, W};
}

} // namespace spmspv
