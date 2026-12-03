#include "spmspv/spmspv_common.cuh"

#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cuda/std/functional>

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

// ============================================================
// Sort and Reduce (ESC)
// ============================================================

// Sort the count (key, val) pairs in keys and vals by key over the bits
// [0, end_bit), into sorted_keys and sorted_vals.
void sort_by_key(const int32_t* keys, const float* vals,
                 int32_t* sorted_keys, float* sorted_vals,
                 int32_t count, int end_bit) {
    // Radix sort (key, val) by key over the bits [0, end_bit)
    size_t sort_temp_bytes = 0;
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(nullptr, sort_temp_bytes, keys, sorted_keys, vals, sorted_vals, count, 0, end_bit, DEFAULT_STREAM));
    void* sort_temp_storage = gpu_alloc<char>(sort_temp_bytes);
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(sort_temp_storage, sort_temp_bytes, keys, sorted_keys, vals, sorted_vals, count, 0, end_bit, DEFAULT_STREAM));

    gpu_free(sort_temp_storage);
}

// Add the values of equal keys in the count (key, val) pairs sorted by key in
// sorted_keys and sorted_vals. The result, one entry per key in key order, is
// written to out_keys and out_vals; returns its length.
int32_t reduce_by_key(const int32_t* sorted_keys, const float* sorted_vals,
                      int32_t* out_keys, float* out_vals,
                      int32_t count) {
    // Reduce on equal keys
    size_t reduce_temp_bytes =  0;
    int32_t* d_nnz_y = gpu_alloc<int32_t>(1);
    CHECK_CUDA(cub::DeviceReduce::ReduceByKey(nullptr, reduce_temp_bytes, sorted_keys, out_keys, sorted_vals, out_vals, d_nnz_y, cuda::std::plus<>{}, count, DEFAULT_STREAM));
    void* reduce_temp_storage = gpu_alloc<char>(reduce_temp_bytes);
    CHECK_CUDA(cub::DeviceReduce::ReduceByKey(reduce_temp_storage, reduce_temp_bytes, sorted_keys, out_keys, sorted_vals, out_vals, d_nnz_y, cuda::std::plus<>{}, count, DEFAULT_STREAM));

    // Copy the number of non-zero entries in y from device to host
    int32_t h_nnz_y = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_nnz_y, d_nnz_y, sizeof(int32_t), cudaMemcpyDeviceToHost, DEFAULT_STREAM));
    CHECK_CUDA(cudaStreamSynchronize(DEFAULT_STREAM));

    // Free temporary storage
    gpu_free(reduce_temp_storage);
    gpu_free(d_nnz_y);

    return h_nnz_y;
}

// Sort the count (key, val) pairs in keys and vals by key over the bits
// [0, end_bit), and add the values of equal keys. The result, one entry per
// key in key order, is written back to keys and vals; returns its length.
int32_t sort_and_reduce(int32_t* keys, float* vals, int32_t count, int end_bit) {
    int32_t* sorted_keys = gpu_alloc<int32_t>(count);
    float* sorted_vals = gpu_alloc<float>(count);

    // 1. Radix sort (key, val) by key over the bits [0, end_bit)
    sort_by_key(keys, vals, sorted_keys, sorted_vals, count, end_bit);

    // 2. Reduce on equal keys, back into keys and vals
    int32_t h_nnz_y = reduce_by_key(sorted_keys, sorted_vals, keys, vals, count);

    // Free temporary storage
    gpu_free(sorted_keys);
    gpu_free(sorted_vals);

    return h_nnz_y;
}

} // namespace spmspv
