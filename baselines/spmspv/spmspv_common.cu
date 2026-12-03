#include "spmspv/spmspv_common.cuh"

#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cuda/std/algorithm>
#include <cuda/std/bit>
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

// ============================================================
// Dense to Sparse Conversion
// ============================================================

// Count the number of non-zero entries in the dense vector w and store the
// results in masks and counts.
__global__ void count_kernel(const float* __restrict__ w, int32_t m, uint32_t* __restrict__ masks,
                             int32_t* __restrict__ counts) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t mask = __ballot_sync(0xffffffff, i < m && w[i] != 0);
    if (i < m && i % warpSize == 0) {
        masks[i / warpSize] = mask;
        counts[i / warpSize] = cuda::std::popcount(mask);
    }
}

// Emit the non-zero entries of the dense vector w into the sparse vector y.
__global__ void emit_kernel(const float* __restrict__ w, const uint32_t* __restrict__ masks,
                            const int32_t* __restrict__ offsets, int32_t n_warps,
                            int32_t nnz, int32_t* __restrict__ crd, float* __restrict__ val) {
    // Emit: thread o writes the o-th nonzero of w
    const int32_t o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= nnz) {
        return;
    }

    const int32_t warp =
        cuda::std::upper_bound(offsets, offsets + n_warps, o) - offsets - 1;
    // Lane of the (o - offsets[warp])-th nonzero in the warp
    const int32_t lane = __fns(masks[warp], 0, o - offsets[warp] + 1);
    const int32_t i = warp * warpSize + lane;
    crd[o] = i;
    val[o] = w[i];
}

// Compress a dense vector w into a sparse vector.
SparseVector compress(const float* w, int32_t m) {
    // Returns the nonzeros of the dense vector w (m entries, on the GPU)
    const int32_t n_warps = (m + WARP_SIZE - 1) / WARP_SIZE;
    uint32_t* masks = gpu_alloc<uint32_t>(n_warps);
    // offsets[warp] receives the warp's count; offsets[n_warps] = 0. The in-place
    // exclusive scan of offsets[0..n_warps] then makes offsets[warp] the number
    // of nonzeros before the warp, and offsets[n_warps] the total.
    int32_t* offsets = gpu_alloc<int32_t>(n_warps + 1);

    // Count
    const uint32_t count_blocks = (m + BLOCK_SIZE - 1) / BLOCK_SIZE;
    count_kernel<<<count_blocks, BLOCK_SIZE, 0, DEFAULT_STREAM>>>(w, m, masks,
                                                                  offsets);
    CHECK_CUDA(cudaGetLastError());
    // The last count is 0, so the last offset is the total
    CHECK_CUDA(cudaMemsetAsync(offsets + n_warps, 0, sizeof(int32_t), DEFAULT_STREAM));

    // In-place exclusive prefix scan of the counts into offsets.
    size_t temp_bytes = 0;
    CHECK_CUDA(cub::DeviceScan::ExclusiveSum(
        nullptr, temp_bytes, offsets, offsets, n_warps + 1, DEFAULT_STREAM));
    char* temp = gpu_alloc<char>(temp_bytes);
    CHECK_CUDA(cub::DeviceScan::ExclusiveSum(temp, temp_bytes, offsets, offsets,
                                             n_warps + 1, DEFAULT_STREAM));

    // Get allocation size.
    SparseVector z;
    CHECK_CUDA(cudaMemcpyAsync(&z.nnz, offsets + n_warps, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, DEFAULT_STREAM));
    CHECK_CUDA(cudaStreamSynchronize(DEFAULT_STREAM));

    // Emit
    if (z.nnz > 0) {
        z.crd = gpu_alloc<int32_t>(z.nnz);
        z.val = gpu_alloc<float>(z.nnz);
        const uint32_t emit_blocks = (z.nnz + BLOCK_SIZE - 1) / BLOCK_SIZE;
        emit_kernel<<<emit_blocks, BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
            w, masks, offsets, n_warps, z.nnz, z.crd, z.val);
        CHECK_CUDA(cudaGetLastError());
    }

    gpu_free(masks);
    gpu_free(offsets);
    gpu_free(temp);
    return z;
}

} // namespace spmspv
