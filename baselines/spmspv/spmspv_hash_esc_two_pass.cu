#include "spmspv/spmspv_baselines.h"

void gpu_spmspv_sparse_y_hash_esc_two_pass_f32(int32_t m, int32_t n,
                                               const int32_t *col_offsets, const int32_t *row_indices, const float *values,
                                               int64_t nnz_a,
                                               const int32_t *x_indices, const float *x_values, int64_t nnz_x,
                                               int32_t *&y_indices, float *&y_values, int64_t &nnz_y) {
    throw KernelNotImplemented("HASH-ESC two-pass (spmspv_hash_esc_two_pass.cu): not implemented");
}
