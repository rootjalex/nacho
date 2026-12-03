#pragma once

#include <cstdint>
#include <stdexcept>

// GPU SpMSpV baselines for comparison with Nacho's generated kernel:
// cuSPARSE, ESC, HASH-ESC (one-pass and two-pass), HASH-DENSE and DENSE.
//
// y = A * x, where A is m x n in CSC format and x and y are sparse.
//
// Inputs (caller-owned device pointers):
//   A: col_offsets[n + 1], row_indices[nnz_a], values[nnz_a].
//   x: x_indices[nnz_x], x_values[nnz_x].
//
// Outputs:
//   y_indices[nnz_y], y_values[nnz_y].
//   Sparse vector indices are sorted, unique and within bounds.
//   Explicit zeros are permitted; empty outputs may use nullptr.
//
// All operations use stream 0. Output memory is allocated with
// cudaMallocAsync and ownership is transferred to the caller.
// Execution may be asynchronous.


// cuSPARSE: SpGEMM using y^T = x^T * A^T.
void gpu_spmspv_sparse_y_cusparse_f32(int m, int k, int *colOffsA,
                                    int *rowIndsA, float *ValsA,
                                    int64_t nnzA, int *IndsX,
                                    float *ValsX, int64_t nnzX,
                                    int *&IndsY, float *&ValsY,
                                    int64_t *nnzY);


// Thrown by a hand-written entry point that is not implemented yet. spmspv_baselines_nb.cpp turns
// it into Python's NotImplementedError, so a missing kernel fails loudly instead of returning a
// wrong y.
struct KernelNotImplemented : std::logic_error {
    using std::logic_error::logic_error;
};


void gpu_spmspv_sparse_y_esc_f32(int32_t m, int32_t n,
                                const int32_t *col_offsets, const int32_t *row_indices,
                                const float *values, int64_t nnz_a,
                                const int32_t *x_indices, const float *x_values, int64_t nnz_x,
                                int32_t *&y_indices, float *&y_values, int64_t &nnz_y);


void gpu_spmspv_sparse_y_esc_full_bits_f32(int32_t m, int32_t n,
                                          const int32_t *col_offsets, const int32_t *row_indices,
                                          const float *values, int64_t nnz_a,
                                          const int32_t *x_indices, const float *x_values, int64_t nnz_x,
                                          int32_t *&y_indices, float *&y_values, int64_t &nnz_y);


// Radix sort end_bit for output dimension m.
int spmspv_sparse_y_esc_end_bit(int32_t m);
int spmspv_sparse_y_esc_full_bits_end_bit(int32_t m);


void gpu_spmspv_sparse_y_hash_esc_one_pass_f32(int32_t m, int32_t n,
                                              const int32_t *col_offsets, const int32_t *row_indices,
                                              const float *values, int64_t nnz_a,
                                              const int32_t *x_indices, const float *x_values,
                                              int64_t nnz_x,
                                              int32_t *&y_indices, float *&y_values, int64_t &nnz_y);


void gpu_spmspv_sparse_y_hash_esc_two_pass_f32(int32_t m, int32_t n,
                                              const int32_t *col_offsets, const int32_t *row_indices,
                                              const float *values, int64_t nnz_a,
                                              const int32_t *x_indices, const float *x_values,
                                              int64_t nnz_x,
                                              int32_t *&y_indices, float *&y_values, int64_t &nnz_y);


void gpu_spmspv_sparse_y_hash_dense_f32(int32_t m, int32_t n,
                                       const int32_t *col_offsets, const int32_t *row_indices,
                                       const float *values, int64_t nnz_a,
                                       const int32_t *x_indices, const float *x_values, int64_t nnz_x,
                                       int32_t *&y_indices, float *&y_values, int64_t &nnz_y);


void gpu_spmspv_sparse_y_dense_f32(int32_t m, int32_t n,
                                  const int32_t *col_offsets, const int32_t *row_indices,
                                  const float *values, int64_t nnz_a,
                                  const int32_t *x_indices, const float *x_values, int64_t nnz_x,
                                  int32_t *&y_indices, float *&y_values, int64_t &nnz_y);
