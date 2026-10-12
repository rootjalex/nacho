#pragma once

// Comparison point for the generated spmv_dense_x kernel. Takes and returns raw
// pointers; the caller owns the operands and takes ownership of the result,
// which is allocated with cudaMallocAsync so Python can adopt it with the same
// deallocator the generated kernels use.

#include <cstdint>

// y = A * x, with A being m x k and x being k x 1 (dense vector).
void gpu_spmv_dense_x_cusparse_f32(int m, int k, int *colOffsA, int *rowIndsA,
                                   float *ValsA, int64_t nnzA, float *x,
                                   float *&y);

// Load-balanced search: one thread per nonzero, binary search for the owning
// column, atomic add into y.
void gpu_spmv_dense_x_lbs_f32(int m, int k, int *colOffsA, int *rowIndsA,
                              float *ValsA, int64_t nnzA, float *x, float *&y);
