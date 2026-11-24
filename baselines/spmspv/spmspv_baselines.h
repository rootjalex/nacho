#pragma once

// Comparison point for the generated spmspv_sparse_y kernel. Takes and returns raw
// pointers; the caller owns the operands and takes ownership of the result, which is
// allocated with cudaMallocAsync so Python can adopt it with the same deallocator the
// generated kernels use.

#include <cstdint>

// y = A * x, with A being m x k (CSC: k + 1 column offsets, nnzA row indices and values)
// and x a sparse vector (nnzX sorted, unique indices into [0, k) and their values).
// y is sparse: nnzY sorted, unique indices into [0, m) and their values.
void gpu_spmspv_sparse_y_cusparse_f32(int m, int k, int *colOffsA,
                                      int *rowIndsA, float *ValsA,
                                      int64_t nnzA, int *IndsX,
                                      float *ValsX, int64_t nnzX,
                                      int *&IndsY, float *&ValsY,
                                      int64_t *nnzY);
