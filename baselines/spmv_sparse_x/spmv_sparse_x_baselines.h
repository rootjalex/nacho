#pragma once

// Comparison point for the generated spmv_sparse_x_* kernels. Takes and returns
// raw pointers; the caller owns the operands and takes ownership of the result,
// which is allocated with cudaMallocAsync so Python can adopt it with the same
// deallocator the generated kernels use.

#include <cstdint>

// y = A * x, with A being m x k and x being k x 1 (sparse vector: nnzX sorted,
// unique indices into [0, k) and their values).
// y is dense, length m.
void gpu_spmv_sparse_x_dense_y_cusparse_f32(int m, int k, int *colOffsA,
                                            int *rowIndsA, float *ValsA,
                                            int64_t nnzA, int *IndsX,
                                            float *ValsX, int64_t nnzX,
                                            float *&y);

// y is sparse: nnzY sorted, unique indices into [0, m) and their values.
void gpu_spmv_sparse_x_sparse_y_cusparse_f32(int m, int k, int *colOffsA,
                                             int *rowIndsA, float *ValsA,
                                             int64_t nnzA, int *IndsX,
                                             float *ValsX, int64_t nnzX,
                                             int *&IndsY, float *&ValsY,
                                             int64_t *nnzY);
