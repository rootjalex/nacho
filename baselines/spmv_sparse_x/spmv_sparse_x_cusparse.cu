// cuSPARSE sparse matrix sparse vector product, the vendor-library comparison
// point.
//
// cusparseSpMV only accepts a dense x (cusparseDnVecDescr_t), and the generic
// API has no sparse-matrix x sparse-vector routine. So x is treated as a
// sparse matrix with one column and the product goes through cusparseSpGEMM,
// which only takes CSR operands with NON_TRANSPOSE. CSC(A) is CSR(A^T), so we
// compute the transposed product
//
//     y^T (1 x m) = x^T (1 x k) * A^T (k x m)
//
// where x^T is a one-row CSR (row offsets [0, nnzX], column indices = x's
// indices) and A^T is the CSC(A) arrays read as CSR. SpGEMM only visits the
// rows of A^T (columns of A) that x selects. Its result is a sparse 1 x m row,
// whose column indices and values are y's indices and values. The sparse-y
// entry point returns them as they are; the dense-y entry point additionally
// scatters them with cusparseSparseToDense into the dense y that the generated
// dense-y kernel also produces.

#include "cuda_utils/cuda_utils.h"
#include "spmv_sparse_x/spmv_sparse_x_baselines.h"

#include <cuda_runtime.h>
#include <cusparse.h>

// connection to cuSPARSE library, created on first use and reused for all
// subsequent calls
static cusparseHandle_t handle = nullptr;

// y^T = x^T * A^T by SpGEMM. Returns the descriptor of sparse y^T, which the
// caller destroys along with rowOffsY, colIndsY and ValsY (nnzY entries each,
// except rowOffsY which has 2).
static cusparseSpMatDescr_t
spgemm_xt_at(int m, int k, int *colOffsA, int *rowIndsA, float *ValsA,
             int64_t nnzA, int *IndsX, float *ValsX, int64_t nnzX,
             int *&rowOffsY, int *&colIndsY, float *&ValsY, int64_t &nnzY) {

    const cudaStream_t stream = 0;
    // const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // initialize cuSPARSE handle if not already done
    if (handle == nullptr) {
        cusparseCreate(&handle);
        cusparseSetStream(handle, stream);
    }

    const cusparseOperation_t opX = CUSPARSE_OPERATION_NON_TRANSPOSE;
    const cusparseOperation_t opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
    const cudaDataType compute_type = CUDA_R_32F;
    const float alpha = 1.0f, beta = 0.0f;

    // describe sparse x^T as a one-row CSR: its only row spans all nnzX entries
    int *rowOffsX = nullptr;
    const int hostRowOffsX[2] = {0, static_cast<int>(nnzX)};
    CHECK_CUDA(cudaMallocAsync(&rowOffsX, sizeof(int) * 2, stream));
    CHECK_CUDA(cudaMemcpyAsync(rowOffsX, hostRowOffsX, sizeof(int) * 2,
                               cudaMemcpyHostToDevice, stream));
    cusparseSpMatDescr_t matX;
    CHECK_CUSPARSE(cusparseCreateCsr(
        &matX,                    // Output: cuSPARSE descriptor for x^T
        1,                        // Number of rows in x^T
        k,                        // Number of columns in x^T
        nnzX,                     // Number of nonzero elements in x
        (void *)rowOffsX,         // CSR row offsets, length 2
        (void *)IndsX,            // Index of each nonzero of x, length nnzX
        (void *)ValsX,            // Value of each nonzero of x, length nnzX
        CUSPARSE_INDEX_32I,       // Data type of row offsets: 32-bit integer
        CUSPARSE_INDEX_32I,       // Data type of column indices: 32-bit integer
        CUSPARSE_INDEX_BASE_ZERO, // Indices are zero-based (0, 1, 2, ...)
        compute_type              // Values are 32-bit floats
        ));

    // describe CSC(A) as CSR(A^T)
    cusparseSpMatDescr_t matA;
    CHECK_CUSPARSE(cusparseCreateCsr(
        &matA,              // Output: cuSPARSE descriptor for sparse matrix A^T
        k,                  // Number of rows in A^T (columns in A)
        m,                  // Number of columns in A^T (rows in A)
        nnzA,               // Number of nonzero elements in A
        (void *)colOffsA,   // CSC column offsets, length k + 1
        (void *)rowIndsA,   // Row index of each nonzero, length nnzA
        (void *)ValsA,      // Value of each nonzero, length nnzA
        CUSPARSE_INDEX_32I, // Data type of column offsets: 32-bit integer
        CUSPARSE_INDEX_32I, // Data type of row indices: 32-bit integer
        CUSPARSE_INDEX_BASE_ZERO, // Indices are zero-based (0, 1, 2, ...)
        compute_type              // Matrix values are 32-bit floats
        ));

    // describe sparse y^T. The row offsets are the only part whose size is
    // known before the product is symbolically computed; the rest is allocated
    // once cuSPARSE reports the count.
    CHECK_CUDA(cudaMallocAsync(&rowOffsY, sizeof(int) * 2, stream));
    cusparseSpMatDescr_t matY;
    CHECK_CUSPARSE(cusparseCreateCsr(&matY, 1, m, 0, rowOffsY, nullptr, nullptr,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, compute_type));

    cusparseSpGEMMDescr_t spgemm_desc;
    CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&spgemm_desc));

    // Both phases are asked for their scratch size with a null buffer, then run
    // with it.
    void *buffer1 = nullptr, *buffer2 = nullptr;
    size_t buffer1_bytes = 0, buffer2_bytes = 0;

    CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(
        handle, opX, opA, &alpha, matX, matA, &beta, matY, compute_type,
        CUSPARSE_SPGEMM_DEFAULT, spgemm_desc, &buffer1_bytes, nullptr));
    CHECK_CUDA(cudaMallocAsync(&buffer1, buffer1_bytes, stream));
    CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(
        handle, opX, opA, &alpha, matX, matA, &beta, matY, compute_type,
        CUSPARSE_SPGEMM_DEFAULT, spgemm_desc, &buffer1_bytes, buffer1));

    CHECK_CUSPARSE(cusparseSpGEMM_compute(
        handle, opX, opA, &alpha, matX, matA, &beta, matY, compute_type,
        CUSPARSE_SPGEMM_DEFAULT, spgemm_desc, &buffer2_bytes, nullptr));
    CHECK_CUDA(cudaMallocAsync(&buffer2, buffer2_bytes, stream));
    CHECK_CUSPARSE(cusparseSpGEMM_compute(
        handle, opX, opA, &alpha, matX, matA, &beta, matY, compute_type,
        CUSPARSE_SPGEMM_DEFAULT, spgemm_desc, &buffer2_bytes, buffer2));

    int64_t rowsY = 0, colsY = 0;
    CHECK_CUSPARSE(cusparseSpMatGetSize(matY, &rowsY, &colsY, &nnzY));

    CHECK_CUDA(cudaMallocAsync(&colIndsY, sizeof(int) * nnzY, stream));
    CHECK_CUDA(cudaMallocAsync(&ValsY, sizeof(float) * nnzY, stream));
    CHECK_CUSPARSE(cusparseCsrSetPointers(matY, rowOffsY, colIndsY, ValsY));
    CHECK_CUSPARSE(cusparseSpGEMM_copy(handle, opX, opA, &alpha, matX, matA,
                                       &beta, matY, compute_type,
                                       CUSPARSE_SPGEMM_DEFAULT, spgemm_desc));

    // free scratch space and destroy the operand descriptors
    CHECK_CUDA(cudaFreeAsync(buffer1, stream));
    CHECK_CUDA(cudaFreeAsync(buffer2, stream));
    CHECK_CUDA(cudaFreeAsync(rowOffsX, stream));
    CHECK_CUSPARSE(cusparseSpGEMM_destroyDescr(spgemm_desc));
    CHECK_CUSPARSE(cusparseDestroySpMat(matX));
    CHECK_CUSPARSE(cusparseDestroySpMat(matA));

    return matY;
}

void gpu_spmv_sparse_x_dense_y_cusparse_f32(int m, int k, int *colOffsA,
                                            int *rowIndsA, float *ValsA,
                                            int64_t nnzA, int *IndsX,
                                            float *ValsX, int64_t nnzX,
                                            float *&y) {

    const cudaStream_t stream = 0;
    const cudaDataType compute_type = CUDA_R_32F;

    int *rowOffsY = nullptr, *colIndsY = nullptr;
    float *ValsY = nullptr;
    int64_t nnzY = 0;
    cusparseSpMatDescr_t matY =
        spgemm_xt_at(m, k, colOffsA, rowIndsA, ValsA, nnzA, IndsX, ValsX, nnzX,
                     rowOffsY, colIndsY, ValsY, nnzY);

    // describe dense y as a 1 x m dense matrix, then scatter sparse y^T into it
    CHECK_CUDA(cudaMallocAsync(&y, sizeof(float) * m, stream));
    cusparseDnMatDescr_t matYDense;
    CHECK_CUSPARSE(cusparseCreateDnMat(&matYDense,   // descriptor to create
                                       1,            // number of rows
                                       m,            // number of columns
                                       m,            // leading dimension
                                       (void *)y,    // GPU pointer to y's data
                                       compute_type, // y contains 32-bit floats
                                       CUSPARSE_ORDER_ROW));

    size_t buffer3_bytes = 0;
    void *buffer3 = nullptr;
    CHECK_CUSPARSE(cusparseSparseToDense_bufferSize(
        handle, matY, matYDense, CUSPARSE_SPARSETODENSE_ALG_DEFAULT,
        &buffer3_bytes));
    if (buffer3_bytes > 0) {
        CHECK_CUDA(cudaMallocAsync(&buffer3, buffer3_bytes, stream));
    }
    CHECK_CUSPARSE(cusparseSparseToDense(
        handle, matY, matYDense, CUSPARSE_SPARSETODENSE_ALG_DEFAULT, buffer3));

    // free scratch space and the intermediate sparse y^T
    if (buffer3 != nullptr) {
        CHECK_CUDA(cudaFreeAsync(buffer3, stream));
    }
    CHECK_CUDA(cudaFreeAsync(rowOffsY, stream));
    CHECK_CUDA(cudaFreeAsync(colIndsY, stream));
    CHECK_CUDA(cudaFreeAsync(ValsY, stream));

    // destroy cuSPARSE descriptors
    CHECK_CUSPARSE(cusparseDestroySpMat(matY));
    CHECK_CUSPARSE(cusparseDestroyDnMat(matYDense));
}

void gpu_spmv_sparse_x_sparse_y_cusparse_f32(int m, int k, int *colOffsA,
                                             int *rowIndsA, float *ValsA,
                                             int64_t nnzA, int *IndsX,
                                             float *ValsX, int64_t nnzX,
                                             int *&IndsY, float *&ValsY,
                                             int64_t *nnzY) {

    const cudaStream_t stream = 0;

    // The one row of sparse y^T is sparse y: its column indices are y's
    // indices. Only the row offsets ([0, nnzY]) are dropped.
    int *rowOffsY = nullptr;
    cusparseSpMatDescr_t matY =
        spgemm_xt_at(m, k, colOffsA, rowIndsA, ValsA, nnzA, IndsX, ValsX, nnzX,
                     rowOffsY, IndsY, ValsY, *nnzY);

    CHECK_CUDA(cudaFreeAsync(rowOffsY, stream));
    CHECK_CUSPARSE(cusparseDestroySpMat(matY));
}
