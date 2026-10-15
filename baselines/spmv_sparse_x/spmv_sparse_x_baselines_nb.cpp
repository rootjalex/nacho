#include "baseline_types.h"
#include "spmv_sparse_x/spmv_sparse_x_baselines.h"

#include <nanobind/stl/pair.h>

#include <utility>

namespace nacho {
namespace baselines {

namespace {

ArrayGPU<float>
gpu_spmv_sparse_x_dense_y_cusparse(const CSRGpu &a,
                                   const ArrayGPU<int32_t> &x_indices,
                                   const ArrayGPU<float> &x_values) {

    float *y = nullptr;

    // a stores CSR(A^T), which has the same physical arrays as CSC(A).
    // If A is m x k, then A^T is k x m.
    const int32_t k = a.shape.data()[0];
    const int32_t m = a.shape.data()[1];

    gpu_spmv_sparse_x_dense_y_cusparse_f32(
        m, k,
        const_cast<int32_t *>(a.indptr.data()),  // CSC column offsets
        const_cast<int32_t *>(a.indices.data()), // CSC row indices
        const_cast<float *>(a.values.data()),    // CSC values
        static_cast<int64_t>(a.values.shape(0)), // nnz(A)
        const_cast<int32_t *>(
            x_indices.data()),                // sparse input vector x indices
        const_cast<float *>(x_values.data()), // sparse input vector x values
        static_cast<int64_t>(x_values.shape(0)), // nnz(x)
        y                                        // output vector y
    );

    // y was allocated by gpu_spmv_sparse_x_dense_y_cusparse_f32.
    // Adopt that GPU allocation and return it as an ArrayGPU<float>.
    return adopt_gpu<float>(y, static_cast<size_t>(m));
}

// Returns (y indices, y values).
std::pair<ArrayGPU<int32_t>, ArrayGPU<float>>
gpu_spmv_sparse_x_sparse_y_cusparse(const CSRGpu &a,
                                    const ArrayGPU<int32_t> &x_indices,
                                    const ArrayGPU<float> &x_values) {

    int32_t *y_indices = nullptr;
    float *y_values = nullptr;
    int64_t nnz_y = 0;

    // Same layout as the dense-y call: a stores CSR(A^T) == CSC(A).
    const int32_t k = a.shape.data()[0];
    const int32_t m = a.shape.data()[1];

    gpu_spmv_sparse_x_sparse_y_cusparse_f32(
        m, k, const_cast<int32_t *>(a.indptr.data()),
        const_cast<int32_t *>(a.indices.data()),
        const_cast<float *>(a.values.data()),
        static_cast<int64_t>(a.values.shape(0)),
        const_cast<int32_t *>(x_indices.data()),
        const_cast<float *>(x_values.data()),
        static_cast<int64_t>(x_values.shape(0)), y_indices, y_values, &nnz_y);

    // y_indices and y_values were allocated by
    // gpu_spmv_sparse_x_sparse_y_cusparse_f32; adopt both.
    return {adopt_gpu<int32_t>(y_indices, static_cast<size_t>(nnz_y)),
            adopt_gpu<float>(y_values, static_cast<size_t>(nnz_y))};
}

} // namespace

void register_spmv_sparse_x_baselines(nb::module_ &m) {
    m.def("gpu_spmv_sparse_x_dense_y_cusparse_f32",
          &gpu_spmv_sparse_x_dense_y_cusparse);
    m.def("gpu_spmv_sparse_x_sparse_y_cusparse_f32",
          &gpu_spmv_sparse_x_sparse_y_cusparse);
}

} // namespace baselines
} // namespace nacho
