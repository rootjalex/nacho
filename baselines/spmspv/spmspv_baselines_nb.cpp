#include "baseline_types.h"
#include "spmspv/spmspv_baselines.h"

#include <nanobind/stl/pair.h>

#include <utility>

namespace nacho {
namespace baselines {

namespace {

// Returns (y indices, y values).
std::pair<ArrayGPU<int32_t>, ArrayGPU<float>>
gpu_spmspv_sparse_y_cusparse(const CSRGpu &a,
                             const ArrayGPU<int32_t> &x_indices,
                             const ArrayGPU<float> &x_values) {

    int32_t *y_indices = nullptr;
    float *y_values = nullptr;
    int64_t nnz_y = 0;

    // a stores CSR(A^T), which has the same physical arrays as CSC(A).
    // If A is m x k, then A^T is k x m.
    const int32_t k = a.shape.data()[0];
    const int32_t m = a.shape.data()[1];

    gpu_spmspv_sparse_y_cusparse_f32(
        m, k, const_cast<int32_t *>(a.indptr.data()),
        const_cast<int32_t *>(a.indices.data()),
        const_cast<float *>(a.values.data()),
        static_cast<int64_t>(a.values.shape(0)),
        const_cast<int32_t *>(x_indices.data()),
        const_cast<float *>(x_values.data()),
        static_cast<int64_t>(x_values.shape(0)), y_indices, y_values, &nnz_y);

    // y_indices and y_values were allocated by
    // gpu_spmspv_sparse_y_cusparse_f32; adopt both.
    return {adopt_gpu<int32_t>(y_indices, static_cast<size_t>(nnz_y)),
            adopt_gpu<float>(y_values, static_cast<size_t>(nnz_y))};
}

// The hand-written kernels take the same operands and return the same pair.
using HandWritten = void (*)(int32_t, int32_t, const int32_t *, const int32_t *, const float *,
                             int64_t, const int32_t *, const float *, int64_t, int32_t *&,
                             float *&, int64_t &);

template <HandWritten entry>
std::pair<ArrayGPU<int32_t>, ArrayGPU<float>>
gpu_spmspv_sparse_y_handwritten(const CSRGpu &a, const ArrayGPU<int32_t> &x_indices,
                                const ArrayGPU<float> &x_values) {
    // a stores CSR(A^T): A^T is n x m.
    const int32_t n = a.shape.data()[0];
    const int32_t m = a.shape.data()[1];

    int32_t *y_indices = nullptr;
    float *y_values = nullptr;
    int64_t nnz_y = 0;
    entry(m, n, a.indptr.data(), a.indices.data(), a.values.data(),
          static_cast<int64_t>(a.values.shape(0)), x_indices.data(), x_values.data(),
          static_cast<int64_t>(x_values.shape(0)), y_indices, y_values, nnz_y);

    return {adopt_gpu<int32_t>(y_indices, static_cast<size_t>(nnz_y)),
            adopt_gpu<float>(y_values, static_cast<size_t>(nnz_y))};
}

} // namespace

void register_spmspv_baselines(nb::module_ &m) {
    // A hand-written kernel that is not implemented yet raises NotImplementedError.
    nb::register_exception_translator([](const std::exception_ptr &p, void *) {
        try {
            std::rethrow_exception(p);
        } catch (const KernelNotImplemented &e) {
            PyErr_SetString(PyExc_NotImplementedError, e.what());
        }
    });

    m.def("gpu_spmspv_sparse_y_cusparse_f32",
          &gpu_spmspv_sparse_y_cusparse);
    m.def("gpu_spmspv_sparse_y_esc_f32",
          &gpu_spmspv_sparse_y_handwritten<gpu_spmspv_sparse_y_esc_f32>);
    m.def("gpu_spmspv_sparse_y_esc_full_bits_f32",
          &gpu_spmspv_sparse_y_handwritten<gpu_spmspv_sparse_y_esc_full_bits_f32>);
    m.def("spmspv_sparse_y_esc_end_bit", &spmspv_sparse_y_esc_end_bit);
    m.def("spmspv_sparse_y_esc_full_bits_end_bit", &spmspv_sparse_y_esc_full_bits_end_bit);
    m.def("gpu_spmspv_sparse_y_hash_esc_one_pass_f32",
          &gpu_spmspv_sparse_y_handwritten<gpu_spmspv_sparse_y_hash_esc_one_pass_f32>);
    m.def("gpu_spmspv_sparse_y_hash_esc_two_pass_f32",
          &gpu_spmspv_sparse_y_handwritten<gpu_spmspv_sparse_y_hash_esc_two_pass_f32>);
    m.def("gpu_spmspv_sparse_y_hash_dense_f32",
          &gpu_spmspv_sparse_y_handwritten<gpu_spmspv_sparse_y_hash_dense_f32>);
    m.def("gpu_spmspv_sparse_y_dense_f32",
          &gpu_spmspv_sparse_y_handwritten<gpu_spmspv_sparse_y_dense_f32>);

}

} // namespace baselines
} // namespace nacho
