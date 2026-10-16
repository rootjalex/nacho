#include "baseline_types.h"
#include "spmv_dense_x/spmv_dense_x_baselines.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>

namespace nacho {
namespace baselines {

namespace {

ArrayGPU<float> gpu_spmv_dense_x_cusparse(const CSRGpu &a,
                                          const ArrayGPU<float> &x) {

    float *y = nullptr;

    // a stores CSR(A^T), which has the same physical arrays as CSC(A).
    // If A is m x k, then A^T is k x m.
    const int32_t k = a.shape.data()[0];
    const int32_t m = a.shape.data()[1];

    gpu_spmv_dense_x_cusparse_f32(
        m, k,
        const_cast<int32_t *>(a.indptr.data()),  // CSC column offsets
        const_cast<int32_t *>(a.indices.data()), // CSC row indices
        const_cast<float *>(a.values.data()),    // CSC values
        static_cast<int64_t>(a.values.shape(0)), // nnz(A)
        const_cast<float *>(x.data()),           // dense input vector x
        y                                        // output vector y
    );

    // y was allocated by gpu_spmv_dense_x_cusparse_f32.
    // Adopt that GPU allocation and return it as an ArrayGPU<float>.
    return adopt_gpu<float>(y, static_cast<size_t>(m));
}

ArrayGPU<float> gpu_spmv_dense_x_lbs(const CSRGpu &a,
                                     const ArrayGPU<float> &x,
                                     std::optional<int32_t> num_blocks,
                                     std::optional<int32_t> threads_per_block) {
    // A launch argument left out (None) comes from LBS's occupancy-guided configuration.
    int default_blocks = 0, default_threads = 0;
    if (!num_blocks || !threads_per_block) {
        ::gpu_spmv_dense_x_lbs_launch_config(default_blocks, default_threads);
    }

    float *y = nullptr;

    // Same layout as the cuSPARSE call: a stores CSR(A^T) == CSC(A).
    const int32_t k = a.shape.data()[0];
    const int32_t m = a.shape.data()[1];

    gpu_spmv_dense_x_lbs_f32(m, k, const_cast<int32_t *>(a.indptr.data()),
                             const_cast<int32_t *>(a.indices.data()),
                             const_cast<float *>(a.values.data()),
                             static_cast<int64_t>(a.values.shape(0)),
                             const_cast<float *>(x.data()), y,
                             num_blocks.value_or(default_blocks),
                             threads_per_block.value_or(default_threads));

    return adopt_gpu<float>(y, static_cast<size_t>(m));
}

std::pair<int32_t, int32_t> gpu_spmv_dense_x_lbs_launch_config() {
    int num_blocks = 0, threads_per_block = 0;
    ::gpu_spmv_dense_x_lbs_launch_config(num_blocks, threads_per_block);
    return {num_blocks, threads_per_block};
}

} // namespace

void register_spmv_dense_x_baselines(nb::module_ &m) {
    m.def("gpu_spmv_dense_x_cusparse_f32", &gpu_spmv_dense_x_cusparse);
    m.def("gpu_spmv_dense_x_lbs_f32", &gpu_spmv_dense_x_lbs, nb::arg("a"),
          nb::arg("x"), nb::arg("num_blocks") = nb::none(),
          nb::arg("threads_per_block") = nb::none());
    m.def("gpu_spmv_dense_x_lbs_launch_config", &gpu_spmv_dense_x_lbs_launch_config);
}

} // namespace baselines
} // namespace nacho
