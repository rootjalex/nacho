#pragma once

#include "Frontend.h"

#include <optional>
#include <string>
#include <vector>

namespace nacho {

enum class Target {
    CPU,
    GPU,
};

// How the scatter reduction (expand-sort-contract) sorts the expanded contributions by
// output coordinate before contracting them. See Kernel::scatter_sort.
enum class ScatterSort {
    // Segmented sort: cub::DeviceSegmentedSort, one segment per coordinate of the dense
    // level outside the reduced one. CUB radix sorts each large segment with a single
    // thread block, over all key bits (and small segments with warp merge sorts).
    Segmented,
    // Device-wide radix sort: cub::DeviceRadixSort over the whole intermediate, spread
    // across the GPU and over only the key bits the output size needs. Only valid when
    // there is a single segment, i.e. no level outside the reduced one (e.g. a sparse
    // vector output).
    DeviceRadix,
};

// "cpu" / "gpu" — the infix used in generated file names, entry points and Python names.
const char *target_tag(Target target);

// Declares one kernel: an expression, the targets to generate it for, and the
// Python names to expose it under.
//
//     Kernel("csr_mul")
//         .expr(a_csr_ij * b_csr_ij)
//         .targets({Target::CPU, Target::GPU})
//         .emit();
//
// Everything but the name and expression has a default, so the common case is
// three lines.
class Kernel {
public:
    explicit Kernel(std::string name);

    Kernel &expr(Expr expression);

    // Defaults to {Target::CPU, Target::GPU}.
    Kernel &targets(std::vector<Target> targets);

    // Name of the result tensor, and so of its generated struct. Defaults to "Z".
    Kernel &result_name(std::string name);

    // Storage format of the result. Defaults to the format inferred from the expression,
    // which is sparse along any index that is sparse in an operand. Must order the same
    // indices as the inferred format.
    Kernel &result_format(Format format);

    // The order the kernel takes its operands in, in both the C++ signature and the
    // Python wrapper. Must name every operand of the expression exactly once. Defaults
    // to the operands' names in lexicographic order.
    Kernel &operand_ordering(std::vector<std::string> names);

    // Overrides the Python function name for one target.
    // Defaults to "<cpu|gpu>_<kernel name>_f32".
    Kernel &python_name(Target target, std::string name);

    // Whether to generate nanobind bindings alongside the kernel. Defaults to true.
    Kernel &bindings(bool enabled);

    // When disabled, work is partitioned once over the whole loop nest instead of being
    // re-partitioned at every sparse intersection level. Defaults to enabled; turning it
    // off gives a comparison point for what the recursive scheme buys.
    Kernel &recursive_partitioning(bool enabled);

    // The sort a scatter reduction uses. Defaults to ScatterSort::Segmented (segmented
    // sort); the generated code for that default is unchanged. ScatterSort::DeviceRadix
    // (device-wide radix sort) sorts with the whole GPU instead of one thread block per
    // segment, and is rejected at generation
    // time for a reduction with more than one segment. Has no effect on kernels without
    // a scatter reduction.
    Kernel &scatter_sort(ScatterSort sort);

    // Generates the kernel for each target. A no-op if this kernel was excluded by
    // set_selected_kernels().
    void emit();

    std::string python_name_for(Target target) const;

private:
    std::string name_;
    Expr expr_;
    std::vector<Target> targets_{Target::CPU, Target::GPU};
    std::string result_name_ = "Z";
    std::optional<Format> result_format_;
    std::vector<std::string> operand_ordering_;
    std::vector<std::pair<Target, std::string>> python_names_;
    bool bindings_ = true;
    bool recursive_partitioning_ = true;
    ScatterSort scatter_sort_ = ScatterSort::Segmented;
};

// Restricts which kernels emit(). An empty list means "all", which is the default.
void set_selected_kernels(std::vector<std::string> names);
bool kernel_is_selected(const std::string &name);

// Handles the compiler's command line:
//   --kernels csr_mul,dcsr_mul   generate only these (default: all)
//   --output-dir DIR             where to write generated sources (default: generated)
// Returns false if the arguments were malformed, after printing usage.
bool parse_command_line(int argc, char **argv);

} // namespace nacho
