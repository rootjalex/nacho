"""Sparse matrix sparse vector multiplication: the generated kernels against cuSPARSE.

Contracts j out of a[i,j] * b[j], where b (x) is a sparse vector. This is a
column-major format traversal of the sparse matrix, restricted to the columns
that x selects. Every implementation is timed twice, once per output format:

- dense y:  y[i] stored for every row, as cuSPARSE's SpMV would produce.
- sparse y: only the rows some selected column stores, as sorted unique
  indices and their values. Nacho accumulates contributions to the same row
  with its scatter reduction (expand-sort-contract).

Nacho's sparse y is timed twice, sorting the contributions with each of two radix
sorts. The segmented sort (cub::DeviceSegmentedSort; spmv_sparse_x_sparse_y, the
default) sorts each large segment with one thread block, over all key bits; SpMSpV has
a single segment, so one block sorts everything. The device-wide radix sort
(cub::DeviceRadixSort; spmv_sparse_x_sparse_y_radix, ScatterSort::DeviceRadix)
distributes the sort across the GPU and processes only the key bits the output size
needs. Its speedup reflects both differences.

cuSPARSE has no sparse-matrix x sparse-vector SpMV that keeps x sparse: cusparseSpMV
takes a dense x. The baseline therefore treats x as a sparse one-row matrix and runs
the sparse x sparse product y^T = x^T * A^T with SpGEMM, where A^T in CSR is the same
CSC(A) arrays Nacho takes. Its one result row is sparse y as it is: its column
indices are y's indices. For dense y it is then scattered into a dense vector
(cusparseSparseToDense). That scatter is timed, since Nacho's dense-y kernel also
writes a dense y; the difference between cuSPARSE's dense-y and sparse-y times is
the cost of that conversion alone.

Timing boundaries are the same for every implementation: from operands already on
the device, in the representation each takes, to the result on the device. That
includes each implementation's own scratch and output allocation. Nacho and
cuSPARSE both read the length of the result back to the host to size it.

Correctness is checked against a float64 reference computed independently from
CSC(A) and x (see _reference). Sparse results must hold exactly the rows of y that
some selected column stores, sorted and unique, including rows whose contributions
cancel to zero.

    python benchmarks/spmv_sparse_x.py                         # every usable matrix
    python benchmarks/spmv_sparse_x.py --start 0 --end 1300    # the first 1,300
    python benchmarks/spmv_sparse_x.py --start 1388            # evaluation: nnz(A) >= 10^6
    python benchmarks/spmv_sparse_x.py --occupancy             # compare launch configurations

Evaluation sweeps start at --start 1388, the first matrix with nnz(A) >= 10^6 in the
nnz-sorted matrix list (324 of the 1,712 usable matrices; --start 1280, nnz >= 5 * 10^5,
keeps 432). Below that, a call takes ~10-15 us and is dominated by host-side overhead
(kernel launches, allocation, memset) rather than GPU work, so it measures the launch
path, not the kernels. Such short calls are also too brief for the single warmup call to
bring an idle GPU's clocks back up. The indices assume the current SuiteSparse
directory; if matrices are added or removed, find the first one at the nnz threshold.

With --occupancy, benchmark Nacho using both default and CUDA occupancy-guided launch
configurations: dense-y ESC, sparse-y ESC and sparse-y device-wide radix, each at the
configuration its own kernel's occupancy recommendation gives.

Plots:
    spmv_sparse_x_dense_y_gpu_<start>-<end>         # dense y: runtime vs nnz(A),
                                                    # Nacho and cuSPARSE
    spmv_sparse_x_sparse_y_gpu_<start>-<end>        # sparse y: runtime vs ESC
                                                    # contributions, Nacho, cuSPARSE,
                                                    # Nacho (radix)
    spmv_sparse_x_sparse_y_speedup_gpu_<start>-<end>  # sparse y: speedup over standard
                                                      # ESC vs ESC contributions, of
                                                      # Nacho (radix) and, with
                                                      # --occupancy, Nacho (occupancy)
                                                      # and Nacho (radix + occupancy)
  with --occupancy, also:
    spmv_sparse_x_dense_y_occupancy_speedup_gpu_<start>-<end>  # default / occupancy

Results are also saved as CSV and NPZ files.
"""
import pandas as pd
import torch

import nacho

import config
from common.compare import summarize, summarize_crossover, summarize_speedups, summary_file
from common.parser import load_csc, matrix_list
from common.plotter import OCCUPANCY_SPEEDUP_STYLES, plot_runtime, plot_scatter, plot_speedup
from common.timing import flush_gpu_state, gpu_time, parse_sweep_args
from common.csr import as_nacho_csr, to_baseline_csr
from common.occupancy import OccupancyCSV, add_occupancy_argument, occupancy_speedups

# Products whose intermediate does not fit on the device. They are listed rather than
# detected because a product that runs out cannot release what it already allocated, so
# every later iteration would see less memory than the one before.
SKIP_INDICES = frozenset()

# Fraction of x's entries that are nonzero.
X_DENSITY = 0.01

# A result is correct if every entry is within RTOL * (|A| |x|)_i + ATOL of the
# reference. The bound scales with the magnitude of the terms summed rather than with
# |y|: implementations accumulate in different orders (Nacho's with atomics, so not
# even the same order run to run), and when terms cancel, y can be near zero while
# the rounding error stays proportional to the terms.
RTOL = 1e-5
ATOL = 1e-6

# Nonzeros of A the reference visits per step, so its temporaries stay a fixed size
# rather than several times the matrix.
REFERENCE_CHUNK = 1 << 25

OUTPUTS = ("dense_y", "sparse_y")
# Every timed (implementation, output); the device-wide radix sort only applies to sparse y.
PRODUCTS = (
    ("nacho", "dense_y"),
    ("nacho", "sparse_y"),
    ("nacho_radix", "sparse_y"),
    ("cusparse", "dense_y"),
    ("cusparse", "sparse_y"),
)
# The products --occupancy times again at their occupancy-guided launch configurations.
OCCUPANCY_PRODUCTS = (
    ("nacho", "dense_y"),
    ("nacho", "sparse_y"),
    ("nacho_radix", "sparse_y"),
)


def failure_reason(label, result, reference, tolerance):
    """Print the entry furthest outside its tolerance."""
    excess = (result.double() - reference).abs() - tolerance
    index = excess.argmax().item()
    print(
        f"  {label} max error at {index}: "
        f"result={result[index]}  "
        f"ref={reference[index]}  "
        f"tolerance={tolerance[index]}"
    )


def sparse_vector(length, density=X_DENSITY, device="cuda"):
    """Create a sparse float32 vector as (sorted unique indices, values), drawn from
    config.SEED so every run uses the same x. At least one entry is nonzero."""

    torch.manual_seed(config.SEED)
    nnz = max(1, round(density * length))
    indices = torch.randperm(length, device=device)[:nnz].sort().values
    values = torch.randn(nnz, dtype=torch.float32, device=device)
    return indices.to(torch.int32), values


def _time_product(label, run):
    """(result, milliseconds), or (None, None) if the product could not be computed."""
    try:
        return gpu_time(run)
    except (RuntimeError, MemoryError) as error:
        print(f"  {label:<18} did not complete: {error}")
        return None, None


def _reference(A_csr_t, x_indices, x_values):
    """float64 (y, |A||x|, sparse-y pattern, number of contributions), computed directly
    from CSR(A^T) == CSC(A): every stored a[i,j] whose column j is in x contributes
    a[i,j] * x[j] to y[i]."""
    k, m = A_csr_t.shape
    crow = A_csr_t.crow_indices()
    rows_of_entry = A_csr_t.col_indices()
    values = A_csr_t.values()
    in_x = torch.zeros(k, dtype=torch.bool, device="cuda")
    in_x[x_indices.long()] = True
    x_dense = torch.zeros(k, dtype=torch.float64, device="cuda")
    x_dense[x_indices.long()] = x_values.double()

    y = torch.zeros(m, dtype=torch.float64, device="cuda")
    bound = torch.zeros(m, dtype=torch.float64, device="cuda")
    stored = torch.zeros(m, dtype=torch.bool, device="cuda")
    contributions = 0
    for begin in range(0, values.numel(), REFERENCE_CHUNK):
        stop = min(begin + REFERENCE_CHUNK, values.numel())
        position = torch.arange(begin, stop, dtype=crow.dtype, device="cuda")
        column = torch.searchsorted(crow, position, right=True) - 1
        selected = in_x[column]
        rows = rows_of_entry[begin:stop][selected].long()
        terms = values[begin:stop][selected].double() * x_dense[column[selected]]
        y.index_add_(0, rows, terms)
        bound.index_add_(0, rows, terms.abs())
        stored[rows] = True
        contributions += int(selected.sum())
    return y, bound, stored.nonzero().squeeze(1), contributions


def _check_dense(label, y, reference):
    y_ref, bound, _, _ = reference
    tolerance = RTOL * bound + ATOL
    correct = y.shape == y_ref.shape and bool(
        ((y.double() - y_ref).abs() <= tolerance).all()
    )
    if not correct and y.shape == y_ref.shape:
        failure_reason(label, y, y_ref, tolerance)
    return correct


def _check_sparse(label, indices, values, reference):
    y_ref, bound, pattern, _ = reference
    indices = indices.long()
    if indices.numel() > 1 and not bool((indices[1:] > indices[:-1]).all()):
        print(f"  {label} indices are not sorted and unique")
        return False
    if not torch.equal(indices, pattern):
        print(
            f"  {label} pattern differs from the reference: "
            f"{indices.numel()} entries, expected {pattern.numel()}"
        )
        return False
    tolerance = RTOL * bound[indices] + ATOL
    correct = bool(((values.double() - y_ref[indices]).abs() <= tolerance).all())
    if not correct:
        failure_reason(label, values, y_ref[indices], tolerance)
    return correct


def _measure_pair(A_csr_t, x_indices, x_values, launch, occupancy=None):
    """Time every implementation, with dense and sparse y, on one product and check
    each against the reference. With occupancy ({product: launch} for every product in
    OCCUPANCY_PRODUCTS), also time those products at their occupancy-guided launch
    configurations.

    Returns (stats, {(implementation, output): ms}, correct, rows): correct covers the
    standard products, and rows has one entry per implementation, output and launch
    mode timed."""

    k = A_csr_t.shape[0]

    # ------------------------------------------------------------------
    # Matrix/vector representations for Nacho and cuSPARSE
    # ------------------------------------------------------------------

    # cuSPARSE: baseline representation of CSC(A). A_csr_t already has int32 indices,
    # so this rewraps its buffers rather than copying them.
    A_cusparse = to_baseline_csr(A_csr_t, "cuda")

    # Nacho: the same CSC(A) buffers.
    A_nacho = as_nacho_csr(A_cusparse)

    # Nacho: Convert sparse vector to nacho SparseVector_gpu
    x_nacho = nacho.to_sparse_vector(x_indices, x_values, k, "cuda")

    reference = _reference(A_csr_t, x_indices, x_values)
    stats = {
        "nnz_A": A_csr_t.values().numel(),
        "nnz_x": x_values.numel(),
        "contributions": reference[3],
        "nnz_y": reference[2].numel(),
    }
    print(
        f"  nnz(A)={stats['nnz_A']}  nnz(x)={stats['nnz_x']}  "
        f"contributions={stats['contributions']}  nnz(y)={stats['nnz_y']}"
    )

    # ------------------------------------------------------------------
    # The products. Each returns a dense (m,) y, or sparse y as (indices, values).
    # y's class is shared with x's, so Nacho's sparse y keeps its i indices in the field
    # named after j.
    # ------------------------------------------------------------------

    products = {
        ("nacho", "dense_y"): lambda: nacho.gpu_spmv_sparse_x_dense_y_f32(
            A_nacho, x_nacho, *launch
        ),
        ("nacho", "sparse_y"): lambda: nacho.gpu_spmv_sparse_x_sparse_y_f32(
            A_nacho, x_nacho, *launch
        ),
        ("nacho_radix", "sparse_y"): lambda: nacho.gpu_spmv_sparse_x_sparse_y_radix_f32(
            A_nacho, x_nacho, *launch
        ),
        ("cusparse", "dense_y"): lambda: nacho.gpu_spmv_sparse_x_dense_y_cusparse_f32(
            A_cusparse, x_indices, x_values
        ),
        ("cusparse", "sparse_y"): lambda: nacho.gpu_spmv_sparse_x_sparse_y_cusparse_f32(
            A_cusparse, x_indices, x_values
        ),
    }
    as_output = {
        ("nacho", "dense_y"): lambda r: r.values,
        ("nacho", "sparse_y"): lambda r: (r.dim_j_indices, r.values),
        ("nacho_radix", "sparse_y"): lambda r: (r.dim_j_indices, r.values),
        ("cusparse", "dense_y"): lambda r: r,
        ("cusparse", "sparse_y"): lambda r: r,
    }

    def time_and_check(key, label, run):
        """(ms, correct) of one product."""
        result, ms = _time_product(label, run)
        if result is None:
            return None, False  # an implementation that did not complete has not passed
        result = as_output[key](result)
        if key[1] == "dense_y":
            return ms, _check_dense(label, result, reference)
        return ms, _check_sparse(label, *result, reference)

    runtimes, verdicts = {}, {}
    for key, run in products.items():
        label = f"{key[0]} {key[1].replace('_', '-')}"
        runtimes[key], verdicts[key] = time_and_check(key, label, run)
    correct = all(verdicts.values())

    # ------------------------------------------------------------------
    # Occupancy-guided launch configurations
    # ------------------------------------------------------------------

    # Occupancy runs vs reference. These are reported separately and do not affect the
    # standard run's correctness.
    entry_points = {
        ("nacho", "dense_y"): nacho.gpu_spmv_sparse_x_dense_y_f32,
        ("nacho", "sparse_y"): nacho.gpu_spmv_sparse_x_sparse_y_f32,
        ("nacho_radix", "sparse_y"): nacho.gpu_spmv_sparse_x_sparse_y_radix_f32,
    }
    occupancy_runtimes, occupancy_verdicts = {}, {}
    for key in OCCUPANCY_PRODUCTS if occupancy is not None else ():
        label = f"{key[0].replace('_', ' ')} occ {key[1].replace('_', '-')}"
        occupancy_runtimes[key], occupancy_verdicts[key] = time_and_check(
            key, label, lambda run=entry_points[key], key=key: run(A_nacho, x_nacho, *occupancy[key])
        )

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    def fmt(ms):
        return "      -" if ms is None else f"{ms:7.4f}"

    print("                  dense-y ms  sparse-y ms  dense-y - sparse-y")
    for name in ("nacho", "nacho_radix", "cusparse"):
        dense_ms, sparse_ms = (
            runtimes.get((name, "dense_y")),
            runtimes[(name, "sparse_y")],
        )
        delta = (
            "      -"
            if dense_ms is None or sparse_ms is None
            else f"{dense_ms - sparse_ms:+7.4f}"
        )
        print(f"  {name:<14} {fmt(dense_ms)}     {fmt(sparse_ms)}      {delta}")
    print(f"  correct={correct}")
    for key, ms in occupancy_runtimes.items():
        label = f"{key[0].replace('_', ' ')} occ {key[1].replace('_', '-')}"
        print(f"  {label:<23} {fmt(ms)} ms   correct={occupancy_verdicts[key]}   "
              "launch=%dx%d" % tuple(occupancy[key]))

    # One row per implementation, output and launch mode, for the occupancy experiment's
    # CSV.
    timed = []
    for output in OUTPUTS:
        timed += [
            ("nacho", output, "standard", launch,
             runtimes[("nacho", output)], verdicts[("nacho", output)]),
            ("cusparse", output, "library", (None, None),
             runtimes[("cusparse", output)], verdicts[("cusparse", output)]),
        ]
    timed.append(("nacho_radix", "sparse_y", "standard", launch,
                  runtimes[("nacho_radix", "sparse_y")], verdicts[("nacho_radix", "sparse_y")]))
    for key in occupancy_runtimes:
        timed.append((*key, "occupancy", occupancy[key], occupancy_runtimes[key],
                      occupancy_verdicts[key]))
    rows = [
        {
            "implementation": implementation,
            "output": output,
            "launch_mode": mode,
            "num_blocks": blocks,
            "threads_per_block": threads,
            "latency_ms": ms,
            # A product that did not complete has not passed.
            "correct": ok,
        }
        for implementation, output, mode, (blocks, threads), ms, ok in timed
    ]

    del (
        A_nacho,
        A_cusparse,
        x_nacho,
        reference,
    )
    # flush_gpu_state()
    return stats, runtimes, correct, rows


def _run(name, launch, occupancy=None):
    """(stats, runtimes, correct, rows) for one matrix."""
    A_csr_t = load_csc(name)
    x_indices, x_values = sparse_vector(A_csr_t.shape[0], device="cuda")
    return _measure_pair(A_csr_t, x_indices, x_values, launch, occupancy)


def occupancy_launches():
    """The occupancy-guided (num_blocks, threads_per_block) of each product in
    OCCUPANCY_PRODUCTS on this device, each queried from its own kernel's CUDA occupancy
    recommendation. They depend only on the kernels and the device, not on the matrix."""
    return {
        ("nacho", "dense_y"): nacho.gpu_spmv_sparse_x_dense_y_f32_launch_config(),
        ("nacho", "sparse_y"): nacho.gpu_spmv_sparse_x_sparse_y_f32_launch_config(),
        ("nacho_radix", "sparse_y"): nacho.gpu_spmv_sparse_x_sparse_y_radix_f32_launch_config(),
    }


OCCUPANCY_CSV_FIELDS = ["index", "matrix", "nnz", "implementation", "output",
                        "launch_mode", "num_blocks", "threads_per_block", "latency_ms",
                        "correct"]

# Series styles shared by the two sparse-y figures (Okabe-Ito colors), all filled circles.
SPARSE_Y_STYLES = {
    "Nacho": {"color": "#0072B2", "marker": "o"},
    "cuSPARSE": {"color": "#009E73", "marker": "o"},
    "Nacho (radix)": {"color": "#D55E00", "marker": "o"},
    "Nacho (occupancy)": {"color": "#56B4E9", "marker": "o"},
    "Nacho (radix + occupancy)": {"color": "#CC79A7", "marker": "o"},
}
# Rows keyed (implementation, output, mode): standard ESC is the speedup baseline.
SPARSE_Y_ESC = ("nacho", "sparse_y", "standard")
SPARSE_Y_RUNTIME = {
    "Nacho": SPARSE_Y_ESC,
    "cuSPARSE": ("cusparse", "sparse_y", "library"),
    "Nacho (radix)": ("nacho_radix", "sparse_y", "standard"),
}
SPARSE_Y_OVER_ESC = {
    "Nacho (occupancy)": ("nacho", "sparse_y", "occupancy"),
    "Nacho (radix)": ("nacho_radix", "sparse_y", "standard"),
    "Nacho (radix + occupancy)": ("nacho_radix", "sparse_y", "occupancy"),
}


def plot_sparse_y(start, end, indices, contributions, rows):
    """The two sparse-y figures, against the number of ESC contributions sorted:

    - spmv_sparse_x_sparse_y_gpu_<start>-<end>: runtimes of nacho (segmented ESC),
      cuSPARSE and nacho with the device-wide radix sort, each at its default launch.
    - spmv_sparse_x_sparse_y_speedup_gpu_<start>-<end>: standard ESC's latency over each
      of the other nacho configurations'. The occupancy series are only there when rows
      have them (a --occupancy run).

    rows has, per matrix (in the order of indices and contributions), {(implementation,
    output, mode): {"latency_ms", "correct"}}. Matrices with no contribution count, or
    none to sort, have no place on the log axis; they are left out and counted."""
    keep = [k for k, c in enumerate(contributions) if c is not None and c > 0]
    print(f"sparse-y figures: {len(contributions) - len(keep)} of {len(contributions)} "
          "matrices left out (no contribution count, or no contributions)")
    if not keep:
        return
    x = [contributions[k] for k in keep]
    ids = [indices[k] for k in keep]

    def measured(key):
        return ([rows[k][key]["latency_ms"] for k in keep],
                [bool(rows[k][key]["correct"]) for k in keep])

    plot_runtime(f"spmv_sparse_x_sparse_y_gpu_{start}-{end}", x, "ESC contributions sorted",
                 {label: measured(key) for label, key in SPARSE_Y_RUNTIME.items()},
                 SPARSE_Y_STYLES, point_ids=ids)

    over_esc = {}
    for label, key in SPARSE_Y_OVER_ESC.items():
        if any(key not in rows[k] for k in keep):
            continue  # e.g. no occupancy runs without --occupancy
        speedups, correct = [], []
        for k in keep:
            base, other = rows[k][SPARSE_Y_ESC], rows[k][key]
            known = base["latency_ms"] is not None and other["latency_ms"] is not None
            speedups.append(base["latency_ms"] / other["latency_ms"] if known else None)
            correct.append(bool(base["correct"] and other["correct"]))
        over_esc[label] = (speedups, correct)
    plot_speedup(f"spmv_sparse_x_sparse_y_speedup_gpu_{start}-{end}", x,
                 "ESC contributions sorted", "Speedup over ESC", over_esc, point_ids=ids,
                 styles=SPARSE_Y_STYLES)


def benchmark_spmv_sparse_x(start, end, save_and_plot=True, occupancy=False):
    """Nacho vs cuSPARSE, with dense and sparse y, on a sweep of sparse
    matrices. Returns the indices of the products that failed.

    With occupancy, nacho's ESC and device-wide radix kernels are also run at their
    occupancy-guided launch configurations, which adds the occupancy figures and a CSV of
    one row per matrix, implementation, output and launch mode (see the module
    docstring)."""

    # The fixed grid, passed explicitly: launch_args() now passes nothing by default, and
    # this script's standard launch is the one --occupancy compares against.
    launch = (config.NUM_BLOCKS, config.THREADS_PER_BLOCK)
    occupancy_launch = occupancy_launches() if occupancy else None
    if occupancy_launch is not None:
        print("standard launch: %dx%d" % tuple(launch))
        for (implementation, output), config_ in occupancy_launch.items():
            print(f"{implementation} {output} occupancy launch: %dx%d" % tuple(config_))

    df = matrix_list()
    if end is None:
        end = len(df)

    rows, failed, failed_occ = [], [], []
    # Per matrix, {(implementation, output, mode): row}, for the device-wide radix comparison.
    product_rows = []
    # Per matrix with --occupancy: (index, name, nnz, {(implementation, output, mode):
    # row}), so the default and occupancy timings of the same matrix are compared
    # directly.
    occupancy_matrices = []

    occupancy_csv = OccupancyCSV(f"spmv_sparse_x_occupancy_gpu_{start}-{end}.csv",
                                 OCCUPANCY_CSV_FIELDS, save=occupancy and save_and_plot)

    def record_occupancy(index, name, nnz, occupancy_rows):
        by_key = {(row["implementation"], row["output"], row["launch_mode"]): row
                  for row in occupancy_rows}
        occupancy_matrices.append((index, name, nnz, by_key))
        if not all(by_key[(*key, "occupancy")]["correct"] for key in OCCUPANCY_PRODUCTS):
            print(f"  OCCUPANCY FAILED at {index}")
            failed_occ.append(index)
        occupancy_csv.write(index, name, nnz, occupancy_rows)

    def incomplete_rows():
        """The rows of a matrix that did not fit: every product incomplete."""
        modes = []
        for output in OUTPUTS:
            modes += [("nacho", output, "standard", launch),
                      ("cusparse", output, "library", (None, None))]
        modes.append(("nacho_radix", "sparse_y", "standard", launch))
        if occupancy:
            modes += [(*key, "occupancy", occupancy_launch[key]) for key in OCCUPANCY_PRODUCTS]
        return [{"implementation": implementation, "output": output, "launch_mode": mode,
                 "num_blocks": blocks, "threads_per_block": threads,
                 "latency_ms": None, "correct": False}
                for implementation, output, mode, (blocks, threads) in modes]

    try:
        for i in range(start, end):
            print(f"\nIteration {i}")
            if i in SKIP_INDICES:
                print("  skipped, intermediate does not fit on the device")
                continue

            flush_gpu_state()

            # Parsing the largest files takes minutes; say which one this is.
            name = df.iloc[i]["name"]
            print(f"  {name}  nnz={int(df.iloc[i]['nnz']):,}")

            # A matrix that does not fit is recorded as incomplete rather than ending the
            # sweep. Everything it allocated went through torch and lives in _run's frame,
            # so it is released once the exception is handled.
            try:
                stats, runtimes, correct, occupancy_rows = _run(
                    name, launch, occupancy_launch)
            except (torch.OutOfMemoryError, MemoryError) as error:
                print(f"  did not fit: {str(error).splitlines()[0]}")
                stats = {
                    "nnz_A": int(df.iloc[i]["nnz"]),
                    "nnz_x": None,
                    "contributions": None,
                    "nnz_y": None,
                }
                runtimes = {key: None for key in PRODUCTS}
                correct = False
                occupancy_rows = incomplete_rows()
            rows.append(
                {
                    "index": i,
                    "matrix": df.iloc[i]["name"],
                    **stats,
                    **{
                        f"{name}_{output}_ms": ms for (name, output), ms in runtimes.items()
                    },
                    "correct": correct,
                }
            )
            if not correct:
                print(f"  FAILED at {i}")
                failed.append(i)
            product_rows.append({(row["implementation"], row["output"], row["launch_mode"]): row
                                 for row in occupancy_rows})
            if occupancy:
                record_occupancy(i, name, stats["nnz_A"], occupancy_rows)

            # flush_gpu_state()
    finally:
        occupancy_csv.close()

    results = pd.DataFrame(rows)

    def column(name, output):
        return [None if pd.isna(t) else t for t in results[f"{name}_{output}_ms"]]

    # The summaries are printed and also saved: the standard ones to one file and, with
    # --occupancy, the occupancy experiment's to another.
    with summary_file(f"spmv_sparse_x_gpu_{start}-{end}_summary.txt", save=save_and_plot):
        # Plotting and summarizing results
        if save_and_plot:
            config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            results.to_csv(
                config.RESULTS_DIR / f"spmv_sparse_x_gpu_{start}-{end}.csv", index=False
            )
            plot_scatter(
                f"spmv_sparse_x_dense_y_gpu_{start}-{end}",
                list(results["nnz_A"]),
                "nnz(A)",
                nacho=column("nacho", "dense_y"),
                cusparse=column("cusparse", "dense_y"),
            )
            plot_sparse_y(start, end, list(results["index"]),
                          [None if pd.isna(c) else c for c in results["contributions"]],
                          product_rows)

        for output in OUTPUTS:
            both = [
                (n, c)
                for n, c in zip(column("nacho", output), column("cusparse", output))
                if n is not None and c is not None
            ]
            summarize(
                f"gpu spmv_sparse_x {output.replace('_', '-')} {start}-{end}",
                [n for n, _ in both],
                "cuSPARSE",
                [c for _, c in both],
                failed,
            )

        # Sparse-y ESC: segmented sort over device-wide radix sort, per matrix, against the
        # number of contributions sorted. A matrix with no contributions sorts nothing
        # either way: it has no speedup, is counted as such rather than as missing, and is
        # left out of the figure (it has no place on the log axis).
        radix_key = ("nacho_radix", "sparse_y", "standard")
        segmented_key = ("nacho", "sparse_y", "standard")
        contributions = [None if pd.isna(c) else c for c in results["contributions"]]
        no_contributions = [c == 0 for c in contributions]
        radix_speedups, radix_correct = [], []
        for rows_, none_sorted in zip(product_rows, no_contributions):
            segmented, radix = rows_[segmented_key], rows_[radix_key]
            known = (segmented["latency_ms"] is not None and radix["latency_ms"] is not None
                     and not none_sorted)
            radix_speedups.append(segmented["latency_ms"] / radix["latency_ms"] if known else None)
            radix_correct.append(bool(segmented["correct"] and radix["correct"]))
        indices = list(results["index"])
        ids = [f"{index} {name}" for index, name in zip(indices, results["matrix"])]
        tag = f"gpu spmv_sparse_x sparse-y device-wide radix {start}-{end}"
        label = "segmented sort / device-wide radix sort"
        summarize_speedups(tag, label, radix_speedups, radix_correct, ids,
                           heading="RADIX SPEEDUP", skipped=no_contributions,
                           skipped_label="no contributions")
        summarize_crossover(tag, label, contributions, "contributions", radix_speedups,
                            radix_correct)

        # Device-wide radix sort against cuSPARSE and against the segmented sort, over the
        # matrices where both completed and both are correct; the rest are counted.
        for baseline_key, baseline_label in (
            (("cusparse", "sparse_y", "library"), "cuSPARSE"),
            (segmented_key, "Nacho segmented sort"),
        ):
            pairs, incomplete, incorrect = [], 0, []
            for index, rows_ in zip(indices, product_rows):
                radix, baseline = rows_[radix_key], rows_[baseline_key]
                if radix["latency_ms"] is None or baseline["latency_ms"] is None:
                    incomplete += 1
                elif not (radix["correct"] and baseline["correct"]):
                    incorrect.append(index)
                else:
                    pairs.append((radix["latency_ms"], baseline["latency_ms"]))
            print(f"\n  device-wide radix vs {baseline_label}: {len(pairs)} matrices compared; "
                  f"excluded {incomplete} incomplete and {len(incorrect)} incorrect")
            summarize(
                tag,
                [r for r, _ in pairs],
                baseline_label,
                [b for _, b in pairs],
                incorrect,
                nacho_label="Radix",
            )

        print(
            "  incomplete: "
            + ", ".join(
                f"{'nacho device-wide radix' if name == 'nacho_radix' else name} "
                f"{output.replace('_', '-')} "
                f"{sum(t is None for t in column(name, output))}"
                for name, output in PRODUCTS
            )
            + f", of {len(results)} products"
        )

    if occupancy:
        with summary_file(f"spmv_sparse_x_gpu_{start}-{end}_occupancy_summary.txt",
                          save=save_and_plot):
            _report_occupancy(start, end, save_and_plot, failed_occ, launch, occupancy_launch,
                              occupancy_matrices,
                              [None if pd.isna(c) else c for c in results["contributions"]])

    return failed


def _speedups_over(matrices, baseline, key):
    """(speedups, correct), one entry per matrix: the baseline row's latency over key's
    (rows are keyed (implementation, output, mode)), None if either is missing, and
    whether both results were correct."""
    speedups, correct = [], []
    for _, _, _, rows in matrices:
        base, other = rows[baseline], rows[key]
        known = base["latency_ms"] is not None and other["latency_ms"] is not None
        speedups.append(base["latency_ms"] / other["latency_ms"] if known else None)
        correct.append(bool(base["correct"] and other["correct"]))
    return speedups, correct


def _report_occupancy(start, end, save_and_plot, failed_occ, launch, occupancy_launch,
                      occupancy_matrices, contributions):
    """The occupancy experiment's figures and summaries. contributions has each matrix's
    number of ESC contributions, in the order of occupancy_matrices."""
    tag = f"gpu spmv_sparse_x occupancy {start}-{end}"
    standard = "%dx%d" % tuple(launch)
    names = {("nacho", "dense_y"): "nacho dense-y", ("nacho", "sparse_y"): "nacho sparse-y",
             ("nacho_radix", "sparse_y"): "nacho device-wide radix sparse-y"}
    print(f"\nOccupancy experiment: standard {standard}, " + ", ".join(
        f"{names[key]} occupancy %dx%d" % tuple(occupancy_launch[key])
        for key in OCCUPANCY_PRODUCTS))
    ids = [f"{index} {name}" for index, name, _, _ in occupancy_matrices]
    point_ids = [index for index, _, _, _ in occupancy_matrices]

    # Sparse y: the four nacho configurations against the number of ESC contributions,
    # with standard ESC (segmented sort, default launch) as the speedup baseline. A
    # matrix with no contributions has no place on the log axis and is counted instead.
    esc = ("nacho", "sparse_y", "standard")
    configurations = {
        "Nacho occupancy": ("nacho", "sparse_y", "occupancy"),
        "Nacho device-wide radix": ("nacho_radix", "sparse_y", "standard"),
        "Nacho device-wide radix occupancy": ("nacho_radix", "sparse_y", "occupancy"),
    }
    no_contributions = [c == 0 for c in contributions]
    over_esc = {label: _speedups_over(occupancy_matrices, esc, key)
                for label, key in configurations.items()}
    # The sparse-y figures (including the occupancy speedups over ESC) are drawn by
    # plot_sparse_y with the standard ones; dense y has its occupancy speedup here.
    if save_and_plot:
        plot_speedup(
            f"spmv_sparse_x_dense_y_occupancy_speedup_gpu_{start}-{end}",
            [nnz for _, _, nnz, _ in occupancy_matrices],
            "nnz(A)",
            "Speedup over default launch",  # T_default / T_occupancy
            {"Nacho (occupancy)": occupancy_speedups(occupancy_matrices, ("nacho", "dense_y"))},
            point_ids=point_ids,
            styles=OCCUPANCY_SPEEDUP_STYLES,
        )

    # Occupancy speedup of each product, default over occupancy latency, paired by matrix.
    for key in OCCUPANCY_PRODUCTS:
        speedups, correct = occupancy_speedups(occupancy_matrices, key)
        summarize_speedups(tag, f"{names[key]} {standard} / occupancy", speedups, correct, ids)

    # Sparse y: each configuration's speedup over standard ESC, as in the figure.
    for label, (speedups, correct) in over_esc.items():
        summarize_speedups(tag, f"ESC {standard} / {label}", speedups, correct, ids,
                           heading="SPARSE-Y SPEEDUP OVER ESC", skipped=no_contributions,
                           skipped_label="no contributions")

    # Each product at its occupancy configuration against cuSPARSE.
    for key in OCCUPANCY_PRODUCTS:
        both = [(by_key[(*key, "occupancy")]["latency_ms"],
                 by_key[("cusparse", key[1], "library")]["latency_ms"])
                for _, _, _, by_key in occupancy_matrices]
        both = [(n, b) for n, b in both if n is not None and b is not None]
        summarize(f"{tag} {names[key]}", [n for n, _ in both], "cuSPARSE",
                  [b for _, b in both], failed_occ, nacho_label="Nacho Occ")

    print(
        "  incomplete: "
        + ", ".join(
            f"{names[key]} occupancy "
            f"{sum(by_key[(*key, 'occupancy')]['latency_ms'] is None for _, _, _, by_key in occupancy_matrices)}"
            for key in OCCUPANCY_PRODUCTS
        )
        + f", of {len(occupancy_matrices)} products"
    )


def main():
    def add_arguments(parser):
        add_occupancy_argument(
            parser, "nacho ESC and device-wide radix",
            "spmv_sparse_x_occupancy_gpu_<start>-<end>.csv, the occupancy series of "
            "spmv_sparse_x_sparse_y_speedup_gpu_<start>-<end> and "
            "spmv_sparse_x_dense_y_occupancy_speedup_gpu_<start>-<end>.{npz,pdf,eps}")

    # end defaults to the whole matrix list: SpMSpV needs one matrix at a time.
    args = parse_sweep_args(__doc__.splitlines()[0], end_default=None, gpu_only=True,
                            add_arguments=add_arguments)
    benchmark_spmv_sparse_x(args.start, args.end, save_and_plot=not args.no_plot,
                            occupancy=args.occupancy)


if __name__ == "__main__":
    main()
