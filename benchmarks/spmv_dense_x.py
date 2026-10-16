"""Sparse matrix vector multiplication on CSC(A): the generated kernel against:
- cuSPARSE
- hand-written load-balanced search (LBS) kernel.

Contracts j out of a[i,j] * b[j]. This is a column-major format traversal of the
sparse matrix. Outputs to a dense vector y[i]. This is because cuSPARSE produces
a dense output, so we designed Nacho's SpMV kernel to similarly produce a dense
output vector.

Correctness is checked against a float64 reference computed from the same CSC(A)
arrays (see _reference), not against any of the float32 implementations. SpMV is a
contraction: each y[i] sums its row's products in whatever order an implementation
visits them (with atomics, not even the same order run to run), so like the spgemm
benchmark this does not expect the implementations to agree bit for bit. Unlike
spgemm, y is dense, so there is no sparsity structure to compare instead; the values
are checked with a tolerance scaled by the magnitude of the terms each y[i] sums,
sum_j |A[i,j] x[j]|. A tolerance scaled by |y[i]| fails rows where large terms cancel,
because the rounding error stays proportional to the terms while y[i] does not.

The largest matrices only fit on the device if each iteration holds no more than it needs.
CSC(A) is built on the host and moved over with int32 indices (8 bytes per nonzero),
every implementation reads those same buffers, and the reference is summed in
chunks. A matrix that still does not fit is recorded as incomplete.

    python benchmarks/spmv_dense_x.py                         # every usable matrix
    python benchmarks/spmv_dense_x.py --start 0 --end 1300    # the first 1,300
    python benchmarks/spmv_dense_x.py --start 1388            # evaluation: nnz(A) >= 10^6
    python benchmarks/spmv_dense_x.py --occupancy             # compare launch configurations

Evaluation sweeps start at --start 1388, the first matrix with nnz(A) >= 10^6 in the
nnz-sorted matrix list (324 of the 1,712 usable matrices; --start 1280, nnz >= 5 * 10^5,
keeps 432). Below that, a call takes ~10-15 us and is dominated by host-side overhead
(kernel launches, allocation, memset) rather than GPU work, so it measures the launch
path, not the kernels. Such short calls are also too brief for the single warmup call to
bring an idle GPU's clocks back up. The indices assume the current SuiteSparse
directory; if matrices are added or removed, find the first one at the nnz threshold.

With --occupancy, benchmark Nacho and LBS using both default and
CUDA occupancy-guided launch configurations.

Plots (runtime and speedup vs. nnz(A)):
    spmv_dense_x<start>-<end>                    # Nacho, cuSPARSE, LBS
    spmv_dense_x_occupancy_speedup<start>-<end>  # default / occupancy (Nacho, LBS)

Results are also saved as CSV and NPZ files.
"""
import torch

import nacho

import config
from common.compare import summarize, summarize_speedups, summary_file
from common.parser import load_csc, matrix_list
from common.plotter import OCCUPANCY_SPEEDUP_STYLES, plot_scatter, plot_speedup
from common.timing import flush_gpu_state, gpu_time, parse_sweep_args
from common.csr import as_nacho_csr, to_baseline_csr
from common.occupancy import OccupancyCSV, add_occupancy_argument, occupancy_speedups

# Products whose intermediate does not fit on the device. They are listed rather than
# detected because a product that runs out cannot release what it already allocated, so
# every later iteration would see less memory than the one before.
SKIP_INDICES = frozenset()

# A result is correct if every y[i] is within RTOL * sum_j |A[i,j] x[j]| + ATOL of the
# float64 reference. float32 rounds each operation by at most ~6e-8 of the running
# magnitude; 1e-5 leaves room for long rows summed in any order.
RTOL = 1e-5
ATOL = 1e-6

# Nonzeros the reference sums per step. Its temporaries cost ~40 bytes per nonzero, so
# summing the whole matrix at once would need several times what the matrix itself does.
REFERENCE_CHUNK = 1 << 25


def _reference(A_csr_t, x):
    """float64 (y, sum_j |A[i,j] x[j]|) computed directly from CSR(A^T) == CSC(A): every
    stored A[i,j] contributes A[i,j] * x[j] to y[i]."""
    k, m = A_csr_t.shape
    crow = A_csr_t.crow_indices()
    rows = A_csr_t.col_indices()
    values = A_csr_t.values()
    x = x.double()
    y = torch.zeros(m, dtype=torch.float64, device="cuda")
    bound = torch.zeros(m, dtype=torch.float64, device="cuda")
    for start in range(0, values.numel(), REFERENCE_CHUNK):
        end = min(start + REFERENCE_CHUNK, values.numel())
        position = torch.arange(start, end, dtype=crow.dtype, device="cuda")
        column = torch.searchsorted(crow, position, right=True) - 1
        terms = values[start:end].double() * x[column]
        row = rows[start:end].long()
        y.index_add_(0, row, terms)
        bound.index_add_(0, row, terms.abs())
    return y, bound


def dense_correct(label, result, reference):
    """Whether a dense result is within tolerance of the reference everywhere; if not,
    print the entry furthest outside it."""
    y_ref, bound = reference
    tolerance = RTOL * bound + ATOL
    excess = (result.double() - y_ref).abs() - tolerance
    if bool((excess <= 0).all()):
        return True
    index = excess.argmax().item()
    print(
        f"  {label} max error at {index}: "
        f"result={result[index]}  "
        f"ref={y_ref[index]}  "
        f"tolerance={tolerance[index]}"
    )
    return False


def dense_vector(length, device="cuda"):
    """Create a dense float32 vector, drawn from config.SEED so every run uses the same x."""
    torch.manual_seed(config.SEED)
    return torch.randn(length, dtype=torch.float32, device=device)


def _time_product(label, run):
    """(result, milliseconds), or (None, None) if the product could not be computed."""
    try:
        return gpu_time(run)
    except (RuntimeError, MemoryError) as error:
        print(f"  {label:<9} did not complete: {error}")
        return None, None


def _measure_pair(A_csr_t, x_torch, launch, occupancy=None):
    """Time nacho, cuSPARSE and LBS on one product and check each against the
    reference. With occupancy ({"nacho": launch, "lbs": launch}), also time nacho and LBS
    at those occupancy-guided launch configurations.

    Returns (nacho_ms, cusparse_ms, lbs_ms, correct, rows): correct covers the standard
    three, and rows has one entry per implementation and launch mode timed."""

    # ------------------------------------------------------------------
    # Matrix/vector representations for Nacho and cuSPARSE
    # ------------------------------------------------------------------

    # cuSPARSE: baseline representation of CSC(A). A_csr_t already has int32 indices,
    # so this rewraps its buffers rather than copying them.
    A_cusparse = to_baseline_csr(A_csr_t, "cuda")

    # Nacho: the same CSC(A) buffers.
    A_nacho = as_nacho_csr(A_cusparse)

    # Nacho: Convert torch dense vector to nacho DenseVector_gpu
    x_nacho = nacho.to_dense_vector(x_torch, "cuda")

    # ------------------------------------------------------------------
    # Nacho
    # ------------------------------------------------------------------

    result_nacho, nacho_ms = _time_product(
        "nacho", lambda: nacho.gpu_spmv_dense_x_f32(A_nacho, x_nacho, *launch)
    )

    # Extract Nacho output values as a PyTorch (m,) tensor
    if result_nacho is not None:
        result_nacho = result_nacho.values

    # ------------------------------------------------------------------
    # cuSPARSE
    # ------------------------------------------------------------------

    # output as a (m,) tensor
    result_cusparse, cusparse_ms = _time_product(
        "cusparse",
        lambda: nacho.gpu_spmv_dense_x_cusparse_f32(
            A_cusparse,
            x_torch,
        ),
    )

    # ------------------------------------------------------------------
    # LBS
    # ------------------------------------------------------------------

    # Same CSC(A) operands as cuSPARSE, on nacho's grid; output as a (m,) tensor
    result_lbs, lbs_ms = _time_product(
        "lbs",
        lambda: nacho.gpu_spmv_dense_x_lbs_f32(A_cusparse, x_torch, *launch),
    )

    # ------------------------------------------------------------------
    # Occupancy-guided launch configurations
    # ------------------------------------------------------------------

    result_nacho_occ = result_lbs_occ = nacho_occ_ms = lbs_occ_ms = None
    if occupancy is not None:
        result_nacho_occ, nacho_occ_ms = _time_product(
            "nacho occ",
            lambda: nacho.gpu_spmv_dense_x_f32(A_nacho, x_nacho, *occupancy["nacho"]),
        )
        if result_nacho_occ is not None:
            result_nacho_occ = result_nacho_occ.values
        result_lbs_occ, lbs_occ_ms = _time_product(
            "lbs occ",
            lambda: nacho.gpu_spmv_dense_x_lbs_f32(A_cusparse, x_torch, *occupancy["lbs"]),
        )

    # ------------------------------------------------------------------
    # Correctness
    # ------------------------------------------------------------------

    reference = _reference(A_csr_t, x_torch)
    correct = True
    verdicts = {}

    # Nacho vs reference
    if result_nacho is not None:
        nacho_correct = dense_correct("nacho", result_nacho, reference)
        print(f"  nacho     {nacho_ms:.4f} ms   correct={nacho_correct}")
        correct &= nacho_correct
        verdicts["nacho"] = nacho_correct

    # cuSPARSE vs reference
    if result_cusparse is not None:
        cusparse_correct = dense_correct("cusparse", result_cusparse, reference)
        if result_nacho is not None:
            print(
                f"  cusparse  {cusparse_ms:.4f} ms   speedup={cusparse_ms/nacho_ms:.3f}x"
            )
        correct &= cusparse_correct
        verdicts["cusparse"] = cusparse_correct

    # LBS vs reference
    if result_lbs is not None:
        lbs_correct = dense_correct("lbs", result_lbs, reference)
        if result_nacho is not None:
            print(f"  lbs       {lbs_ms:.4f} ms   speedup={lbs_ms/nacho_ms:.3f}x")
        correct &= lbs_correct
        verdicts["lbs"] = lbs_correct

    # An implementation that did not complete has not passed.
    correct &= all(r is not None for r in (result_nacho, result_cusparse, result_lbs))

    # Occupancy runs vs reference. These are reported separately and do not affect the
    # standard run's correctness.
    if result_nacho_occ is not None:
        verdicts["nacho occ"] = dense_correct("nacho occ", result_nacho_occ, reference)
        print(f"  nacho occ {nacho_occ_ms:.4f} ms   correct={verdicts['nacho occ']}   "
              "launch=%dx%d" % tuple(occupancy["nacho"]))
    if result_lbs_occ is not None:
        verdicts["lbs occ"] = dense_correct("lbs occ", result_lbs_occ, reference)
        print(f"  lbs occ   {lbs_occ_ms:.4f} ms   correct={verdicts['lbs occ']}   "
              "launch=%dx%d" % tuple(occupancy["lbs"]))

    # One row per implementation and launch mode, for the occupancy experiment's CSV.
    timed = [
        ("nacho", "standard", launch, nacho_ms, "nacho"),
        ("cusparse", "library", (None, None), cusparse_ms, "cusparse"),
        ("lbs", "standard", launch, lbs_ms, "lbs"),
    ]
    if occupancy is not None:
        timed += [
            ("nacho", "occupancy", occupancy["nacho"], nacho_occ_ms, "nacho occ"),
            ("lbs", "occupancy", occupancy["lbs"], lbs_occ_ms, "lbs occ"),
        ]
    rows = [
        {
            "implementation": implementation,
            "launch_mode": mode,
            "num_blocks": blocks,
            "threads_per_block": threads,
            "latency_ms": ms,
            # A product that did not complete has not passed.
            "correct": verdicts.get(key, False),
        }
        for implementation, mode, (blocks, threads), ms, key in timed
    ]

    del (
        A_nacho,
        A_cusparse,
        x_nacho,
        reference,
        result_cusparse,
        result_lbs,
        result_nacho,
        result_nacho_occ,
        result_lbs_occ,
    )
    # flush_gpu_state()
    return (nacho_ms, cusparse_ms, lbs_ms, correct, rows)


def _run(name, launch, occupancy=None):
    """(nnz, nacho_ms, cusparse_ms, lbs_ms, correct, rows) for one matrix."""
    A_csr_t = load_csc(name)
    x = dense_vector(A_csr_t.shape[0], device="cuda")
    return (A_csr_t._nnz(), *_measure_pair(A_csr_t, x, launch, occupancy))


def occupancy_launches():
    """The occupancy-guided (num_blocks, threads_per_block) of nacho and LBS on this
    device, from the CUDA occupancy API. They depend only on the kernels and the device,
    not on the matrix."""
    return {
        "nacho": nacho.gpu_spmv_dense_x_f32_launch_config(),
        "lbs": nacho.gpu_spmv_dense_x_lbs_launch_config(),
    }


OCCUPANCY_CSV_FIELDS = ["index", "matrix", "nnz", "implementation", "launch_mode",
                        "num_blocks", "threads_per_block", "latency_ms", "correct"]


def benchmark_spmv(start, end, save_and_plot=True, occupancy=False):
    """Nacho vs cuSPARSE and LBS on a sweep of sparse matrices. Returns the indices
    of the matrices that failed or did not complete.

    With occupancy, nacho and LBS are also run at their occupancy-guided launch
    configurations, which adds the speedup figure and a CSV of one row per matrix,
    implementation and launch mode (see the module docstring)."""

    # The fixed grid, passed explicitly: launch_args() now passes nothing by default, and
    # this script's standard launch is the one --occupancy compares against.
    launch = (config.NUM_BLOCKS, config.THREADS_PER_BLOCK)
    occupancy_launch = occupancy_launches() if occupancy else None
    if occupancy_launch is not None:
        print("standard launch: %dx%d" % tuple(launch))
        for implementation, config_ in occupancy_launch.items():
            print(f"{implementation} occupancy launch: %dx%d" % tuple(config_))

    df = matrix_list()
    if end is None:
        end = len(df)

    (
        nnz_totals,
        nacho_runtimes,
        cusparse_runtimes,
        lbs_runtimes,
        nacho_occ_runtimes,
        lbs_occ_runtimes,
        failed,
        failed_occ,
    ) = ([], [], [], [], [], [], [], [])
    # Per matrix with --occupancy: (index, name, nnz, {(implementation, mode): row}), so
    # the default and occupancy timings of the same matrix are compared directly.
    occupancy_matrices = []

    occupancy_csv = OccupancyCSV(f"spmv_dense_x_occupancy{start}-{end}.csv",
                                 OCCUPANCY_CSV_FIELDS, save=occupancy and save_and_plot)

    def record(nnz, nacho_ms, cusparse_ms, lbs_ms, correct, index, rows, name):
        nnz_totals.append(nnz)
        nacho_runtimes.append(nacho_ms)
        cusparse_runtimes.append(cusparse_ms)
        lbs_runtimes.append(lbs_ms)
        if not correct:
            print(f"  FAILED at {index}")
            failed.append(index)
        if not occupancy:
            return
        by_key = {(row["implementation"], row["launch_mode"]): row for row in rows}
        occupancy_matrices.append((index, name, nnz, by_key))
        nacho_occ = by_key.get(("nacho", "occupancy"), {})
        lbs_occ = by_key.get(("lbs", "occupancy"), {})
        nacho_occ_runtimes.append(nacho_occ.get("latency_ms"))
        lbs_occ_runtimes.append(lbs_occ.get("latency_ms"))
        if not (nacho_occ.get("correct") and lbs_occ.get("correct")):
            print(f"  OCCUPANCY FAILED at {index}")
            failed_occ.append(index)
        occupancy_csv.write(index, name, nnz, rows)

    def incomplete_rows():
        """The rows of a matrix that did not fit: every product incomplete."""
        modes = [("nacho", "standard", launch), ("cusparse", "library", (None, None)),
                 ("lbs", "standard", launch)]
        if occupancy:
            modes += [("nacho", "occupancy", occupancy_launch["nacho"]),
                      ("lbs", "occupancy", occupancy_launch["lbs"])]
        return [{"implementation": implementation, "launch_mode": mode,
                 "num_blocks": blocks, "threads_per_block": threads,
                 "latency_ms": None, "correct": False}
                for implementation, mode, (blocks, threads) in modes]

    try:
        for i in range(start, end):
            print(f"\nIteration {i}")
            if i in SKIP_INDICES:
                print("  skipped, intermediate does not fit on the device")
                continue

            flush_gpu_state()

            name, nnz = df.iloc[i]["name"], int(df.iloc[i]["nnz"])
            print(f"  {name}  nnz={nnz:,}")

            # A matrix that does not fit is recorded as incomplete rather than ending the
            # sweep. Everything it allocated went through torch and lives in _run's frame,
            # so it is released once the exception is handled.
            try:
                nnz, nacho_ms, cusparse_ms, lbs_ms, correct, rows = _run(
                    name, launch, occupancy_launch)
            except (torch.OutOfMemoryError, MemoryError) as error:
                print(f"  did not fit: {str(error).splitlines()[0]}")
                nacho_ms = cusparse_ms = lbs_ms = None
                correct = False
                rows = incomplete_rows()

            record(nnz, nacho_ms, cusparse_ms, lbs_ms, correct, i, rows, name)
    finally:
        occupancy_csv.close()

    # The summaries are printed and also saved: the standard ones to one file and, with
    # --occupancy, the occupancy experiment's to another.
    with summary_file(f"spmv_dense_x{start}-{end}_summary.txt", save=save_and_plot):
        # Plotting and summarizing results
        if save_and_plot:
            plot_scatter(
                f"spmv_dense_x{start}-{end}",
                nnz_totals,
                "nnz(A)",
                nacho=nacho_runtimes,
                cusparse=cusparse_runtimes,
                lbs=lbs_runtimes,
            )

        # Nacho vs cuSPARSE
        both = [
            (n, c)
            for n, c in zip(nacho_runtimes, cusparse_runtimes)
            if n is not None and c is not None
        ]
        summarize(
            f"gpu spmv {start}-{end}",
            [n for n, _ in both],
            "cuSPARSE",
            [c for _, c in both],
            failed,
        )

        # Nacho vs LBS
        both = [
            (n, c)
            for n, c in zip(nacho_runtimes, lbs_runtimes)
            if n is not None and c is not None
        ]
        summarize(
            f"gpu spmv {start}-{end}",
            [n for n, _ in both],
            "LBS",
            [c for _, c in both],
            failed,
        )

        print(
            f"  incomplete: nacho {sum(t is None for t in nacho_runtimes)}, "
            f"cuSPARSE {sum(t is None for t in cusparse_runtimes)}, "
            f"LBS {sum(t is None for t in lbs_runtimes)}, "
            f"of {len(nnz_totals)} products"
        )

    if occupancy:
        with summary_file(f"spmv_dense_x{start}-{end}_occupancy_summary.txt",
                          save=save_and_plot):
            _report_occupancy(start, end, save_and_plot, nnz_totals, nacho_runtimes,
                              cusparse_runtimes, lbs_runtimes, nacho_occ_runtimes,
                              lbs_occ_runtimes, failed_occ, launch, occupancy_launch,
                              occupancy_matrices)

    return failed


def _report_occupancy(start, end, save_and_plot, nnz_totals, nacho_runtimes,
                      cusparse_runtimes, lbs_runtimes, nacho_occ_runtimes,
                      lbs_occ_runtimes, failed_occ, launch, occupancy_launch,
                      occupancy_matrices):
    """The occupancy experiment's speedup figure and its summaries."""
    tag = f"gpu spmv occupancy {start}-{end}"
    standard = "%dx%d" % tuple(launch)
    print(f"\nOccupancy experiment: standard {standard}, "
          "nacho occupancy %dx%d, " % tuple(occupancy_launch["nacho"]) +
          "LBS occupancy %dx%d" % tuple(occupancy_launch["lbs"]))

    if save_and_plot:
        plot_speedup(
            f"spmv_dense_x_occupancy_speedup{start}-{end}",
            [nnz for _, _, nnz, _ in occupancy_matrices],
            "nnz(A)",
            "Speedup over default launch",  # T_default / T_occupancy
            {"Nacho (occupancy)": occupancy_speedups(occupancy_matrices, ("nacho",)),
             "LBS (occupancy)": occupancy_speedups(occupancy_matrices, ("lbs",))},
            point_ids=[index for index, _, _, _ in occupancy_matrices],
            styles=OCCUPANCY_SPEEDUP_STYLES,
        )

    # Occupancy speedup, default over occupancy latency, paired by matrix.
    ids = [f"{index} {name}" for index, name, _, _ in occupancy_matrices]
    for implementation, label in (("nacho", "Nacho"), ("lbs", "LBS")):
        speedups, correct = occupancy_speedups(occupancy_matrices, (implementation,))
        summarize_speedups(tag, f"{label} {standard} / occupancy", speedups, correct, ids)

    # (label, its runtimes, baseline label, baseline runtimes): the first is timed
    # against the second.
    comparisons = [
        ("Nacho Occ", nacho_occ_runtimes, "cuSPARSE", cusparse_runtimes),
        ("Nacho Occ", nacho_occ_runtimes, "LBS Occ", lbs_occ_runtimes),
    ]
    for label, runtimes, baseline_label, baseline in comparisons:
        both = [(n, b) for n, b in zip(runtimes, baseline) if n is not None and b is not None]
        summarize(tag, [n for n, _ in both], baseline_label, [b for _, b in both],
                  failed_occ, nacho_label=label)

    print(
        f"  incomplete: nacho occupancy {sum(t is None for t in nacho_occ_runtimes)}, "
        f"LBS occupancy {sum(t is None for t in lbs_occ_runtimes)}, "
        f"of {len(nnz_totals)} products"
    )


def main():
    def add_arguments(parser):
        add_occupancy_argument(
            parser, "nacho and LBS",
            "spmv_dense_x_occupancy<start>-<end>.csv and "
            "spmv_dense_x_occupancy_speedup<start>-<end>.{npz,pdf,eps}")

    args = parse_sweep_args(__doc__.splitlines()[0], end_default=None, gpu_only=True,
                            add_arguments=add_arguments)
    benchmark_spmv(args.start, args.end, save_and_plot=not args.no_plot,
                   occupancy=args.occupancy)


if __name__ == "__main__":
    main()
