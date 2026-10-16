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

Evaluation sweeps start at --start 1388, the first matrix with nnz(A) >= 10^6 in the
nnz-sorted matrix list (324 of the 1,712 usable matrices; --start 1280, nnz >= 5 * 10^5,
keeps 432). Below that, a call takes ~10-15 us and is dominated by host-side overhead
(kernel launches, allocation, memset) rather than GPU work, so it measures the launch
path, not the kernels. Such short calls are also too brief for the single warmup call to
bring an idle GPU's clocks back up. The indices assume the current SuiteSparse
directory; if matrices are added or removed, find the first one at the nnz threshold.

Every GPU kernel, Nacho's and LBS, runs at its own occupancy-guided launch configuration:
the grid and block size its launch_config() reports from cudaOccupancyMaxPotentialBlockSize
on the current GPU. Setting both NACHO_NUM_BLOCKS and NACHO_THREADS_PER_BLOCK forces that
fixed grid on all of them instead, e.g. to compare against a fixed 256x256:

    NACHO_NUM_BLOCKS=256 NACHO_THREADS_PER_BLOCK=256 python benchmarks/spmv_dense_x.py

Plots (runtime vs. nnz(A)):
    spmv_dense_x<start>-<end>                    # Nacho, cuSPARSE, LBS

Results are also saved as NPZ files, and the summaries as
spmv_dense_x<start>-<end>_summary.txt.
"""

import torch

import nacho

import config
from common.compare import summarize, summary_file
from common.parser import load_csc, matrix_list
from common.plotter import plot_scatter
from common.timing import flush_gpu_state, gpu_launch, gpu_time, parse_sweep_args
from common.csr import as_nacho_csr, to_baseline_csr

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


def _measure_pair(A_csr_t, x_torch, launch):
    """Time nacho, cuSPARSE and LBS on one product and check each against the
    reference."""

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
        "nacho", lambda: nacho.gpu_spmv_dense_x_f32(A_nacho, x_nacho, *launch["nacho"])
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

    # Same CSC(A) operands as cuSPARSE, at LBS's own launch configuration; output as a
    # (m,) tensor
    result_lbs, lbs_ms = _time_product(
        "lbs",
        lambda: nacho.gpu_spmv_dense_x_lbs_f32(A_cusparse, x_torch, *launch["lbs"]),
    )

    # ------------------------------------------------------------------
    # Correctness
    # ------------------------------------------------------------------

    reference = _reference(A_csr_t, x_torch)
    correct = True

    # Nacho vs reference
    if result_nacho is not None:
        nacho_correct = dense_correct("nacho", result_nacho, reference)
        print(f"  nacho     {nacho_ms:.4f} ms   correct={nacho_correct}")
        correct &= nacho_correct

    # cuSPARSE vs reference
    if result_cusparse is not None:
        cusparse_correct = dense_correct("cusparse", result_cusparse, reference)
        if result_nacho is not None:
            print(
                f"  cusparse  {cusparse_ms:.4f} ms   speedup={cusparse_ms/nacho_ms:.3f}x"
            )
        correct &= cusparse_correct

    # LBS vs reference
    if result_lbs is not None:
        lbs_correct = dense_correct("lbs", result_lbs, reference)
        if result_nacho is not None:
            print(f"  lbs       {lbs_ms:.4f} ms   speedup={lbs_ms/nacho_ms:.3f}x")
        correct &= lbs_correct

    # An implementation that did not complete has not passed.
    correct &= all(r is not None for r in (result_nacho, result_cusparse, result_lbs))

    del (
        A_nacho,
        A_cusparse,
        x_nacho,
        reference,
        result_cusparse,
        result_lbs,
        result_nacho,
    )
    # flush_gpu_state()
    return (nacho_ms, cusparse_ms, lbs_ms, correct)


def _run(name, launch):
    """(nnz, nacho_ms, cusparse_ms, lbs_ms, correct) for one matrix."""
    A_csr_t = load_csc(name)
    x = dense_vector(A_csr_t.shape[0], device="cuda")
    return (A_csr_t._nnz(), *_measure_pair(A_csr_t, x, launch))


def benchmark_spmv(start, end, save_and_plot=True):
    """Nacho vs cuSPARSE and LBS on a sweep of sparse matrices. Returns the indices
    of the matrices that failed or did not complete."""

    # (num_blocks, threads_per_block) of each GPU kernel: its occupancy-guided configuration,
    # or the fixed grid NACHO_NUM_BLOCKS x NACHO_THREADS_PER_BLOCK if both are set.
    launch = {
        "nacho": gpu_launch(nacho.gpu_spmv_dense_x_f32_launch_config),
        "lbs": gpu_launch(nacho.gpu_spmv_dense_x_lbs_launch_config),
    }
    launch_line = "launch: " + ", ".join(f"{name} %dx%d" % tuple(grid) for name, grid in launch.items())
    print(launch_line)
    df = matrix_list()
    if end is None:
        end = len(df)

    (
        nnz_totals,
        nacho_runtimes,
        cusparse_runtimes,
        lbs_runtimes,
        failed,
    ) = ([], [], [], [], [])

    def record(nnz, nacho_ms, cusparse_ms, lbs_ms, correct, index):
        nnz_totals.append(nnz)
        nacho_runtimes.append(nacho_ms)
        cusparse_runtimes.append(cusparse_ms)
        lbs_runtimes.append(lbs_ms)
        if not correct:
            print(f"  FAILED at {index}")
            failed.append(index)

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
            nnz, nacho_ms, cusparse_ms, lbs_ms, correct = _run(name, launch)
        except (torch.OutOfMemoryError, MemoryError) as error:
            print(f"  did not fit: {str(error).splitlines()[0]}")
            nacho_ms = cusparse_ms = lbs_ms = None
            correct = False

        record(nnz, nacho_ms, cusparse_ms, lbs_ms, correct, i)

    # The summaries are printed and also saved to the summary file.
    with summary_file(f"spmv_dense_x{start}-{end}_summary.txt", save=save_and_plot):
        print(launch_line)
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

    return failed


def main():
    args = parse_sweep_args(__doc__.splitlines()[0], end_default=None, gpu_only=True)
    benchmark_spmv(args.start, args.end, save_and_plot=not args.no_plot)


if __name__ == "__main__":
    main()
