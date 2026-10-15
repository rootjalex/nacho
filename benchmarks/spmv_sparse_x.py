"""Sparse matrix sparse vector multiplication: the generated kernels against cuSPARSE.

Contracts j out of a[i,j] * b[j], where b (x) is a sparse vector. This is a
column-major format traversal of the sparse matrix, restricted to the columns
that x selects. Every implementation is timed twice, once per output format:

- dense y:  y[i] stored for every row, as cuSPARSE's SpMV would produce.
- sparse y: only the rows some selected column stores, as sorted unique
  indices and their values. Nacho accumulates contributions to the same row
  with its scatter reduction (expand-sort-contract).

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
"""

import pandas as pd
import torch

import nacho

import config
from common.compare import summarize
from common.parser import load_csc, matrix_list
from common.plotter import plot_scatter
from common.timing import flush_gpu_state, gpu_time, launch_args, parse_sweep_args
from common.csr import as_nacho_csr, to_baseline_csr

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

IMPLEMENTATIONS = ("nacho", "cusparse")
OUTPUTS = ("dense_y", "sparse_y")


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


def _measure_pair(A_csr_t, x_indices, x_values, launch):
    """Time every implementation, with dense and sparse y, on one product and check
    each against the reference. Returns (stats, {(implementation, output): ms},
    correct)."""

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
        ("cusparse", "dense_y"): lambda r: r,
        ("cusparse", "sparse_y"): lambda r: r,
    }

    runtimes = {}
    correct = True
    for key, run in products.items():
        label = f"{key[0]} {key[1].replace('_', '-')}"
        result, ms = _time_product(label, run)
        runtimes[key] = ms
        if result is None:
            correct = False  # an implementation that did not complete has not passed
            continue
        result = as_output[key](result)
        if key[1] == "dense_y":
            ok = _check_dense(label, result, reference)
        else:
            ok = _check_sparse(label, *result, reference)
        correct &= ok
        del result

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    def fmt(ms):
        return "      -" if ms is None else f"{ms:7.4f}"

    print("                  dense-y ms  sparse-y ms  dense-y - sparse-y")
    for name in IMPLEMENTATIONS:
        dense_ms, sparse_ms = runtimes[(name, "dense_y")], runtimes[(name, "sparse_y")]
        delta = (
            "      -"
            if dense_ms is None or sparse_ms is None
            else f"{dense_ms - sparse_ms:+7.4f}"
        )
        print(f"  {name:<14} {fmt(dense_ms)}     {fmt(sparse_ms)}      {delta}")
    print(f"  correct={correct}")

    del (
        A_nacho,
        A_cusparse,
        x_nacho,
        reference,
    )
    # flush_gpu_state()
    return stats, runtimes, correct


def _run(name, launch):
    """(stats, runtimes, correct) for one matrix."""
    A_csr_t = load_csc(name)
    x_indices, x_values = sparse_vector(A_csr_t.shape[0], device="cuda")
    return _measure_pair(A_csr_t, x_indices, x_values, launch)


def benchmark_spmv_sparse_x(start, end, save_and_plot=True):
    """Nacho vs cuSPARSE, with dense and sparse y, on a sweep of sparse
    matrices. Returns the indices of the products that failed."""

    launch = launch_args("cuda")
    df = matrix_list()
    if end is None:
        end = len(df)

    rows, failed = [], []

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
            stats, runtimes, correct = _run(name, launch)
        except (torch.OutOfMemoryError, MemoryError) as error:
            print(f"  did not fit: {str(error).splitlines()[0]}")
            stats = {
                "nnz_A": int(df.iloc[i]["nnz"]),
                "nnz_x": None,
                "contributions": None,
                "nnz_y": None,
            }
            runtimes = {
                (name_, output): None for name_ in IMPLEMENTATIONS for output in OUTPUTS
            }
            correct = False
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

        # flush_gpu_state()

    results = pd.DataFrame(rows)

    def column(name, output):
        return [None if pd.isna(t) else t for t in results[f"{name}_{output}_ms"]]

    # Plotting and summarizing results
    if save_and_plot:
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        results.to_csv(
            config.RESULTS_DIR / f"spmv_sparse_x_gpu_{start}-{end}.csv", index=False
        )
        for output in OUTPUTS:
            plot_scatter(
                f"spmv_sparse_x_{output}_gpu_{start}-{end}",
                list(results["nnz_A"]),
                "nnz(A)",
                nacho=column("nacho", output),
                cusparse=column("cusparse", output),
            )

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

    print(
        "  incomplete: "
        + ", ".join(
            f"{name} {output.replace('_', '-')} "
            f"{sum(t is None for t in column(name, output))}"
            for name in IMPLEMENTATIONS
            for output in OUTPUTS
        )
        + f", of {len(results)} products"
    )

    return failed


def main():
    # end defaults to the whole matrix list: SpMSpV needs one matrix at a time.
    args = parse_sweep_args(__doc__.splitlines()[0], end_default=None, gpu_only=True)
    benchmark_spmv_sparse_x(args.start, args.end, save_and_plot=not args.no_plot)


if __name__ == "__main__":
    main()
