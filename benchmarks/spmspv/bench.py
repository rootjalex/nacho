"""Benchmark CSC SpMSpV (y = Ax) with sparse x and sparse y.

Compares Nacho, cuSPARSE and hand-written reduction techniques on reproducible
SuiteSparse and synthetic workloads.

Each implementation is validated against a float64 reference before timing.
Results can be appended to a CSV file (--csv).

Examples:
    python benchmarks/spmspv/bench.py --start 1388
    python benchmarks/spmspv/bench.py --matrix cant --density 1%,50%
    python benchmarks/spmspv/bench.py --synthetic 1000000,100000,32

Use --help for all options.
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # benchmarks/: config, common

import torch

import nacho

from common.parser import matrix_list, parse_matrix
from common.timing import flush_gpu_state, gpu_time
import reference
import workloads

IMPLEMENTATIONS = ("nacho", "cusparse", "esc", "hash_esc_one_pass", "hash_esc_two_pass",
                   "hash_dense", "dense", "esc_full_bits")  # --impl's default: all of them
HANDWRITTEN = ("esc", "hash_esc_one_pass", "hash_esc_two_pass", "hash_dense", "dense",
               "esc_full_bits")

# The radix sort's end_bit for an output dimension m, from the entry point's own computation.
RADIX_END_BIT = {"esc": nacho.spmspv_sparse_y_esc_end_bit,
                 "esc_full_bits": nacho.spmspv_sparse_y_esc_full_bits_end_bit}


def prepare(name, A, x_indices, x_values):
    """Build the operands once; return call(), one entry-point call returning (y_indices int32,
    y_values float32) CUDA tensors. A is CSR(A^T) == CSC(A) on the GPU, shape (n, m)."""
    xi = torch.as_tensor(x_indices).to(dtype=torch.int32, device="cuda").contiguous()
    xv = torch.as_tensor(x_values).to(dtype=torch.float32, device="cuda").contiguous()
    n, m = A.shape
    if name == "nacho":
        a = nacho.to_csr(A, device="cuda")
        x = nacho.to_sparse_vector(xi, xv, n)

        def call():
            y = nacho.gpu_spmspv_sparse_y_f32(a, x)
            return y.dim_i_indices, y.values
        return call

    if name == "cusparse":
        entry = nacho.gpu_spmspv_sparse_y_cusparse_f32
    elif name in HANDWRITTEN:
        entry = getattr(nacho, f"gpu_spmspv_sparse_y_{name}_f32")
    else:
        raise ValueError(f"unknown implementation {name!r}; choose from {IMPLEMENTATIONS}")
    a = nacho.BaselineCSR_gpu(A.crow_indices().to(torch.int32), A.col_indices().to(torch.int32),
                              A.values().to(torch.float32), torch.tensor([n, m], dtype=torch.int32))
    return lambda: entry(a, xi, xv)


def suitesparse_csc(name):
    """A SuiteSparse matrix as CSR(A^T) == CSC(A) on the GPU (int32 indices), and its info.
    Built on the CPU so only the final arrays reach the GPU."""
    name = name if name.endswith(".mtx") else name + ".mtx"  # the matrix list's form
    A = parse_matrix(name, return_coo=True, device="cpu")
    m, n = A.shape
    At = A.t().coalesce().to_sparse_csr()
    csc = torch.sparse_csr_tensor(At.crow_indices().to(torch.int32).cuda(),
                                  At.col_indices().to(torch.int32).cuda(),
                                  At.values().cuda(), (n, m), check_invariants=False)
    return csc, {"matrix": Path(name).stem, "m": m, "n": n, "nnz_a": At.values().numel()}


def run_one(name, A, x_indices, x_values, expected):
    """(status, ms): ok, wrong or error: <message>; ms only when ok."""
    try:
        call = prepare(name, A, x_indices, x_values)
        y_indices, y_values = call()
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001 - reported, the run goes on
        return f"error: {e}", None
    if not reference.check_sparse(name, y_indices, y_values, expected):
        return "wrong", None
    del y_indices, y_values
    flush_gpu_state()
    return "ok", gpu_time(call)[1]


def matrices(args):
    if args.synthetic:
        m, n, col_nnz = (int(v) for v in args.synthetic.split(","))
        for rows in args.rows.split(","):
            yield workloads.synthetic_csc(m, n, col_nnz, rows=rows, alpha=args.rows_alpha,
                                          seed=args.seed)
        return
    names = args.matrix.split(",") if args.matrix else matrix_list()["name"].iloc[args.start:args.end]
    for name in names:
        yield suitesparse_csc(name)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=int, default=0, help="first index into the matrix list")
    p.add_argument("--end", type=int, default=None, help="one past the last index (default: all)")
    p.add_argument("--matrix", help="comma-separated SuiteSparse names, instead of --start/--end")
    p.add_argument("--synthetic", help="M,N,COL_NNZ of a synthetic matrix, instead of SuiteSparse")
    p.add_argument("--rows", default="uniform", help="synthetic A: comma-separated row distributions")
    p.add_argument("--rows-alpha", type=float, default=workloads.ZIPF_ALPHA)
    p.add_argument("--seed", type=int, default=workloads.SEED, help="synthetic A seed")
    p.add_argument("--density", default="1%",
                   help="comma-separated x densities from " + str(list(workloads.DENSITY_BY_LABEL)).replace("%", "%%"))  # argparse formats help with %
    p.add_argument("--x", default="uniform", help="comma-separated x column distributions")
    p.add_argument("--x-alpha", type=float, default=workloads.ZIPF_ALPHA)
    p.add_argument("--impl", default=",".join(IMPLEMENTATIONS), help="comma-separated implementations")
    p.add_argument("--csv", type=Path, help="append one row per (workload, implementation)")
    args = p.parse_args()

    names = args.impl.split(",")
    unknown = set(names) - set(IMPLEMENTATIONS)
    if unknown:
        sys.exit(f"unknown implementation(s) {sorted(unknown)}; choose from {IMPLEMENTATIONS}")
    revision = subprocess.run(["git", "-C", str(Path(__file__).parent), "describe", "--always", "--dirty"],
                              capture_output=True, text=True).stdout.strip() or "unknown"
    context = {"gpu": torch.cuda.get_device_name(), "revision": revision}

    rows = []
    print(f"{'workload':58} {'W':>10} {'nnz_y':>9}  " + "  ".join(f"{n:>16}" for n in names))
    for A, a_info in matrices(args):
        for density in args.density.split(","):
            for distribution in args.x.split(","):
                x_indices, x_values, x_info = workloads.generate_x(a_info["n"], density, distribution,
                                                                   alpha=args.x_alpha)
                expected = reference.reference(A, torch.from_numpy(x_indices).cuda(),
                                               torch.from_numpy(x_values).cuda())
                W, nnz_y = expected[3], int(expected[2].numel())
                results = {name: run_one(name, A, x_indices, x_values, expected) for name in names}
                base = results.get("nacho", (None, None))[1]
                cells = []
                for name in names:
                    status, ms = results[name]
                    speedup = base / ms if base and ms else None
                    cells.append(f"{status.split(':')[0]:>16}" if ms is None else
                                 f"{ms:8.3f}" + (f" ({speedup:4.2f}x)" if speedup else " " * 8))
                    rows.append({**context, **a_info, **x_info, "W": W, "nnz_y": nnz_y, "impl": name,
                                 "status": status, "ms": ms, "speedup_over_nacho": speedup})
                label = f"{a_info['matrix']} x={density} {distribution}"
                print(f"{label:58} {W:>10} {nnz_y:>9}  " + "  ".join(cells), flush=True)
                del expected
        del A
        flush_gpu_state()

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(k for row in rows for k in row))
        new = not args.csv.exists() or args.csv.stat().st_size == 0
        if not new:  # keep the existing header; columns it lacks are dropped
            with open(args.csv, newline="") as f:
                fields = next(csv.reader(f))
        with open(args.csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerows(rows)
        print(f"appended {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
