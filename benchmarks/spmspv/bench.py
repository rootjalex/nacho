"""Benchmark CSC SpMSpV (y = Ax) with sparse x and sparse y.

Compares Nacho, cuSPARSE and hand-written reduction techniques on reproducible
SuiteSparse and synthetic workloads.

Each implementation is validated against a float64 reference before timing.
Results and experiment metadata are saved to a timestamped directory, followed
by figure and statistics generation.

Examples:
    python benchmarks/spmspv/bench.py --min-nnz 1000000
    python benchmarks/spmspv/bench.py --dev --impl nacho,dense
    python benchmarks/spmspv/bench.py --matrix cant --density 1%,50%
    python benchmarks/spmspv/bench.py --synthetic 1000000,100000,32

Use --help for all options and --profile for GPU profiling.
"""

import argparse
import csv
import datetime
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # benchmarks/: config, common

import torch

import nacho

import numpy as np

from common.parser import matrix_list, parse_matrix
import config
from common import timing
from common.timing import flush_gpu_state, gpu_time
import assumptions
import reference
import workloads
from results import RESULTS_ROOT

IMPLEMENTATIONS = ("nacho", "cusparse", "esc", "hash_esc_one_pass", "hash_esc_two_pass",
                   "hash_dense", "dense", "esc_full_bits")  # --impl's default: all of them
HANDWRITTEN = ("esc", "hash_esc_one_pass", "hash_esc_two_pass", "hash_dense", "dense",
               "esc_full_bits")

# The radix sort's end_bit for an output dimension m, from the entry point's own computation.
RADIX_END_BIT = {"esc": nacho.spmspv_sparse_y_esc_end_bit,
                 "esc_full_bits": nacho.spmspv_sparse_y_esc_full_bits_end_bit}

REPO = Path(__file__).resolve().parents[2]
BASELINES = REPO / "baselines" / "spmspv"
# The extension's include path (python/CMakeLists.txt, target_include_directories).
INCLUDE_DIRS = (REPO / "generated", REPO / "runtime", REPO / "baselines")
# Each implementation's own source file; esc_full_bits is esc's entry point with another end bit.
ENTRY_POINTS = {"nacho": REPO / "generated" / "spmspv_sparse_y_gpu.cu",
                "cusparse": BASELINES / "spmspv_cusparse.cu",
                **{impl: BASELINES / f"spmspv_{impl}.cu" for impl in HANDWRITTEN},
                "esc_full_bits": BASELINES / "spmspv_esc.cu"}


def source_files(entry, include_dirs=INCLUDE_DIRS):
    """entry and every repository file it builds on: the local headers it includes (#include
    "..."), recursively, and for each such header the .cu or .cpp next to it that defines what it
    declares (e.g. spmspv_common.cuh -> spmspv_common.cu). Sorted, so src_hash is stable."""
    seen, pending = set(), [Path(entry)]
    while pending:
        path = pending.pop()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        for name in re.findall(r'^\s*#\s*include\s+"([^"]+)"', path.read_text(), re.M):
            for directory in (path.parent, *include_dirs):
                header = (directory / name).resolve()
                if header.is_file():
                    pending.append(header)
                    pending += [header.with_suffix(suffix) for suffix in (".cu", ".cpp")
                                if header.suffix in (".h", ".cuh", ".hpp")]
                    break
    return tuple(sorted(seen))


# The files each implementation's code comes from; src_hash covers all of them, in this order.
SOURCES = {impl: source_files(entry) for impl, entry in ENTRY_POINTS.items()}

# Nacho's launch: (num_blocks, threads_per_block), passed explicitly; set in assumptions.py.
NACHO_LAUNCH = assumptions.NACHO_LAUNCH

DEV_MATRICES = 24
PROFILE_CALLS = 3

FIELDS = ["run", "timestamp", "gpu_name", "gpu_cc", "gpu_sms", "revision", "impl", "src_hash",
          "status", "ms", "matrix", "m", "n", "nnz_a", "a_sha256", "rows", "rows_alpha", "col_nnz",
          "a_seed", "density_label", "requested_density", "nnz_x", "actual_density",
          "density_clamped", "x_distribution", "x_alpha", "x_seed", "x_sha256", "W", "nnz_y",
          "radix_bits"]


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
            y = nacho.gpu_spmspv_sparse_y_f32(a, x, *NACHO_LAUNCH)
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


def run_one(name, A, x_indices, x_values, expected, label, profile=False):
    """(status, ms): ok, wrong, profiled or error: <message>; ms only when ok."""
    torch.cuda.nvtx.range_push(f"{name} {label}")
    try:
        call = prepare(name, A, x_indices, x_values)
        y_indices, y_values = call()
        torch.cuda.synchronize()
        if not reference.check_sparse(name, y_indices, y_values, expected):
            return "wrong", None
        del y_indices, y_values
        flush_gpu_state()
        if profile:
            call()
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            torch.cuda.nvtx.range_push(f"profile {name} {label}")
            for _ in range(PROFILE_CALLS):
                call()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
            torch.cuda.profiler.stop()
            return "profiled", None
        return "ok", gpu_time(call)[1]
    except Exception as e:  # noqa: BLE001 - reported, the run goes on
        return f"error: {e}", None
    finally:
        torch.cuda.nvtx.range_pop()


def cuda_context_ok():
    """Whether the CUDA context still works after a failure (an illegal access, for one, leaves
    it unusable for the rest of the process)."""
    try:
        torch.cuda.synchronize()
        torch.zeros(1, device="cuda").add_(1)
        torch.cuda.synchronize()
        return True
    except Exception:  # noqa: BLE001
        return False


def gpu_identity():
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {"gpu_name": p.name, "gpu_cc": f"{p.major}.{p.minor}", "gpu_sms": p.multi_processor_count}


def run_metadata(names, src_hash, revision, args=None):
    """What a report needs to describe this run's measurements: settings, versions and
    selection as used, and the configuration assumptions of assumptions.py as the run starts."""
    device = torch.cuda.current_device()
    policy = dict(assumptions.RADIX_SORT_POLICY)
    return {
        "revision": revision,
        "gpu": gpu_identity(),
        "versions": {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                     "cccl": policy["cccl_version"], "cub": policy["cub_version"]},
        # The sort paths assumed for ESC and HASH-ESC (assumptions.py).
        "radix_sort_policy": policy,
        "methodology": {"warmup_calls": config.WARMUP_COUNT, "timed_calls": config.ITER_COUNT,
                        "trimmed_each_side": config.TRIM, "rtol": reference.RTOL,
                        "atol": reference.ATOL, "x_seed": workloads.SEED,
                        "l2_flush_bytes": timing._l2_flush_bytes(device)},
        "workload_selection": None if args is None else {
            "matrices": ("synthetic" if args.synthetic else "named" if args.matrix
                         else "dev" if args.dev else "suitesparse"),
            "min_nnz": args.min_nnz, "start": args.start, "end": args.end,
            "matrix": args.matrix, "synthetic": args.synthetic, "densities": args.density,
            "x_distributions": args.x, "x_alpha": args.x_alpha},
        "implementations": {name: {"sources": [str(path.relative_to(REPO)) for path in SOURCES[name]],
                                   "src_hash": src_hash[name],
                                   "config": dict(assumptions.IMPLEMENTATIONS[name])}
                            for name in names},
    }


def source_hashes():
    """{impl: first 12 hex digits of the sha256 of its source files, concatenated}, "" if one is
    missing. For a single file this is the sha256 of that file."""
    return {impl: hashlib.sha256(b"".join(path.read_bytes() for path in paths)).hexdigest()[:12]
                  if all(path.is_file() for path in paths) else ""
            for impl, paths in SOURCES.items()}


def stale_sources(names):
    """Implementations with a source file that changed after the installed extension was built."""
    built = Path(sys.modules["nacho.nacho_ext"].__file__).stat().st_mtime
    return [impl for impl in names
            if any(path.is_file() and path.stat().st_mtime > built for path in SOURCES[impl])]


def alphas(text):
    """Comma-separated Zipf alphas, as floats; argparse type for --x-alpha and --rows-alpha."""
    try:
        values = [float(v) for v in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a comma-separated list of numbers: {text!r}")
    if any(v <= 0 for v in values):
        raise argparse.ArgumentTypeError(f"Zipf alpha must be positive: {text!r}")
    return list(dict.fromkeys(values))


def variants(distributions, zipf_alphas):
    """(distribution, alpha) for each comma-separated distribution: one per alpha for zipf, one
    for any other distribution (whose alpha is unused)."""
    return [(d, alpha) for d in distributions.split(",")
            for alpha in (zipf_alphas if d == "zipf" else [workloads.ZIPF_ALPHA])]


def plot(run_dir):
    """This run's figures and statistics report (figures.py RUN_DIR), once timing is over. If the
    figure checks refuse the selection (e.g. a wrong result), the results stay as written and the
    command to draw them anyway is printed."""
    import figures
    try:
        figures.main([str(run_dir)])
    except SystemExit as stop:
        if stop.code not in (None, 0):
            print(f"\nNo figures drawn for {run_dir.name} (see above). The results are saved; to draw "
                  f"them, fix the cause or accept it explicitly, e.g.\n"
                  f"    python benchmarks/spmspv/figures.py {run_dir} --allow-missing",
                  file=sys.stderr)
            raise


def matrices(args):
    """(A, info, position): position in the matrix list for --start/--end, else None."""
    if args.synthetic:
        m, n, col_nnz = (int(v) for v in args.synthetic.split(","))
        for rows, alpha in variants(args.rows, args.rows_alpha):
            A, info = workloads.synthetic_csc(m, n, col_nnz, rows=rows, alpha=alpha,
                                              seed=args.seed)
            yield A, info, None
        return
    if args.matrix:
        for name in args.matrix.split(","):
            yield (*suitesparse_csc(name), None)
        return
    listing = matrix_list()
    if args.dev:
        big = listing[listing["nnz"] >= args.min_nnz]["name"]
        picks = np.unique(np.linspace(0, len(big) - 1, DEV_MATRICES).round().astype(int))
        for name in big.iloc[picks]:
            yield (*suitesparse_csc(name), None)
        return
    for position in selected_positions(listing["nnz"].tolist(), args.start, args.end, args.min_nnz):
        yield (*suitesparse_csc(listing["name"].iloc[position]), position)


def selected_positions(nnz, start=0, end=None, min_nnz=0):
    """Positions in the matrix list (nnz per matrix) from start to end whose nnz(A) is at least
    min_nnz. Positions, not counts, so --start resumes a run at the matrix it stopped on."""
    stop = len(nnz) if end is None else min(end, len(nnz))
    return [position for position in range(start, stop) if nnz[position] >= min_nnz]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--min-nnz", type=int, default=0,
                   help="only SuiteSparse matrices with at least this nnz(A) (default: all)")
    p.add_argument("--start", type=int, default=0,
                   help="first index into the matrix list (to resume an interrupted run)")
    p.add_argument("--end", type=int, default=None, help="one past the last index (default: all)")
    p.add_argument("--matrix", help="comma-separated SuiteSparse names, instead of --start/--end")
    p.add_argument("--dev", action="store_true",
                   help=f"{DEV_MATRICES} matrices evenly spaced over nnz(A) >= --min-nnz, instead of --start/--end")
    p.add_argument("--synthetic", help="M,N,COL_NNZ of a synthetic matrix, instead of SuiteSparse")
    p.add_argument("--rows", default="uniform", help="synthetic A: comma-separated row distributions")
    p.add_argument("--rows-alpha", type=alphas, default=[workloads.ZIPF_ALPHA],
                   help="synthetic A: comma-separated Zipf alphas for zipf rows "
                        f"(default {workloads.ZIPF_ALPHA:g})")
    p.add_argument("--seed", type=int, default=workloads.SEED, help="synthetic A seed")
    p.add_argument("--density", default="1%",
                   help="comma-separated x densities from " + str(list(workloads.DENSITY_BY_LABEL)).replace("%", "%%"))  # argparse formats help with %
    p.add_argument("--x", default="uniform", help="comma-separated x column distributions")
    p.add_argument("--x-alpha", type=alphas, default=[workloads.ZIPF_ALPHA],
                   help="comma-separated Zipf alphas for zipf x, one workload each "
                        f"(default {workloads.ZIPF_ALPHA:g})")
    p.add_argument("--impl", default=",".join(IMPLEMENTATIONS),
                   help=f"comma-separated implementations from {list(IMPLEMENTATIONS)} "
                        f"(default: all of them)")
    p.add_argument("--profile", action="store_true",
                   help="for nsys/ncu: profiler-bracketed calls, no timing, no results")
    p.add_argument("--no-plot", action="store_true",
                   help="do not draw this run's figures and statistics when done")
    args = p.parse_args()

    names = args.impl.split(",")
    unknown = set(names) - set(IMPLEMENTATIONS)
    if unknown:
        sys.exit(f"unknown implementation(s) {sorted(unknown)}; choose from {IMPLEMENTATIONS}")
    stale = stale_sources(names)
    if stale:
        print(f"WARNING: the source of {', '.join(stale)} changed after the extension was built; "
              f"rebuild, or src_hash will not describe what runs", file=sys.stderr)
    revision = subprocess.run(["git", "-C", str(REPO), "describe", "--always", "--dirty"],
                              capture_output=True, text=True).stdout.strip() or "unknown"
    src_hash = source_hashes()

    out = writer = None
    if not args.profile:
        run_dir = RESULTS_ROOT / datetime.datetime.now().strftime("%Y_%m_%d_%H%M%S")
        run_dir.mkdir(parents=True, exist_ok=False)
        out = open(run_dir / "results.csv", "w", newline="")
        writer = csv.DictWriter(out, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        out.flush()
        (run_dir / "metadata.json").write_text(
            json.dumps(run_metadata(names, src_hash, revision, args), indent=2) + "\n")
        print(f"results: {run_dir / 'results.csv'}")
    context = {"run": run_dir.name if out else "", **gpu_identity(), "revision": revision}

    print(f"{'workload':58} {'W':>10} {'nnz_y':>9}  " + "  ".join(f"{n:>16}" for n in names))
    for A, a_info, position in matrices(args):
        for density in args.density.split(","):
            for distribution, alpha in variants(args.x, args.x_alpha):
                x_indices, x_values, x_info = workloads.generate_x(a_info["n"], density, distribution,
                                                                   alpha=alpha)
                expected = reference.reference(A, torch.from_numpy(x_indices).cuda(),
                                               torch.from_numpy(x_values).cuda())
                W, nnz_y = expected[3], int(expected[2].numel())
                label = (f"{a_info['matrix']} x={density} {distribution}"
                         + (f" a={alpha:g}" if distribution == "zipf" else ""))
                workload = {**a_info, **x_info, "W": W, "nnz_y": nnz_y,
                            "requested_density": float(workloads.DENSITY_BY_LABEL[density]),
                            "actual_density": x_info["nnz_x"] / a_info["n"]}
                results, rows, lost = {}, [], False
                for name in names:
                    status, ms = run_one(name, A, x_indices, x_values, expected, label, args.profile)
                    results[name] = (status, ms)
                    rows.append({**context, **workload, "impl": name, "src_hash": src_hash[name],
                                 "status": status, "ms": ms,
                                 "radix_bits": (RADIX_END_BIT[name](a_info["m"])
                                                if name in RADIX_END_BIT else ""),
                                 "timestamp": datetime.datetime.now().isoformat(timespec="seconds")})
                    if status.startswith("error") and not cuda_context_ok():
                        lost = True
                        break
                base = results.get("nacho", (None, None))[1]
                cells = []
                for name in names:
                    status, ms = results.get(name, ("not run", None))
                    speedup = base / ms if base and ms else None
                    cells.append(f"{status.split(':')[0]:>16}" if ms is None else
                                 f"{ms:8.3f}" + (f" ({speedup:4.2f}x)" if speedup else " " * 8))
                print(f"{label:58} {W:>10} {nnz_y:>9}  " + "  ".join(cells), flush=True)
                if writer:
                    writer.writerows(rows)
                    out.flush()
                if lost:
                    failure = [r for r in rows if r["status"].startswith("error")][-1]
                    where = (f"rerun with the same options and --start {position}" if position is not None
                             else "rerun the remaining matrices")
                    sys.exit(f"{failure['impl']} failed on {label} and left the CUDA context unusable "
                             f"({failure['status']}). Results so far: "
                             f"{out.name if out else 'none (profiling)'}; {where}.")
                del expected
        del A
        flush_gpu_state()

    if out:
        out.close()
        print(f"results: {out.name}")
        if not args.no_plot:
            plot(run_dir)


if __name__ == "__main__":
    main()
