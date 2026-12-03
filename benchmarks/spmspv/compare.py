"""A/B comparison of two bench.py runs: speedup = BASE runtime / NEW runtime, per workload.

    python benchmarks/spmspv/compare.py BASE NEW                    # run directories or results.csv
    python benchmarks/spmspv/compare.py BASE NEW --impl dense --density 1%

Only workloads with identical identity (results.WORKLOAD_KEY) measured successfully in both runs
are compared, per implementation, and only when both runs used the same GPU configuration. For
each implementation: the source versions in each run, the number of workloads compared, the
geometric mean, median, minimum and maximum speedup, how many workloads became faster or slower
by more than --threshold, the largest changes, the workloads that succeeded in BASE but failed in
NEW, and how many more NEW did not run. Nacho's geomean speedup over the shared workloads is
printed as a control, marked NOISE WARNING when it is further than --threshold from 1: if Nacho
did not change between the runs, a value far from 1 suggests they were measured under different
conditions; a value near 1 does not prove they were not.
"""

import argparse

import numpy as np

import results


def describe(row):
    alpha = f" a={row['x_alpha']}" if row["x_distribution"] == "zipf" else ""
    return f"{row['matrix']} x={row['density_label']} {row['x_distribution']}{alpha}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("base", help="BASE run directory or results.csv")
    p.add_argument("new", help="NEW run directory or results.csv")
    p.add_argument("--impl", help="comma-separated implementations (default: all in both runs)")
    p.add_argument("--density", help="comma-separated densities (default: all)")
    p.add_argument("--distribution", help="comma-separated x distributions (default: all)")
    p.add_argument("--threshold", type=float, default=0.03,
                   help="relative change counted as faster/slower (default: 0.03)")
    p.add_argument("--show", type=int, default=5, help="largest changes listed per direction")
    args = p.parse_args(argv)

    runs = {}
    for side in ("base", "new"):
        rows = results.load([getattr(args, side)])
        if args.density:
            rows = rows[rows["density_label"].isin(args.density.split(","))]
        if args.distribution:
            rows = rows[rows["x_distribution"].isin(args.distribution.split(","))]
        runs[side] = rows
    gpus = {side: rows["gpu"].iloc[0] for side, rows in runs.items()}
    if gpus["base"] != gpus["new"]:
        raise SystemExit(f"different GPU configurations: BASE {gpus['base']}, NEW {gpus['new']}")

    (base, _), (new, new_failed) = (results.select(runs[s]) for s in ("base", "new"))
    key = results.WORKLOAD_KEY + ["impl"]
    pairs = base.merge(new, on=key, suffixes=("_base", "_new"))
    impls = args.impl.split(",") if args.impl else sorted(set(base["impl"]) & set(new["impl"]))

    print(f"BASE {base['run'].iloc[0]}   NEW {new['run'].iloc[0]}   GPU {gpus['base']}")
    print(f"speedup = BASE ms / NEW ms; > 1 means NEW is faster; threshold {args.threshold:.0%}\n")
    for impl in impls:
        group = pairs[pairs["impl"] == impl].copy()
        print(f"== {impl}")
        if group.empty:
            print("  no workloads measured successfully in both runs\n")
            continue
        group["speedup"] = group["ms_base"] / group["ms_new"]
        s = group["speedup"].to_numpy()
        sources = (f"{', '.join(sorted(group['src_hash_base'].unique()))} -> "
                   f"{', '.join(sorted(group['src_hash_new'].unique()))}")
        faster = int((s > 1 + args.threshold).sum())
        slower = int((s < 1 - args.threshold).sum())
        print(f"  source {sources}")
        print(f"  {len(s)} workloads: geomean {np.exp(np.log(s).mean()):.3f}  median {np.median(s):.3f}"
              f"  min {s.min():.3f}  max {s.max():.3f}")
        print(f"  faster {faster}, slower {slower}, within threshold {len(s) - faster - slower}")
        ordered = group.sort_values("speedup")
        for title, part in (("largest slowdowns", ordered.head(args.show)),
                            ("largest speedups", ordered.tail(args.show)[::-1])):
            part = part[(part["speedup"] < 1) if title.endswith("slowdowns") else (part["speedup"] > 1)]
            if len(part):
                print(f"  {title}:")
                for _, row in part.iterrows():
                    print(f"    {row['speedup']:6.3f}  {row['ms_base']:9.3f} -> {row['ms_new']:9.3f} ms"
                          f"  {describe(row)}")
        broken = new_failed[new_failed["impl"] == impl].merge(
            base[base["impl"] == impl][results.WORKLOAD_KEY], on=results.WORKLOAD_KEY)
        if len(broken):
            print(f"  succeeded in BASE but not in NEW: {len(broken)}")
            for _, row in broken.head(args.show).iterrows():
                print(f"    {row['status'].split(':')[0]:8}  {describe(row)}")
        # Workloads that succeeded in BASE and that NEW neither measured nor attempted.
        only = len(base[base["impl"] == impl]) - len(group) - len(broken)
        if only:
            print(f"  {only} BASE workloads not run in NEW")
        print()

    control = pairs[pairs["impl"] == "nacho"]
    if len(control):
        ratio = float(np.exp(np.log(control["ms_base"] / control["ms_new"]).mean()))
        flag = "  NOISE WARNING" if abs(ratio - 1) > args.threshold else ""
        print(f"nacho control: BASE/NEW {ratio:.3f} over {len(control)} workloads{flag}")
    else:
        print("nacho control: no Nacho measurements shared by both runs")


if __name__ == "__main__":
    main()
