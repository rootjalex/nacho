"""Loading and merging the SpMSpV results that bench.py writes (figures.py and compare.py use it).

Every bench.py run writes RESULTS_ROOT/<run>/results.csv, one row per (workload, implementation).
Nothing here reruns a benchmark.

Merge policy:
- A workload is identified by WORKLOAD_KEY: the matrix (name, m, n, nnz(A), and for a synthetic
  matrix its a_sha256), the requested density, the x distribution and Zipf alpha, and x_sha256.
  Only rows with identical keys are merged or compared.
- Rows measured on different GPU configurations (name, compute capability, SM count) are never
  merged: loading fails unless one configuration is selected (gpu=).
- For each (workload, implementation) the newest successful row (status ok) is used; prefer=
  {impl: run} takes an implementation from one run instead. A pair with no successful row is
  reported with its newest status (wrong or error).
- Nacho's times on workloads shared by two runs are compared as a run-to-run noise warning. It
  does not establish that two runs were measured under the same conditions.
- The coordinate-bitwidth ablation (ablation_pairs) is stricter: esc and esc_full_bits are paired
  only when both were measured successfully on the same workload in the same run, so the two were
  timed back to back on the same operands by the same build.
- Implementations fall into three categories: the main techniques (TECHNIQUES), compared with each
  other and making up the oracle; the ablation variant esc_full_bits (ABLATION_VARIANTS), which
  isolates ESC's bit-width specialization and is compared only with ESC itself (figure 4) and,
  in figure 2's note, with Nacho, never in technique wins or the oracle; and the external
  baselines Nacho and cuSPARSE (EXTERNAL_BASELINES).
- A run without a radix_bits column reads it as "".
- Each run's metadata.json (bench.py: settings, versions, implementation configurations) is read
  by run_metadata(); a run without one reads as None, never as the current settings. check()
  reports merged runs whose recorded settings differ, or that recorded none, as "settings".
"""

import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # benchmarks/: config
import config  # noqa: E402

RESULTS_ROOT = config.RESULTS_DIR / "spmspv"

WORKLOAD_KEY = ["matrix", "m", "n", "nnz_a", "a_sha256", "density_label", "x_distribution",
                "x_alpha", "x_sha256"]
GPU_KEY = ["gpu_name", "gpu_cc", "gpu_sms"]
# The main techniques: compared with each other (figure 1's statistics) and the oracle's choices.
TECHNIQUES = ("esc", "hash_esc_one_pass", "hash_esc_two_pass", "hash_dense", "dense")
ABLATION_VARIANTS = ("esc_full_bits",)  # ESC with its radix sort over all 32 key bits (figure 4)
EXTERNAL_BASELINES = ("nacho", "cusparse")
# Figure 1 draws every technique but HASH-ESC (two-pass), for readability (figure 5 draws it).
FIGURE1 = tuple(impl for impl in TECHNIQUES if impl != "hash_esc_two_pass")
HASH_VARIANTS = ("hash_esc_one_pass", "hash_esc_two_pass", "hash_dense")  # figure 5

# Nacho's geometric-mean time ratio between two runs above which a noise warning is printed.
NACHO_CONTROL_THRESHOLD = 0.03


def result_files(paths=None):
    """The results.csv files named by `paths` (files or run directories), or every run under
    RESULTS_ROOT when paths is empty."""
    if not paths:
        files = sorted(RESULTS_ROOT.glob("*/results.csv"))
        if not files:
            raise SystemExit(f"no results under {RESULTS_ROOT}")
        return files
    files = []
    for path in map(Path, paths):
        file = path / "results.csv" if path.is_dir() else path
        if not file.is_file():
            raise SystemExit(f"no results.csv at {path}")
        files.append(file)
    return files


def run_metadata(paths=None):
    """{run: the run's metadata.json (bench.py), or None for a run that did not record one}."""
    metadata = {}
    for file in result_files(paths):
        path = file.parent / "metadata.json"
        metadata[file.parent.name] = json.loads(path.read_text()) if path.is_file() else None
    return metadata


def load(paths=None, gpu=None):
    """Every row of the given runs, with its run name; one GPU configuration only."""
    frames = []
    for file in result_files(paths):
        frame = pd.read_csv(file, dtype=str, keep_default_na=False)
        frame["run"] = file.parent.name
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True).fillna("")
    if "radix_bits" not in rows:
        rows["radix_bits"] = ""
    rows["ms"] = pd.to_numeric(rows["ms"], errors="coerce")
    for column in ("W", "nnz_a", "nnz_x", "m", "n"):
        rows[column + "_num"] = pd.to_numeric(rows[column], errors="coerce")
    rows["gpu"] = rows[GPU_KEY].agg(" | ".join, axis=1)
    if gpu is not None:
        rows = rows[(rows["gpu"] == gpu) | (rows["gpu_name"] == gpu)]
    configurations = rows["gpu"].value_counts()
    if len(configurations) > 1:
        listing = "\n".join(f"  {name}: {count} rows" for name, count in configurations.items())
        raise SystemExit("results from more than one GPU configuration; select one with --gpu:\n"
                         + listing)
    if rows.empty:
        raise SystemExit("no results for the selected GPU")
    return rows


def select(rows, prefer=None):
    """(measured, failed): the newest successful row per (workload, implementation), honouring
    prefer = {impl: run}; and, for pairs with no successful row, their newest row."""
    ok = rows[rows["status"] == "ok"]
    for impl, run in (prefer or {}).items():
        if not ((ok["impl"] == impl) & (ok["run"] == run)).any():
            raise SystemExit(f"run {run} has no successful {impl} measurements")
        ok = ok[(ok["impl"] != impl) | (ok["run"] == run)]
    order = ["timestamp", "run"]
    measured = ok.sort_values(order).groupby(WORKLOAD_KEY + ["impl"], sort=False).tail(1)
    latest = rows.sort_values(order).groupby(WORKLOAD_KEY + ["impl"], sort=False).tail(1)
    done = measured.set_index(WORKLOAD_KEY + ["impl"]).index
    failed = latest[~latest.set_index(WORKLOAD_KEY + ["impl"]).index.isin(done)]
    return measured.reset_index(drop=True), failed.reset_index(drop=True)


def report(measured, failed):
    """Lines describing what was selected: per implementation, the runs and source versions used,
    and the pairs that were not measured successfully."""
    lines = [f"GPU: {measured['gpu'].iloc[0]}" if len(measured) else "no successful measurements"]
    for impl, group in measured.groupby("impl", sort=False):
        runs = ", ".join(f"{run} ({count})" for run, count in group["run"].value_counts().items())
        sources = group["src_hash"].replace("", "unknown").value_counts()
        lines.append(f"{impl}: {len(group)} workloads from {runs}")
        lines.append("  source versions: " + ", ".join(f"{h} ({c})" for h, c in sources.items()))
        if len(sources) > 1:
            lines.append(f"  NOTE: {impl} combines {len(sources)} source versions")
    for (impl, status), group in failed.groupby(["impl", "status"], sort=False):
        lines.append(f"not measured: {impl} {status.split(':')[0]} on {len(group)} workloads")
    return lines


def nacho_control(rows, threshold=NACHO_CONTROL_THRESHOLD):
    """Lines comparing Nacho's times between every two runs on the workloads they share."""
    nacho = rows[(rows["impl"] == "nacho") & (rows["status"] == "ok")]
    per_run = {run: group.sort_values("timestamp").groupby(WORKLOAD_KEY).tail(1)
                     .set_index(WORKLOAD_KEY)["ms"]
               for run, group in nacho.groupby("run")}
    lines = []
    for a, b in combinations(sorted(per_run), 2):
        common = per_run[a].index.intersection(per_run[b].index)
        if len(common) == 0:
            continue
        ratio = float(np.exp(np.mean(np.log(per_run[a][common] / per_run[b][common]))))
        flag = "  NOISE WARNING" if abs(ratio - 1) > threshold else ""
        lines.append(f"nacho control {a} / {b}: {ratio:.3f} over {len(common)} workloads{flag}")
    return lines


# Every implementation some figure draws: each must be measured on every plotted workload.
FIGURE_IMPLS = (*EXTERNAL_BASELINES, *TECHNIQUES, *ABLATION_VARIANTS)
# What identifies a workload to a reader: the same matrix, x density and x distribution must not
# appear with different operands (x or A hashes, matrix size) in the runs being merged.
READER_KEY = ["matrix", "density_label", "x_distribution", "x_alpha"]
# check()'s problem kinds, with how to resolve each; figures.py has a flag to accept each of
# missing, mixed and settings.
PROBLEMS = {
    "duplicate": "the runs used different operands for the same workload, so it would be plotted "
                 "twice: plot these runs separately",
    "overlap": "several runs measured the same implementation on the same workload: choose one "
               "run per implementation with --select IMPL=RUN, or plot the runs separately",
    "hidden_failure": "the newest attempt failed but an older success would be plotted: "
                      "re-measure, or take that run's results deliberately with --select IMPL=RUN",
    "mixed": "one workload's implementations come from different runs (timed in different "
             "sessions): plot one run, or accept it with --allow-mixed-runs",
    "settings": "the runs were measured with different recorded settings (timing, tolerance or "
                "an implementation's configuration), or some did not record them: plot the runs "
                "separately, or accept it with --allow-mixed-settings",
    "missing": "an implementation a figure draws is not measured on every plotted workload: "
               "re-measure, narrow the workloads with --density/--distribution, or accept it "
               "with --allow-missing (missing points are left out and figure 3's oracle uses "
               "only the main techniques measured on each workload)",
}
EXAMPLES = 3


def check(rows, measured, prefer=None, metadata=None):
    """The problems that would make the figures ambiguous, wrong or incomplete, as
    {kind: [lines]} with kind from PROBLEMS; empty when the selection is clean. rows are every
    loaded row, measured is select()'s first result for the same rows and prefer, and metadata
    is run_metadata() for the same runs."""
    prefer = prefer or {}
    key = WORKLOAD_KEY + ["impl"]
    problems = {}

    def examples(frame):
        return "; ".join(label(w) for w in frame.head(EXAMPLES).to_dict("records"))

    # The same workload, to a reader, with different operands in different runs.
    variants = rows[WORKLOAD_KEY].drop_duplicates()
    counts = variants.groupby(READER_KEY).size()
    duplicated = counts[counts > 1].reset_index()[READER_KEY]
    if len(duplicated):
        runs = rows.merge(duplicated, on=READER_KEY)["run"].unique()
        problems["duplicate"] = [f"{len(duplicated)} workloads appear with different operands "
                                 f"in runs {', '.join(sorted(runs))}, e.g. {examples(duplicated)}"]

    ok = rows[rows["status"] == "ok"]
    # The same (workload, implementation) measured successfully in more than one run.
    runs_per = ok.groupby(key)["run"].agg(lambda r: tuple(sorted(set(r))))
    overlap = runs_per[runs_per.map(len) > 1].reset_index()
    overlap = overlap[~overlap["impl"].isin(prefer)]
    if len(overlap):
        problems["overlap"] = [
            f"{impl}: measured in more than one run on {len(group)} workloads (runs "
            f"{', '.join(sorted({r for runs in group['run'] for r in runs}))}), "
            f"e.g. {examples(group)}"
            for impl, group in overlap.groupby("impl", sort=False)]

    # The newest attempt failed, but an older successful measurement was selected.
    latest = rows.sort_values(["timestamp", "run"]).groupby(key, sort=False).tail(1)
    chosen = measured.set_index(key).index
    hidden = latest[(latest["status"] != "ok") & latest.set_index(key).index.isin(chosen)]
    hidden = hidden[~hidden["impl"].isin(prefer)]
    if len(hidden):
        problems["hidden_failure"] = [
            f"{impl}: the newest attempt is {group['status'].iloc[0].split(':')[0]} on "
            f"{len(group)} workloads (run {', '.join(sorted(group['run'].unique()))}), but an "
            f"older success would be plotted, e.g. {examples(group)}"
            for impl, group in hidden.groupby("impl", sort=False)]

    # One workload's implementations taken from different runs.
    runs_per_workload = measured.groupby(WORKLOAD_KEY)["run"].nunique()
    mixed = runs_per_workload[runs_per_workload > 1].reset_index()[WORKLOAD_KEY]
    if len(mixed):
        problems["mixed"] = [f"{len(mixed)} workloads take their implementations from "
                             f"{', '.join(sorted(measured.merge(mixed)['run'].unique()))}, "
                             f"e.g. {examples(mixed)}"]

    # A plotted workload without one of the implementations the figures draw.
    workloads = measured[WORKLOAD_KEY].drop_duplicates()
    statuses = latest.set_index(key)["status"]
    lines = []
    for impl in FIGURE_IMPLS:
        have = measured[measured["impl"] == impl][WORKLOAD_KEY]
        lacking = workloads.merge(have, how="left", indicator=True)
        lacking = lacking[lacking["_merge"] == "left_only"][WORKLOAD_KEY]
        if lacking.empty:
            continue
        reasons = Counter()
        firsts = {}
        for workload in lacking.to_dict("records"):
            status = statuses.get(tuple(workload[c] for c in WORKLOAD_KEY) + (impl,), "not run")
            reason = "excluded by --select" if status == "ok" else status.split(":")[0]
            reasons[reason] += 1
            firsts.setdefault(reason, label(workload))
        lines.append(f"{impl}: missing on {len(lacking)} of {len(workloads)} workloads ("
                     + ", ".join(f"{reason} {count}, e.g. {firsts[reason]}"
                                 for reason, count in reasons.items()) + ")")
    if lines:
        problems["missing"] = lines

    # Runs whose measurements were taken with different settings, or with unknown ones.
    used = sorted(measured["run"].unique())
    if metadata is not None and len(used) > 1:
        lines = []
        unknown = [run for run in used if metadata.get(run) is None]
        if unknown:
            lines.append(f"no metadata.json in {', '.join(unknown)}, so their settings are unknown")
        known = {run: metadata[run] for run in used if metadata.get(run) is not None}
        settings = {run: {"methodology": m.get("methodology"),
                          "radix_sort_policy": m.get("radix_sort_policy")}
                    for run, m in known.items()}
        if len({json.dumps(v, sort_keys=True) for v in settings.values()}) > 1:
            lines.append("timing, correctness or sort-policy settings differ: " + "; ".join(
                f"{run}: {json.dumps(v, sort_keys=True)}" for run, v in settings.items()))
        for impl in sorted(measured["impl"].unique()):
            runs = sorted(measured[measured["impl"] == impl]["run"].unique())
            configs = {run: known[run].get("implementations", {}).get(impl, {}).get("config")
                       for run in runs if run in known}
            if len({json.dumps(v, sort_keys=True) for v in configs.values()}) > 1:
                lines.append(f"{impl}: configuration differs between {', '.join(configs)}")
        if lines:
            problems["settings"] = lines
    return problems


def parse_prefer(items):
    """['dense=RUN', ...] -> {'dense': 'RUN'}."""
    prefer = {}
    for item in items or []:
        impl, _, run = item.partition("=")
        if not run:
            raise SystemExit(f"--select takes IMPL=RUN, not {item!r}")
        prefer[impl] = run
    return prefer


def label(workload):
    """A workload as bench.py prints it: matrix, density, distribution (and alpha for zipf)."""
    alpha = workload.get("x_alpha")
    zipf = workload["x_distribution"] == "zipf" and alpha not in ("", None)
    return (f"{workload['matrix']} x={workload['density_label']} {workload['x_distribution']}"
            + (f" a={float(alpha):g}" if zipf else ""))


def ablation_pairs(rows, prefer=None):
    """(paired, lines) for the coordinate-bitwidth ablation.

    A pair is a successful measurement of both esc (the base) and esc_full_bits (the variant) on
    the same workload in the same run; per workload the newest run with a pair is used, and
    prefer = {impl: run} restricts an implementation to one run, as in select(). paired holds both
    rows of every pair, in select()'s long format. Measurements are never paired across runs.
    Every workload on which the variant was run but no pair exists is counted in lines, by
    reason."""
    impls = base, variant = "esc", "esc_full_bits"
    ok = rows[(rows["status"] == "ok") & rows["impl"].isin(impls)]
    for impl, run in (prefer or {}).items():
        if impl in impls:
            ok = ok[(ok["impl"] != impl) | (ok["run"] == run)]
    key = WORKLOAD_KEY + ["run"]
    newest = ok.sort_values("timestamp").groupby(key + ["impl"], sort=False).tail(1)
    both = (newest[newest["impl"] == base][key + ["timestamp"]]
            .merge(newest[newest["impl"] == variant][key + ["timestamp"]], on=key))
    both["latest"] = both[["timestamp_x", "timestamp_y"]].max(axis=1)
    chosen = both.sort_values(["latest", "run"]).groupby(WORKLOAD_KEY, sort=False).tail(1)[key]
    paired = newest.merge(chosen, on=key).reset_index(drop=True)

    lines = [f"figure 4 pairs ({base} / {variant}, same workload and run): "
             f"{len(chosen)} workloads"]
    for impl, group in paired.groupby("impl", sort=False):
        runs = ", ".join(f"{run} ({count})" for run, count in group["run"].value_counts().items())
        bits = ", ".join(f"{b or 'unrecorded'} ({c})"
                         for b, c in group["radix_bits"].value_counts().items())
        lines.append(f"  {impl}: runs {runs}; radix_bits {bits}")
    done = set(map(tuple, chosen[WORKLOAD_KEY].to_numpy()))
    ok_runs = {impl: ok[ok["impl"] == impl].groupby(WORKLOAD_KEY)["run"].agg(set)
               for impl in impls}
    latest = (rows[rows["impl"].isin(impls)].sort_values("timestamp")
              .groupby(WORKLOAD_KEY + ["impl"]).tail(1)
              .set_index(WORKLOAD_KEY + ["impl"])["status"])
    reasons, examples = Counter(), {}
    for workload in rows[rows["impl"] == variant][WORKLOAD_KEY].drop_duplicates().to_dict("records"):
        k = tuple(workload[c] for c in WORKLOAD_KEY)
        if k in done:
            continue
        runs = {impl: ok_runs[impl].get(k, set()) for impl in impls}
        missing = next((impl for impl in (variant, base) if not runs[impl]), None)
        if missing:
            status = latest.get(k + (missing,), "not run")
            reason = (f"{missing} excluded by --select" if status == "ok" else
                      f"no successful {missing} ({status.split(':')[0]})")
        else:
            reason = f"{base} and {variant} succeeded only in different runs"
        reasons[reason] += 1
        examples.setdefault(reason, label(workload))
    for reason, count in reasons.items():
        lines.append(f"  unpaired, not plotted, on {count} workloads: {reason} "
                     f"(e.g. {examples[reason]})")
    return paired, lines
