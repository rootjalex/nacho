"""The statistics report of a figures directory: <figures>/win_stats.md, for all its x axes.

figures.py calls write() with the very selection it plots (results.select over the same runs,
after the same checks), so the figures and the report always describe the same measurements.
The figure notes and the figure 3 oracle are computed here too (omitted_note, figure2_note,
oracle_label, oracle_note, ORACLE), so both state the same numbers.

Everything in the report comes from that selection and from each run's metadata.json (bench.py):
timing and correctness settings, library versions, and the implementation configurations and
radix sort policy that bench.py copies from assumptions.py. None of these is taken from the
current code, so a run's description stays fixed; a run without metadata.json is reported as such.
Whether a sorting path was observed in profiling, not only expected from the policy, comes from a
standalone study's radix_profile.json (PROFILES) whose policy matches; the report links to it.

Definitions used throughout (also written into the report):
- speedup of X over Y = time(Y) / time(X); a geomean is over per-workload ratios.
- a win is the fastest valid result among the implementations compared; it is clear if the
  runner-up is at least TIE times slower, a near tie otherwise; exact ties go to the
  implementation listed first.
- the oracle is, per workload, the fastest valid result among the main techniques
  (results.TECHNIQUES); the ablation variant ESC (full-width) is never one of its choices.
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

import results
import workloads

TIE = 1.05          # runner-up / winner at or above this is a clear win
SMALL_GROUP = 10    # geomeans over fewer workloads are marked and given their sample size
ORACLE = "oracle"   # the pseudo-implementation of figure 3: fastest of results.TECHNIQUES
NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
                9: "nine", 10: "ten"}
# The comparisons of the pairwise section: (main technique, the technique it extends).
PAIRS = [("hash_dense", "dense"), ("hash_esc_one_pass", "esc")]
HASH_PAIR = ("hash_esc_two_pass", "hash_esc_one_pass")   # figure 5
SIZE = {"nnz": ("nnz_a_num", "nnz(A)"), "W": ("W_num", "W")}
VERSION_NAMES = {"cuda_runtime": "CUDA runtime", "torch": "PyTorch"}


# --- formatting --------------------------------------------------------------------------------
def pct(v):
    return f"{v:.1f}%"


def ratio(v):
    return "–" if v is None or not np.isfinite(v) else f"{v:.2f}×"


def count(v):
    return f"{v:,}"


def words(k):
    return NUMBER_WORDS.get(k, str(k))


def power(k):
    return "10" + str(k).translate(str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻"))


def scientific(v):
    mantissa, exponent = f"{v:.2e}".split("e")
    return f"{float(mantissa):.2f} × {power(int(exponent))}"


def magnitude(v):
    """A tolerance: 10⁻⁴ for a power of ten, else the number as is."""
    exponent = np.log10(v) if v > 0 else np.nan
    return power(int(round(exponent))) if np.isfinite(exponent) and abs(exponent - round(exponent)) < 1e-9 else f"{v:g}"


def table(header, rows, left=1):
    """A Markdown table; the first `left` columns are left-aligned, the rest right-aligned."""
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join("---" if i < left else "---:" for i in range(len(header))) + "|"]
    return out + ["| " + " | ".join(row) + " |" for row in rows]


# --- data --------------------------------------------------------------------------------------
def workload_table(measured):
    """One row per workload: each implementation's ms (NaN where not measured), the oracle,
    nnz(A), W, ESC's key_bits (its radix_bits) and the panel."""
    wide = measured.pivot_table(index=results.WORKLOAD_KEY, columns="impl", values="ms",
                                aggfunc="first")
    sizes = measured.groupby(results.WORKLOAD_KEY)[["nnz_a_num", "W_num"]].first()
    bits = measured[measured["impl"] == "esc"].groupby(results.WORKLOAD_KEY)["radix_bits"].first()
    wide = wide.join(sizes).join(pd.to_numeric(bits, errors="coerce").rename("key_bits")).reset_index()
    for impl in results.FIGURE_IMPLS:
        if impl not in wide:
            wide[impl] = np.nan
    wide[ORACLE] = wide[list(results.TECHNIQUES)].min(axis=1)
    wide["distribution"] = [f"Zipf α={float(a):g}" if d == "zipf" else d
                            for d, a in zip(wide["x_distribution"], wide["x_alpha"])]
    return wide


def geomean(values):
    values = pd.Series(values).dropna().astype(float)
    return float(np.exp(np.log(values).mean())) if len(values) else float("nan")


def counted_cell(values):
    """A geomean with its sample size, marked when it rests on fewer than SMALL_GROUP workloads."""
    values = pd.Series(values).dropna()
    if not len(values):
        return "– (n = 0)"
    mark = "*" if len(values) < SMALL_GROUP else ""
    return f"{ratio(geomean(values))}{mark} (n = {count(len(values))})"


def geomean_cell(values):
    """A geomean, marked with its sample size when it rests on fewer than SMALL_GROUP workloads."""
    values = pd.Series(values).dropna()
    if not len(values):
        return "–"
    cell = ratio(geomean(values))
    return f"{cell}* (n = {len(values)})" if len(values) < SMALL_GROUP else cell


def wins(wide, impls):
    """(winner, margin) per workload with a valid result among impls: the fastest (the first
    listed on exact ties) and runner-up / winner (infinite with a single valid result)."""
    times = wide[list(impls)]
    times = times[times.notna().any(axis=1)]
    ordered = np.sort(times.to_numpy(), axis=1)
    runner_up = np.where(np.isnan(ordered[:, 1]), np.inf, ordered[:, 1]) if len(impls) > 1 else np.inf
    return times.idxmin(axis=1), pd.Series(runner_up / ordered[:, 0], index=times.index)


def panels(wide):
    distributions = sorted(wide["distribution"].unique(), key=lambda d: (d != "uniform", d))
    densities = [d for d, _ in workloads.DENSITIES if d in set(wide["density_label"])]
    return [(d, e) for d in distributions for e in densities]


def panel_groups(wide):
    return [([d, e], (wide["distribution"] == d) & (wide["density_label"] == e))
            for d, e in panels(wide)]


def size_groups(wide, axis):
    """Decade bins [10ᵏ, 10ᵏ⁺¹) of the axis's size, and a "0" bin for zero (e.g. W = 0)."""
    values = wide[SIZE[axis][0]]
    positive = values > 0
    decade = pd.Series(np.floor(np.log10(values.where(positive))), index=wide.index)
    groups = [(["0"], ~positive)] if (~positive).any() else []
    return groups + [([f"{power(int(k))}–{power(int(k) + 1)}"], decade == k)
                     for k in sorted(decade.dropna().unique())]


def density_groups(wide):
    return [([d], wide["density_label"] == d) for d, _ in workloads.DENSITIES
            if d in set(wide["density_label"])]


# --- shared with figures.py --------------------------------------------------------------------
def omitted_note(wide, labels):
    """Figure 1's note: the main techniques it does not draw, and how many workloads each wins
    against all of them."""
    winner, _ = wins(wide, results.TECHNIQUES)
    total = len(winner)
    omitted = [impl for impl in results.TECHNIQUES if impl not in results.FIGURE1]
    shares = [f"{count(int((winner == impl).sum()))}/{count(total)} "
              f"({pct(100 * (winner == impl).sum() / total)})" for impl in omitted]
    return (f"{' and '.join(labels[impl] for impl in omitted)} is omitted for readability but "
            f"included in the statistical analysis. Across all {words(len(results.TECHNIQUES))} "
            f"techniques, it wins {' and '.join(shares)} workloads.")


def faster_share(wide, impl, other):
    """"k/n (p%)": the workloads on which impl is faster than other, of those where both have a
    valid result."""
    both = wide[[impl, other]].dropna()
    k, n = int((both[impl] < both[other]).sum()), len(both)
    return f"{count(k)}/{count(n)} ({pct(100 * k / n) if n else '–'})"


def figure2_note(wide, labels, ablation="esc_full_bits", drawn=("nacho", "esc")):
    """Figure 2's note: how often the bit-width ablation variant (ESC full-width, not drawn) is
    faster than each implementation the figure draws."""
    against = [f"{labels[impl]} on {faster_share(wide, ablation, impl)}" for impl in drawn]
    return (f"Ablation: {labels[ablation]} (not drawn) is faster than "
            f"{' and than '.join(against)} workloads.")


def oracle_label(wide):
    """Figure 3's legend entry for the oracle."""
    complete = bool(wide[list(results.TECHNIQUES)].notna().all(axis=None))
    return (f"Oracle (fastest of {words(len(results.TECHNIQUES))} techniques)" if complete
            else "Oracle (fastest measured technique)")


def oracle_note(labels):
    """Figure 3's note: which implementations the oracle chooses from."""
    names = [labels[impl] for impl in results.TECHNIQUES]
    return f"Oracle: per workload, the fastest of {', '.join(names[:-1])} and {names[-1]}."


# --- radix sort paths (figure 4) --------------------------------------------------------------
# Standalone studies live in RESULTS_ROOT/analysis/<study>/, made once and never rerun by bench.py
# or figures.py. One that profiled a sort policy declares it in its radix_profile.json:
# {"policy": {...}, "tool", "date", "confirmed": what it confirmed, "report", "runs": the runs whose
# data it analysed}; a report links to it when the run's recorded policy matches. For a listed run
# that recorded no policy (no metadata.json), the study's policy is used and the report says it
# was taken from the study.
PROFILES = "analysis/*/radix_profile.json"


def studies():
    """[(radix_profile.json path, its content)] of every standalone study."""
    return [(path, json.loads(path.read_text()))
            for path in sorted(results.RESULTS_ROOT.glob(PROFILES))]


def sort_policy(runs, metadata):
    """(policy, reason, studied): the radix sort policy of the runs, or None and why not. A run
    without a recorded policy takes it from a standalone study that analysed that run; studied
    lists those runs, so the report can say where their policy came from."""
    policies, studied, missing = {}, [], []
    for run in runs:
        recorded_policy = (metadata.get(run) or {}).get("radix_sort_policy")
        if recorded_policy:
            policies[json.dumps(recorded_policy, sort_keys=True)] = recorded_policy
            continue
        study = next((profile for _, profile in studies() if run in profile.get("runs", [])), None)
        if study is None:
            missing.append(run)
            continue
        studied.append(run)
        policies[json.dumps(study["policy"], sort_keys=True)] = study["policy"]
    if missing:
        return None, (f"The radix sort policy was not recorded for {', '.join(f'`{r}`' for r in missing)}, "
                      f"so the sorting paths are not reported."), []
    if len(policies) > 1:
        return None, ("The runs used different radix sort policies, so the sorting paths are not "
                      "reported."), []
    return next(iter(policies.values())), None, studied


def profiling_of(policy, location):
    """The profiling statement for policy, with a link relative to the report's directory
    `location`, from a radix_profile.json whose policy it matches; None if there is none."""
    for path, profile in studies():
        if all(policy.get(key) == value for key, value in profile["policy"].items()):
            target = (path.parent / profile["report"]).resolve()
            location = Path(location).resolve()
            inside = results.RESULTS_ROOT.resolve() in [location, *location.parents]
            link = os.path.relpath(target, location) if inside else str(target)
            # The tool's name, without a trailing version number.
            tool = profile["tool"].rsplit(" ", 1)[0] if profile["tool"][-1].isdigit() else profile["tool"]
            return (f"*Sorting paths and pass counts verified on representative workloads using "
                    f"{tool}. See [radix sort analysis]({link}) for details.*")
    return None


def key_width(policy):
    """The full key width in bits: the size of the sort's recorded key type (e.g. int32 -> 32)."""
    key_type = policy["key_value_offset_types"].split(",")[0].strip()
    return int("".join(ch for ch in key_type if ch.isdigit()))


def width_groups(bits_per_step, full):
    """[(step count k, low bits, high bits)]: key widths needing k rounds or passes of
    bits_per_step bits, up to the full width."""
    return [(k, (k - 1) * bits_per_step + 1, min(k * bits_per_step, full))
            for k in range(1, math.ceil(full / bits_per_step) + 1)]


def sort_paths(wide, policy):
    """(paths, large): per workload, the path CUB takes for ESC's sort of W pairs,
    "Single-block" or large, the large-input algorithm's name ("Onesweep" or "Multi-pass")."""
    large = "Onesweep" if policy["large_input_algorithm"] == "onesweep" else "Multi-pass"
    limit = int(policy["single_block_max_items"])
    return pd.Series(np.where(wide["W_num"] <= limit, "Single-block", large), index=wide.index), large


def radix_section(wide, policy, labels, location, studied=()):
    """Figure 4's sorting paths, from the recorded policy, and its two tables; location is the
    report's directory, for the link to matching profiling evidence."""
    paths, large = sort_paths(wide, policy)
    limit, round_bits = int(policy["single_block_max_items"]), int(policy["single_block_radix_bits"])
    pass_bits, full = int(policy["large_input_radix_bits"]), key_width(policy)
    large_does = ("Each radix pass launches a separate redistribution kernel that reads and writes "
                  "all W pairs in global memory" if large == "Onesweep" else
                  "Each radix pass runs an upsweep, scan and downsweep that read and write all W "
                  "pairs in global memory")
    L = ["**Sorting paths.** CUB selects a sorting algorithm based on the number of intermediate "
         "key-value pairs (W):",
         f"- **Single-block (W ≤ {count(limit)}):** All radix rounds execute within one kernel "
         f"using registers and shared memory ({round_bits} bits per round).",
         f"- **{large} (W > {count(limit)}):** {large_does} ({pass_bits} bits per pass).", "",
         f"Reducing the key width eliminates internal radix rounds in single-block sorting and can "
         f"eliminate entire kernel launches and global-memory passes in {large}.", ""]
    evidence = profiling_of(policy, location)
    if evidence:
        L += [evidence, ""]
    if studied:
        L += [f"*{', '.join(f'`{r}`' for r in studied)} recorded no sort policy; the policy "
              f"above is the one the radix sort analysis established for "
              f"{'this run' if len(studied) == 1 else 'these runs'}.*", ""]

    both = wide[["esc", "esc_full_bits"]].notna().all(axis=1)
    order = ["Single-block", large]
    rows = []
    for cells, mask in density_groups(wide) + [(["All"], pd.Series(True, index=wide.index))]:
        in_group = both & mask
        total = int(in_group.sum())
        rows.append(cells + [count(total)] + [
            f"{count(int((paths[in_group] == path).sum()))} "
            f"({pct(100 * (paths[in_group] == path).sum() / total) if total else '–'})"
            for path in order])
    L += ["**Sorting path by x density** (both distributions pooled).", ""]
    L += table(["x density", "Workloads"] + order, rows) + [""]

    # Each path in its own steps: single-block rounds of round_bits, large-input passes of
    # pass_bits; the full-width sort needs all of them.
    speedup = (wide["esc_full_bits"] / wide["esc"])[both]
    bits = wide.loc[both, "key_bits"]
    on_path = paths[both]
    rows = []
    for path, step, unit in [("Single-block", round_bits, "rounds"), (large, pass_bits, "passes")]:
        total_steps = math.ceil(full / step)
        for k, low, high in width_groups(step, full):
            group = (bits >= low) & (bits <= high) & (on_path == path)
            if not group.any():
                continue
            seen_low, seen_high = int(bits[group].min()), int(bits[group].max())
            seen = f"{seen_low}" if seen_low == seen_high else f"{seen_low}–{seen_high}"
            rows.append([path, f"{low}–{high} (observed: {seen} bits)",
                         f"{k} / {total_steps} {unit}", counted_cell(speedup[group])])
    L += [f"**Geomean speedup of {labels['esc']} over {labels['esc_full_bits']} by sorting path "
          f"and required key width.**", ""]
    L += table(["Sorting path", "Key bits", "Rounds or passes (optimized / full-width)",
                "Geomean speedup"], rows, left=3)
    return L + [""]


# --- report sections ---------------------------------------------------------------------------
def wins_table(wide, impls, labels):
    """Overall wins: share, clear and near-tie wins, and the median runner-up / winner ratio."""
    winner, margin = wins(wide, impls)
    total = len(winner)
    most = winner.value_counts().max()
    rows = []
    for impl in impls:
        won = winner == impl
        clear, near = won & (margin >= TIE), won & (margin < TIE)
        cell = f"{pct(100 * won.sum() / total)} ({count(int(won.sum()))})"
        rows.append([labels[impl],
                     f"**{cell}**" if won.sum() == most and most else cell,
                     f"{pct(100 * clear.sum() / total)} ({count(int(clear.sum()))})",
                     f"{pct(100 * near.sum() / total)} ({count(int(near.sum()))})",
                     ratio(margin[won].median()) if won.any() else "–"])
    return table(["Implementation", "Wins", "Clear wins", "Near-tie wins",
                  "Median winning speedup"], rows)


def win_share_table(wide, impls, groups, header, labels, workload_counts=True):
    """Win percentage of each implementation per group (rows), the largest in bold."""
    winner, _ = wins(wide, impls)
    rows = []
    for cells, mask in groups:
        in_group = mask.loc[winner.index]
        shares = winner[in_group].value_counts()
        total = int(in_group.sum())
        values = [100 * shares.get(impl, 0) / total if total else 0.0 for impl in impls]
        top = max(values)
        rows.append(cells + ([count(total)] if workload_counts else [])
                    + [f"**{pct(v)}**" if v == top and v else pct(v) for v in values])
    names = [labels[impl] for impl in impls]
    return table(header + (["Workloads"] if workload_counts else []) + names, rows,
                 left=len(header))


def slowdown_table(wide, impls, labels):
    """Per panel, each implementation's geomean of time / the fastest valid time among impls."""
    rows = []
    for (distribution, density), mask in panel_groups(wide):
        fastest = wide.loc[mask, list(impls)].min(axis=1)
        values = [geomean(wide.loc[mask, impl] / fastest) for impl in impls]
        best = min((v for v in values if np.isfinite(v)), default=np.nan)
        rows.append([distribution, density]
                    + [f"**{ratio(v)}**" if v == best else ratio(v) for v in values])
    names = [labels[impl] for impl in impls]
    return table(["Distribution", "x density"] + names, rows, left=2)


def pairwise_table(wide, pairs, labels):
    """Speedup of each (a, b) pair's a over b: geomean, median, range and outcome shares."""
    rows = []
    for a, b in pairs:
        r = (wide[b] / wide[a]).dropna()
        rows.append([f"{labels[a]} over {labels[b]}", count(len(r)), ratio(geomean(r)),
                     ratio(r.median()), f"{ratio(r.min())}–{ratio(r.max())}",
                     pct(100 * (r > 1).mean()), pct(100 * (r >= TIE).mean()),
                     pct(100 * ((r < TIE) & (r > 1 / TIE)).mean()),
                     pct(100 * (r <= 1 / TIE).mean())])
    return table(["Comparison", "Workloads", "Geomean", "Median", "Min–max", "Faster",
                  "Clearly faster", "Near tie", "Clearly slower"], rows)


def pairwise_by(wide, pairs, groups, labels, header=None):
    """Geomean speedup of each pair per group: groups as rows under `header`, else as columns."""
    if header is None:
        rows = [[f"{labels[a]} over {labels[b]}"]
                + [geomean_cell(wide.loc[mask, b] / wide.loc[mask, a]) for _, mask in groups]
                for a, b in pairs]
        return table(["Comparison"] + [cells[0] for cells, _ in groups], rows)
    rows = [cells + [geomean_cell(wide.loc[mask, b] / wide.loc[mask, a]) for a, b in pairs]
            for cells, mask in groups]
    return table(header + [f"{labels[a]} over {labels[b]}" for a, b in pairs], rows,
                 left=len(header))


def end_bits(measured, metadata, impl):
    """How many key bits impl's radix sort covers, from its recorded configuration."""
    runs = sorted(measured[measured["impl"] == impl]["run"].unique())
    values = {v for v in (json.loads(k) for k in recorded(
        runs, metadata, lambda m: m.get("implementations", {}).get(impl, {}).get("config", {})
        .get("radix_sort_end_bit"))) if v}
    if len(values) != 1:  # not recorded: what the variant is by definition
        return "only the low key bits row indices below m need" if impl == "esc" else "every key bit"
    value = values.pop()
    return f"all {value}" if value.isdigit() else f"the {value} low bits"


def most_wins(wide, impls, labels):
    winner, _ = wins(wide, impls)
    shares = winner.value_counts()
    if shares.empty:
        return "–"
    return f"{labels[shares.index[0]]}: {pct(100 * shares.iloc[0] / len(winner))}"


# --- metadata ----------------------------------------------------------------------------------
def unrecorded(runs, metadata):
    return [run for run in runs if metadata.get(run) is None]


def recorded(runs, metadata, getter):
    """{distinct value: [runs]} of getter(metadata) over the runs that recorded metadata."""
    values = {}
    for run in runs:
        if metadata.get(run) is not None:
            values.setdefault(json.dumps(getter(metadata[run]), sort_keys=True), []).append(run)
    return values


def selection_note(runs, metadata):
    """How the runs chose their matrices, from their recorded workload selection ("" if unknown,
    if the runs differ, or for a selection other than SuiteSparse by min_nnz)."""
    choices = recorded(runs, metadata, lambda m: m.get("workload_selection"))
    if len(choices) != 1 or unrecorded(runs, metadata):
        return ""
    selection = json.loads(next(iter(choices)))
    if not selection:
        return ""
    if selection.get("matrices") in ("suitesparse", "dev") and selection.get("min_nnz"):
        what = "dev subset of " if selection["matrices"] == "dev" else ""
        return f"; selected: {what}SuiteSparse matrices with nnz(A) ≥ {count(selection['min_nnz'])}"
    return ""


def excluded_measurements(wide, failed, impls, labels):
    """[(implementation, workload, reason)] for every workload on which an implementation has no
    valid result: its recorded failure (wrong or error, with the message), or not run."""
    reasons = {(r["impl"], results.label(r)): r["status"] for r in failed.to_dict("records")}
    out = []
    for impl in impls:
        for workload in wide[wide[impl].isna()].to_dict("records"):
            name = results.label(workload)
            out.append((labels[impl], name, reasons.get((impl, name), "not run")))
    return out


def describe_config(config):
    return "; ".join(f"{key.replace('_', ' ')}: {value}" for key, value in sorted(config.items()))


def methodology_section(runs, metadata):
    lines = ["## Methodology", ""]
    missing = unrecorded(runs, metadata)
    if missing:
        lines += [f"Not recorded for {', '.join(f'`{r}`' for r in missing)}: "
                  + ("this run has" if len(missing) == 1 else "these runs have")
                  + " no metadata.json, so the timing and correctness settings used are unknown "
                    "and are not assumed to be the current ones.", ""]
    settings = recorded(runs, metadata, lambda m: m.get("methodology"))
    for value, value_runs in settings.items():
        m = json.loads(value)
        trimmed = m["timed_calls"] - 2 * m["trimmed_each_side"]
        prefix = f"Runs {', '.join(value_runs)}: " if len(settings) > 1 or missing else ""
        lines += [
            f"- {prefix}Each call is timed end to end with CUDA events: every kernel, CUB call, "
            f"allocation and host synchronization inside the entry point. Building the operands "
            f"is not timed.",
            f"- Before timing, each result is checked against a float64 reference: indices sorted, "
            f"unique and in range, and each row of y within {magnitude(m['rtol'])} · Σⱼ|Aᵢⱼxⱼ| + "
            f"{magnitude(m['atol'])} (an unstored row counts as 0). Failed results are not timed.",
            f"- x is generated with seed {m['x_seed']}; every implementation gets the same operands.",
            f"- Before each implementation is timed on a workload, PyTorch's cached allocations "
            f"are freed and {m['l2_flush_bytes'] / 2**20:g} MiB (the L2 cache) is overwritten. "
            f"Then {m['warmup_calls']} untimed and {m['timed_calls']} timed calls; the reported "
            f"time is the mean of the {trimmed} middle times ({m['trimmed_each_side']} fastest "
            f"and {m['trimmed_each_side']} slowest dropped). Timings are warm-cache; every call "
            f"computes y from scratch.", ""]
    return lines


def implementations_section(measured, runs, metadata, labels):
    lines = ["## Implementations", ""]
    rows = []
    for impl in results.FIGURE_IMPLS:
        chosen = measured[measured["impl"] == impl]
        if chosen.empty:
            rows.append([labels[impl], "not measured", "–"])
            continue
        impl_runs = sorted(chosen["run"].unique())
        hashes = ", ".join(f"`{h}`" for h in sorted(set(chosen["src_hash"])) if h) or "unrecorded"
        configs = recorded(impl_runs, metadata,
                           lambda m: m.get("implementations", {}).get(impl, {}).get("config"))
        described = [describe_config(json.loads(v)) if json.loads(v) else "not recorded"
                     for v in configs]
        if unrecorded(impl_runs, metadata):
            described.append(f"not recorded for {', '.join(unrecorded(impl_runs, metadata))}")
        sources = recorded(impl_runs, metadata,
                           lambda m: m.get("implementations", {}).get(impl, {}).get("sources"))
        files = sorted({f for v in sources for f in (json.loads(v) or [])})
        source = ", ".join(f"`{f.split('/')[-1]}`" for f in files)
        rows.append([labels[impl], f"{source} ({hashes})" if source else hashes,
                     " / ".join(described)])
    lines += table(["Implementation", "Source (src_hash)", "Configuration"], rows, left=3)
    return lines + [""]


# --- the report --------------------------------------------------------------------------------
def report(rows, measured, failed, metadata, labels, figure_names, axes, accepted=None,
           location=".", paired=None):
    """The report as Markdown. rows: every loaded row; measured, failed: results.select();
    metadata: results.run_metadata(); labels: {impl: label} as in the figures; figure_names:
    {figure: file stem}; accepted: the problems the user accepted ({kind: [lines]});
    location: the directory the report is written to, for relative links; paired: the
    esc/esc_full_bits pairs figure 4 draws (results.ablation_pairs, same run), else taken from
    measured."""
    wide = workload_table(measured)
    pairs4 = measured if paired is None else paired
    wide4 = workload_table(pairs4) if len(pairs4) else wide.iloc[0:0]
    axes = list(axes)
    name = {key: f"{stem}_<x>" for key, stem in figure_names.items()}

    def by_size(title, render):
        """One table per x axis: title(size name) above render(size groups, size name)."""
        out = []
        for axis in axes:
            size_name = SIZE[axis][1]
            out += ["", f"**{title(size_name)}**", ""] + render(size_groups(wide, axis), size_name)
        return out
    labels = {**labels, ORACLE: "Oracle"}
    runs = sorted(rows["run"].unique())
    hand = list(results.TECHNIQUES)
    all_impls = list(results.FIGURE_IMPLS)
    gpu = measured.iloc[0]
    densities = [d for d, _ in workloads.DENSITIES if d in set(wide["density_label"])]
    distributions = sorted(wide["distribution"].unique(), key=lambda d: (d != "uniform", d))
    panel_sizes = sorted({int(mask.sum()) for _, mask in panel_groups(wide)})
    synthetic = wide["matrix"].str.startswith("synthetic").all()
    valid = int(measured["impl"].isin(all_impls).sum())
    L = []

    L += ["# SpMSpV benchmark statistics", "",
          f"- **Runs:** {', '.join(f'`{r}`' for r in runs)}, measured "
          f"{rows['timestamp'].min().replace('T', ' ')} to {rows['timestamp'].max().replace('T', ' ')}",
          f"- **GPU:** {gpu['gpu_name']} (compute capability {gpu['gpu_cc']}, {gpu['gpu_sms']} SMs); "
          f"revision {', '.join(f'`{r}`' for r in sorted(rows['revision'].unique()))}",
          f"- **Workloads:** {count(len(wide))} = {count(wide['matrix'].nunique())} "
          f"{'synthetic' if synthetic else 'SuiteSparse'} matrices (nnz(A) "
          f"{scientific(wide['nnz_a_num'].min())} to {scientific(wide['nnz_a_num'].max())}) × "
          f"{len(densities)} x densities ({', '.join(densities)}) × {len(distributions)} x "
          f"distributions ({', '.join(distributions)})" + selection_note(runs, metadata),
          f"- **Results:** {count(valid)} valid of {count(len(wide) * len(all_impls))} "
          f"({len(all_impls)} implementations × {count(len(wide))} workloads)",
          f"- **Figures:** `<figure>_<x>` for x in {', '.join(axes)}, in `<x>/overview/` and "
          f"`<x>/panels/` next to this report", ""]
    versions = recorded(runs, metadata, lambda m: m.get("versions"))
    if versions:
        L.insert(-1, "- **Versions:** " + "; ".join(
            ", ".join(f"{VERSION_NAMES.get(k, k)} {v}" for k, v in sorted(json.loads(value).items()))
            + (f" ({', '.join(value_runs)})" if len(versions) > 1 else "")
            for value, value_runs in versions.items()))

    bad = failed[failed["impl"].isin(all_impls)]
    not_run = {impl: int(wide[impl].isna().sum()) - int((bad["impl"] == impl).sum())
               for impl in all_impls}
    excluded = excluded_measurements(wide, failed, all_impls, labels)
    if len(bad) or any(not_run.values()) or accepted:
        L += ["**Missing, failed or accepted.** Each statistic uses the implementations with a "
              "valid result on a workload; the tables give any denominator that differs from the "
              f"totals. {count(len(excluded))} measurements are excluded; "
              "[Excluded measurements](#excluded-measurements) lists each with its reason.", ""]
        for (impl, status), group in bad.groupby(["impl", "status"], sort=False):
            examples = "; ".join(results.label(r) for r in group.head(3).to_dict("records"))
            L.append(f"- {labels[impl]}: {status.split(':')[0]} on {count(len(group))} workloads "
                     f"({examples})")
        for impl, k in not_run.items():
            if k > 0:
                L.append(f"- {labels[impl]}: not run on {count(k)} workloads")
        for kind, lines in (accepted or {}).items():
            if kind != "missing":
                L += [f"- accepted {kind}: {line}" for line in lines]
        L.append("")

    L += implementations_section(measured, runs, metadata, labels)
    L += methodology_section(runs, metadata)

    L += ["## Definitions", "",
          "- **Speedup** of X over Y: time(Y) / time(X); above 1 means X is faster. **Geomean:** "
          "geometric mean of per-workload ratios; every workload weighs equally.",
          f"- **Win:** the fastest valid result among the implementations compared. **Clear win:** "
          f"runner-up / winner ≥ {TIE}; otherwise a **near-tie win**. **Median winning speedup:** "
          f"the median runner-up / winner ratio over wins. Exact ties go to the implementation "
          f"listed first.",
          f"- **Pairwise outcomes:** faster (speedup > 1), clearly faster (≥ {TIE}), near tie "
          f"(between 1/{TIE} and {TIE}), clearly slower (≤ 1/{TIE}).",
          f"- **Implementations:** {words(len(hand)).capitalize()} **main techniques** "
          f"({', '.join(labels[i] for i in hand)}); the **ablation variant** "
          f"{', '.join(labels[i] for i in results.ABLATION_VARIANTS)}, which isolates ESC's "
          f"bit-width specialization and is compared only in the ablation statements (figure 4, "
          f"and against Nacho in figure 2), never in technique wins or the oracle; and the "
          f"**external baselines** {' and '.join(labels[i] for i in results.EXTERNAL_BASELINES)}.",
          f"- **Oracle:** per workload, the fastest valid result among the {words(len(hand))} "
          f"main techniques.",
          f"- **Panels** are x distribution × x density, as in the figures "
          f"({' or '.join(map(count, panel_sizes))} workloads each). **Size bins** are decades of "
          f"{' or '.join(SIZE[a][1] for a in axes)}, [10ᵏ, 10ᵏ⁺¹), matching the figures' x axes.",
          f"- The {round((TIE - 1) * 100)}% threshold is descriptive, not a significance test. "
          f"Percentages have one decimal and ratios two. **\\*** marks a geomean over fewer than "
          f"{SMALL_GROUP} workloads, with its sample size n; interpret it with caution.", ""]

    L += ["## Key findings", ""]
    L += table(["Figure", "Most wins", "Geomean speedup"], [
        [f"1 — Main techniques (all {words(len(hand))})",
         most_wins(wide, hand, labels), "–"],
        ["2 — Nacho vs. ESC (optimized)", most_wins(wide, ["esc", "nacho"], labels),
         f"{labels['esc']} over Nacho: {ratio(geomean(wide['nacho'] / wide['esc']))}"],
        ["3 — Nacho and cuSPARSE vs. the oracle",
         most_wins(wide, [ORACLE, "nacho", "cusparse"], labels),
         f"Oracle over Nacho: {ratio(geomean(wide['nacho'] / wide[ORACLE]))}; over cuSPARSE: "
         f"{ratio(geomean(wide['cusparse'] / wide[ORACLE]))}"],
        ["4 — Ablation: ESC bit width", most_wins(wide4, ["esc", "esc_full_bits"], labels),
         f"{labels['esc']} over {labels['esc_full_bits']}: "
         f"{ratio(geomean(wide4['esc_full_bits'] / wide4['esc']))}"],
        ["5 — Hash variants", most_wins(wide, list(results.HASH_VARIANTS), labels), "–"],
    ], left=3)
    L.append("")

    # Figure 1: the main techniques.
    L += [f"## Figure 1 — Main techniques (`{name['techniques']}`)", "",
          f"Note under the figure: *{omitted_note(wide, labels)}*", "", "**Wins.**", ""]
    L += wins_table(wide, hand, labels)
    L += ["", "**Win percentage per panel.**", ""]
    L += win_share_table(wide, hand, panel_groups(wide), ["Distribution", "x density"], labels,
                         workload_counts=False)
    L += by_size(lambda n: f"Win percentage by {n}.",
                 lambda g, n: win_share_table(wide, hand, g, [n], labels))
    L += ["", "**Geomean slowdown relative to the fastest technique, per panel.** "
          "Each runtime is divided by the fastest valid runtime on its workload, so 1.00× means "
          "always the fastest (up to rounding); lower is better. This shows how close one fixed "
          "choice comes to choosing the best implementation per workload.", ""]
    L += slowdown_table(wide, hand, labels) + [""]

    # Figure 2, with ESC (full-width), which the figure does not draw.
    nacho_pair = [("esc", "nacho"), ("esc_full_bits", "nacho")]
    L += [f"## Figure 2 — Nacho vs. ESC (optimized) (`{name['nacho_vs_esc']}`)", "",
          "Both expand, radix sort and reduce; Implementations lists their configurations. "
          f"The ablation variant {labels['esc_full_bits']} (not drawn) shows how much of the "
          f"advantage over Nacho remains without the bit-width optimization.", "",
          f"Note under the figure: *{figure2_note(wide, labels)}*", "",
          "**Speedup over Nacho.** For each pair, faster, clearly faster and clearly slower are "
          "the win, clear-win and loss shares.", ""]
    L += pairwise_table(wide, nacho_pair, labels)
    L += ["", "**Geomean speedup per panel.**", ""]
    L += pairwise_by(wide, nacho_pair, panel_groups(wide), labels, ["Distribution", "x density"])
    L += by_size(lambda n: f"Geomean speedup by {n}.",
                 lambda g, n: pairwise_by(wide, nacho_pair, g, labels)) + [""]

    # Figure 3.
    oracle_pairs = [(ORACLE, "nacho"), (ORACLE, "cusparse"), ("nacho", "cusparse")]
    L += [f"## Figure 3 — Nacho and cuSPARSE vs. the oracle (`{name['best']}`)", "",
          f"Note under the figure: *{oracle_note(labels)}*", "", "**Wins.**", ""]
    L += wins_table(wide, [ORACLE, "nacho", "cusparse"], labels)
    L += ["", "**Pairwise speedups.**", ""] + pairwise_table(wide, oracle_pairs, labels)
    L += ["", "**Geomean speedup per panel.**", ""]
    L += pairwise_by(wide, oracle_pairs, panel_groups(wide), labels,
                     ["Distribution", "x density"]) + [""]

    # Figure 4, the ablation, on the pairs the figure draws, with the recorded policy's sorting paths.
    bits_pair = [("esc", "esc_full_bits")]
    winner, _ = wins(wide4, ["esc", "esc_full_bits"])
    panel_rows = []
    for (distribution, density), mask in panel_groups(wide4):
        in_panel = mask.loc[winner.index]
        panel_rows.append([distribution, density,
                           pct(100 * (winner[in_panel] == "esc").sum() / max(1, in_panel.sum())),
                           geomean_cell(wide4.loc[mask, "esc_full_bits"] / wide4.loc[mask, "esc"])])
    L += [f"## Figure 4 — Ablation: ESC bit width (`{name['esc_bitwidth']}`, `{name['esc_speedup']}`)",
          "",
          f"{labels['esc']} radix sorts {end_bits(pairs4, metadata, 'esc')} of each key; "
          f"{labels['esc_full_bits']} sorts {end_bits(pairs4, metadata, 'esc_full_bits')}. "
          f"Nothing else differs. Both are taken from the same run for every workload.", "",
          f"**Speedup of {labels['esc']} over {labels['esc_full_bits']}.**", ""]
    L += pairwise_table(wide4, bits_pair, labels)
    L += ["", "**Wins and geomean speedup per panel.**", ""]
    L += table(["Distribution", "x density", f"{labels['esc']} wins", "Geomean speedup"],
               panel_rows, left=2) + [""]
    policy, reason, studied = sort_policy(sorted(pairs4["run"].unique()), metadata)
    L += radix_section(wide4, policy, labels, location, studied) if policy else [reason, ""]

    # Figure 5, with the one-pass vs. two-pass comparison.
    hash_impls = list(results.HASH_VARIANTS)
    L += [f"## Figure 5 — Hash variants (`{name['hash_variants']}`)", "", "**Wins.**", ""]
    L += wins_table(wide, hash_impls, labels)
    L += ["", "**Win percentage per panel.**", ""]
    L += win_share_table(wide, hash_impls, panel_groups(wide), ["Distribution", "x density"],
                         labels, workload_counts=False)
    L += by_size(lambda n: f"Win percentage by {n}.",
                 lambda g, n: win_share_table(wide, hash_impls, g, [n], labels))
    L += ["", f"**{labels[HASH_PAIR[0]]} over {labels[HASH_PAIR[1]]}.**", ""]
    L += pairwise_table(wide, [HASH_PAIR], labels)
    L += ["", "**Geomean speedup by x density** (x distributions pooled).", ""]
    L += pairwise_by(wide, [HASH_PAIR], density_groups(wide), labels)
    L += by_size(lambda n: f"Geomean speedup by {n}.",
                 lambda g, n: pairwise_by(wide, [HASH_PAIR], g, labels))
    L.append("")

    # Pairwise comparisons.
    L += ["## Pairwise comparisons", "", "Each main technique against the technique it extends.", ""]
    L += pairwise_table(wide, PAIRS, labels)
    L += ["", "**Geomean speedup by x density** (x distributions pooled).", ""]
    L += pairwise_by(wide, PAIRS, density_groups(wide), labels)
    L += by_size(lambda n: f"Geomean speedup by {n}.",
                 lambda g, n: pairwise_by(wide, PAIRS, g, labels))

    # Every excluded measurement, with its reason.
    if excluded:
        L += ["", "## Excluded measurements", "",
              "Implementations without a valid result on a workload, which every statistic above "
              "leaves out for that workload.", ""]
        L += table(["Implementation", "Workload", "Reason"],
                   [[impl, name, reason.replace("|", "/")] for impl, name, reason in excluded],
                   left=3)
    return "\n".join(L) + "\n"


def write(path, *args, **kwargs):
    """Write report(*args, **kwargs) to path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report(*args, location=path.parent, **kwargs))
    print(f"Saved statistics: {path}")
