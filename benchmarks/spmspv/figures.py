"""The five SpMSpV figures and their statistics report, drawn from bench.py results (nothing is
rerun).

    python benchmarks/spmspv/figures.py RUN_DIR          # one run: RUN_DIR/figures
    python benchmarks/spmspv/figures.py RUN_A RUN_B      # merged: merged/RUN_A+RUN_B/figures
    python benchmarks/spmspv/figures.py                  # every run: merged/all_runs/figures
    python benchmarks/spmspv/figures.py RUN_DIR --x W --density 1% --distribution uniform

Output goes to --out, or by default to RUN_DIR/figures for one run and to
RESULTS_ROOT/merged/<runs>/figures for several (<runs>: the sorted run names joined by "+", or,
beyond MERGED_NAME_RUNS runs, the first and last names, the run count and a short hash), so a
merge never writes into one run's folder. For each x axis (--x: nnz(A) and/or W, the number of
contributions):

    <figures>/<x>/overview/<figure>_<x>.pdf, .eps   the grid of all panels
    <figures>/<x>/panels/<figure>_<x>_panels.pdf     one page per panel
    <figures>/<x>/selection.txt                      what was plotted, from which runs
    <figures>/win_stats.md                           the statistics report (stats.py), all axes

Implementations are main techniques (results.TECHNIQUES), the ablation variant ESC (full-width)
(results.ABLATION_VARIANTS) or external baselines (results.EXTERNAL_BASELINES); technique
comparisons and the oracle use only the main techniques, and the ablation is figure 4.

The figures (FIGURES), each a grid of log-log runtime scatters, one row per x distribution and
one column per x density, every implementation of a workload at that workload's x:
1_techniques     the main techniques but HASH-ESC (two-pass) (results.FIGURE1); a note gives
                 its wins among all of them.
2_nacho_vs_esc   Nacho's generated ESC against ESC (optimized), on workloads with both; a note
                 gives how often the ablation variant ESC (full-width), not drawn, is faster.
3_best           Nacho, cuSPARSE and the oracle: per workload, the fastest main technique, in
                 one colour whichever won.
4_esc_bitwidth   the ablation: ESC (optimized: radix sort over the bits of m - 1) against ESC
                 (full-width: all 32 bits), on workloads where both succeeded in the same run
                 (results.ablation_pairs); --bitwidth-ymax caps its y axis.
4_esc_speedup    the same pairs as full-width time / optimized time, on a linear axis. With the
                 run's radix sort policy (stats.sort_policy), large-input-path dots are coloured
                 by the number of radix passes the optimized sort needs, single-block dots are
                 grey and, on the W axis, the single-block region is shaded.
5_hash_variants  HASH-ESC (one-pass), HASH-ESC (two-pass) and HASH-DENSE (results.HASH_VARIANTS).
Axis limits come from the data and are shared by all panels and panel pages.

The selection (results.py: newest successful measurement per workload and implementation, unless
--select IMPL=RUN) is checked first (results.check); on any problem nothing is drawn and the exit
status is 1, except for the kinds accepted with --allow-missing, --allow-mixed-runs or
--allow-mixed-settings, which are recorded in selection.txt and the report.
"""

import argparse
import hashlib
import sys
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # benchmarks/: config, common
from common import plotter  # noqa: E402  (also applies the other Nacho figures' rcParams)
import results  # noqa: E402
import stats  # noqa: E402
import workloads  # noqa: E402

# label, color, marker: one per implementation, the same in every figure.
STYLE = {"esc": ("ESC (optimized)", "#332288", "o"),
         "hash_esc_one_pass": ("HASH-ESC (one-pass)", "#AA4499", "s"),
         "hash_esc_two_pass": ("HASH-ESC (two-pass)", "#88CCEE", "P"),
         "hash_dense": ("HASH-DENSE", "#117733", "v"),
         "dense": ("DENSE", "#CC6677", "^"),
         "nacho": ("Nacho", plotter.SERIES_COLORS["Nacho"], "."),
         "cusparse": ("cuSPARSE", plotter.SERIES_COLORS["cuSPARSE"], ".")}
# Figure 3: the oracle series, one color whichever implementation won.
BEST_STYLE = ("#882255", ".")
# Figure 4: optimized ESC keeps ESC's color and marker from figure 1.
ABLATION_STYLE = {"esc": ("ESC (optimized)", *STYLE["esc"][1:]),
                  "esc_full_bits": ("ESC (full-width)", "#44AA99", "D")}
# Every implementation's label, as the figures and the statistics report name it.
LABELS = {**{impl: style[0] for impl, style in STYLE.items()},
          "esc_full_bits": ABLATION_STYLE["esc_full_bits"][0]}
X_AXIS = {"nnz": ("nnz_a_num", "nnz(A)"), "W": ("W_num", "W (contributions)")}
# Output file names, without the "_<x>" suffix (and "_panels.pdf" for panels), in figure order.
FIGURES = {"techniques": "1_techniques", "nacho_vs_esc": "2_nacho_vs_esc", "best": "3_best",
           "esc_bitwidth": "4_esc_bitwidth", "esc_speedup": "4_esc_speedup",
           "hash_variants": "5_hash_variants"}
# Panel pages: legend labels longer than this are wrapped.
LEGEND_WRAP = 40
# White space (inches) around each saved figure: SIDE_PAD left and right, PAD above and below.
SIDE_PAD = 0.25
PAD = 0.02
# A merge of more runs than this is named by its first and last run, not every run.
MERGED_NAME_RUNS = 3
DENSITY_ORDER = [label for label, _ in workloads.DENSITIES]


def text(s):
    """s, with % escaped when matplotlib typesets with LaTeX."""
    return s.replace("%", r"\%") if matplotlib.rcParams["text.usetex"] else s


def workload_table(measured, x_column):
    """One row per workload: its panel (distribution, density), x and each implementation's ms."""
    wide = measured.pivot_table(index=results.WORKLOAD_KEY, columns="impl", values="ms",
                                aggfunc="first")
    wide = wide.join(measured.groupby(results.WORKLOAD_KEY)[[x_column]].first()).reset_index()
    wide["distribution"] = [f"Zipf $\\alpha$={alpha}" if dist == "zipf" else dist
                            for dist, alpha in zip(wide["x_distribution"], wide["x_alpha"])]
    wide["x"] = wide[x_column]
    return wide


def panels(wide):
    rows = sorted(wide["distribution"].unique(), key=lambda d: (d != "uniform", d))
    columns = sorted(wide["density_label"].unique(), key=DENSITY_ORDER.index)
    return rows, columns


def draw_series(ax, sub, size, impls):
    for impl in impls:
        if impl in sub and sub[impl].notna().any():
            label, color, marker = STYLE[impl]
            keep = sub[impl].notna()
            ax.scatter(sub["x"][keep], sub[impl][keep], label=label, color=color, marker=marker,
                       s=size, alpha=0.7, linewidths=0)


def draw_techniques(ax, sub, size):
    draw_series(ax, sub, size, results.FIGURE1)


def draw_hash_variants(ax, sub, size):
    draw_series(ax, sub, size, results.HASH_VARIANTS)


def draw_best(ax, sub, size, best_label):
    draw_series(ax, sub, size, ("nacho", "cusparse"))
    techniques = [impl for impl in results.TECHNIQUES if impl in sub]  # the oracle's choices
    if not techniques:
        return
    times = sub[techniques]
    has_best = times.notna().any(axis=1)
    if has_best.any():
        color, marker = BEST_STYLE
        ax.scatter(sub["x"][has_best], times[has_best].min(axis=1), label=best_label,
                   color=color, marker=marker, s=size, alpha=0.7, linewidths=0)


HEAD_TO_HEAD = ("nacho", "esc")  # figure 2
HEAD_TO_HEAD_STYLE = {"nacho": ("Nacho (generated ESC)", STYLE["nacho"][1], "o"),
                      "esc": ("ESC (optimized)", *STYLE["esc"][1:])}


def draw_head_to_head(ax, sub, size):
    # Our ESC above Nacho (zorder); both translucent so overlapping points mix colors.
    for impl in HEAD_TO_HEAD:
        label, color, marker = HEAD_TO_HEAD_STYLE[impl]
        ax.scatter(sub["x"], sub[impl], label=label, color=color, marker=marker,
                   s=size, alpha=0.35, linewidths=0, zorder=2 if impl == "esc" else 1)


SPEEDUP_LABEL = f"{ABLATION_STYLE['esc'][0]} over {ABLATION_STYLE['esc_full_bits'][0]}"


# Figure 4's speedup view: one colour per number of large-input radix passes the optimized sort
# needs (with 8-bit passes: 1–8, 9–16, 17–24 and 25–32 key bits); colour-blind-safe, and fixed per
# pass count so it is the same in every run.
SPEEDUP_COLORS = ["#66CCEE", "#EE6677", "#4477AA", "#228833", "#CCBB44", "#AA3377"]
SPEEDUP_MARKER_SCALE = 3


def speedup_groups(policy):
    """[(low bits, high bits, colour)] per pass count of the policy's large-input sort; None
    without a policy."""
    if policy is None:
        return None
    return [(low, high, SPEEDUP_COLORS[(k - 1) % len(SPEEDUP_COLORS)]) for k, low, high in
            stats.width_groups(int(policy["large_input_radix_bits"]), stats.key_width(policy))]


SINGLE_BLOCK_COLOR = "0.6"     # grey: the single-block path, whatever the key width
SINGLE_BLOCK_SHADE = "0.93"    # the single-block region of the W axis


def speedup_drawer(policy, axis, table):
    """draw(ax, sub, size) for figure 4's speedup view: ESC (full-width) time / ESC (optimized)
    time per workload and a dashed line at 1×. With the run's sort policy, dots on the
    large-input path (e.g. Onesweep) are coloured by how many of its radix passes the optimized
    sort needs (one colour per pass count), dots on the single-block path are grey, and on the W
    axis the single-block region is shaded; the corner gives each colour's geomean. Without a
    policy, one colour and the panel's geomean. table is the whole figure's data: the legend lists,
    in pass order, the groups that occur anywhere in it."""
    _, color, default_marker = ABLATION_STYLE["esc"]
    groups = speedup_groups(policy)
    if groups is not None:
        limit = int(policy["single_block_max_items"])
        table_single = table["W_value"] <= limit
        present = {k for k, (low, high, _) in enumerate(groups, start=1)
                   if ((table["key_bits"] >= low) & (table["key_bits"] <= high) & ~table_single).any()}
        any_single = bool(table_single.any())

    def corner(ax, entries):
        """Geomeans stacked in the top-left corner, each in its group's colour."""
        for i, (text_, text_color) in enumerate(entries):
            ax.text(0.03, 0.95 - 0.13 * i, text_, transform=ax.transAxes, ha="left", va="top",
                    fontsize="x-small", color=text_color,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none",
                              alpha=0.8))

    def draw(ax, sub, size):
        ax.axhline(1.0, color="0.3", linestyle="--", linewidth=0.8, zorder=0)
        if groups is None:
            ax.scatter(sub["x"], sub["speedup"], label=SPEEDUP_LABEL, color=color,
                       marker=default_marker, s=size, alpha=0.35, linewidths=0)
            if sub["speedup"].notna().any():
                corner(ax, [(f"geomean {stats.geomean(sub['speedup']):.2f}×", "0.2")])
            return
        large = "Onesweep" if policy["large_input_algorithm"] == "onesweep" else "Multi-pass"
        single = sub["W_value"] <= limit
        bigger = size * SPEEDUP_MARKER_SCALE
        if axis == "W":
            ax.axvspan(1e-3, limit, color=SINGLE_BLOCK_SHADE, zorder=-1, linewidth=0)
        entries = []
        # Legend entries first, in a fixed order: the pass groups that occur, then single-block.
        for k, (low, high, group_color) in enumerate(groups, start=1):
            if k in present:
                ax.scatter([], [], color=group_color, marker="o", s=size,
                           label=f"{large}, {low}–{high} key bits ({k} of {len(groups)} passes)")
        if any_single:
            ax.scatter([], [], color=SINGLE_BLOCK_COLOR, marker="o", s=size,
                       label=f"Single-block sort, W ≤ {limit:,}")
        ax.scatter(sub["x"][single], sub["speedup"][single], color=SINGLE_BLOCK_COLOR, marker="o",
                   s=bigger, alpha=0.5, linewidths=0)
        for low, high, group_color in groups:
            group = (sub["key_bits"] >= low) & (sub["key_bits"] <= high) & ~single
            if group.any():
                ax.scatter(sub["x"][group], sub["speedup"][group], color=group_color,
                           marker="o", s=bigger, alpha=0.5, linewidths=0)
                entries.append((f"{stats.geomean(sub['speedup'][group]):.2f}×", group_color))
        if single.any():
            entries.append((f"{stats.geomean(sub['speedup'][single]):.2f}×", "0.45"))
        corner(ax, entries)
    return draw


def speedup_limits(values):
    """A linear y range around 1× that holds every speedup."""
    values = np.asarray([v for v in values if np.isfinite(v) and v > 0])
    low, high = (values.min(), values.max()) if values.size else (1.0, 1.0)
    return (min(0.95, low * 0.97), max(1.05, high * 1.03))


def draw_ablation(ax, sub, size):
    # Optimized above full-width (zorder); both translucent so overlapping points mix colors.
    for impl, (label, color, marker) in ABLATION_STYLE.items():
        ax.scatter(sub["x"], sub[impl], label=label, color=color, marker=marker,
                   s=size, alpha=0.35, linewidths=0, zorder=2 if impl == "esc" else 1)


def style_axes(ax, xlim, ylim, linear_y=False):
    """Log-log axes; with linear_y, a linear y axis of ratios (1.2×) instead."""
    ax.set_xscale("log")
    ax.set_yscale("linear" if linear_y else "log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    for axis in (ax.xaxis,) if linear_y else (ax.xaxis, ax.yaxis):
        axis.set_major_locator(ticker.LogLocator(base=10.0))
        axis.set_major_formatter(ticker.LogFormatterMathtext(base=10.0))
        axis.set_minor_locator(ticker.NullLocator())
    if linear_y:
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f×"))
    ax.grid(True)


def limits(values):
    values = np.asarray([v for v in values if np.isfinite(v) and v > 0])
    if values.size == 0:
        return (1, 10)
    return (values.min() / 1.5, values.max() * 1.5)


def padded_box(fig):
    """The figure's tight bounding box (inches), widened by SIDE_PAD on each side and PAD above
    and below, so every figure has the same margins whatever its notes' width."""
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    return Bbox.from_extents(box.x0 - SIDE_PAD, box.y0 - PAD, box.x1 + SIDE_PAD, box.y1 + PAD)


def save(fig, out, name):
    for extension in plotter.FIGURE_FORMATS:
        path = out / f"{name}.{extension}"
        fig.savefig(path, format=extension, bbox_inches=padded_box(fig))
        print(f"Saved figure: {path}")
    plt.close(fig)


def legend_above(ax, markerscale=5):
    """The legend in a band above the axes, so it never covers data (as in the other Nacho
    runtime scatters): as many columns, up to three, as fit within the page's width, measured
    once drawn; a label longer than LEGEND_WRAP characters is wrapped onto further lines."""
    handles, labels = ax.get_legend_handles_labels()
    if not labels:
        return None
    labels = [textwrap.fill(label, LEGEND_WRAP) for label in labels]
    fig = ax.figure
    width = fig.bbox.width
    for ncol in range(min(len(labels), 3), 0, -1):
        legend = ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.02),
                           ncol=ncol, borderaxespad=0, markerscale=markerscale)
        fig.canvas.draw()
        if ncol == 1 or legend.get_window_extent().width <= width:
            return legend


def label_above(fig, ax, legend, label):
    """label centred above the legend band (or above the axes, for a panel with no data)."""
    fig.canvas.draw()
    box = (legend or ax).get_window_extent().transformed(fig.transFigure.inverted())
    fig.text((box.x0 + box.x1) / 2, box.y1 + 0.03, label, ha="center", va="bottom")


def note_hidden(ax, sub, plotted, ymax):
    """With a y cap, the number of points of sub above it, written in the panel's corner."""
    hidden = int((sub[plotted] > ymax).to_numpy().sum()) if ymax else 0
    if hidden:
        ax.text(0.98, 0.04, f"{hidden} above {ymax:g} ms not shown", transform=ax.transAxes,
                ha="right", va="bottom", fontsize="x-small")


def figure(wide, draw, impls, name, x_label, out, ymax=None, note=None, y_label="Runtime (ms)",
           ylim=None, linear_y=False):
    """The grid figure in out/overview/ (EPS and PDF), and every panel on its own page of
    out/panels/<name>_panels.pdf, on shared limits; ymax caps the y axis, and each panel then says
    how many of its points lie above it; note is a line of text under the grid and under every
    panel page. ylim fixes the y range; linear_y draws a linear y axis of ratios."""
    plotted = [c for c in impls if c in wide]
    if not plotted or wide[plotted].notna().to_numpy().sum() == 0:
        print(f"{name}: nothing to plot")
        return
    rows, columns = panels(wide)
    has_any = wide[plotted].notna().any(axis=1)
    xlim = limits(wide["x"][has_any])
    ylim = ylim or limits(wide[plotted].to_numpy().ravel())
    if ymax:
        ylim = (min(ylim[0], ymax / 10), ymax)

    fig, axes = plt.subplots(len(rows), len(columns), squeeze=False, sharex=True, sharey=True,
                             figsize=(2.1 * len(columns) + 0.4, 1.5 * len(rows) + 0.4))
    handles = {}
    for r, distribution in enumerate(rows):
        for c, density in enumerate(columns):
            ax = axes[r][c]
            sub = wide[(wide["distribution"] == distribution) & (wide["density_label"] == density)]
            draw(ax, sub, 3)
            style_axes(ax, xlim, ylim, linear_y)
            note_hidden(ax, sub, plotted, ymax)
            ax.set_title(text(f"{distribution}, x = {density}"))
            if r == len(rows) - 1:
                ax.set_xlabel(x_label)
            if c == 0:
                ax.set_ylabel(y_label)
            for handle, label in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(label, handle)
    fig.legend(handles.values(), handles.keys(), loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=min(len(handles), 5), markerscale=3, frameon=False)
    fig.tight_layout()
    if note:
        # One sentence per line, so the note is no wider than the panels.
        fig.text(0.5, -0.01, note.replace(". ", ".\n"), ha="center", va="top", fontsize="small")
    (out / "overview").mkdir(parents=True, exist_ok=True)
    save(fig, out / "overview", name)

    (out / "panels").mkdir(parents=True, exist_ok=True)
    path = out / "panels" / f"{name}_panels.pdf"
    with PdfPages(path) as pdf:
        for distribution in rows:
            for density in columns:
                sub = wide[(wide["distribution"] == distribution) & (wide["density_label"] == density)]
                fig, ax = plt.subplots(figsize=(3.33, 1.15))
                draw(ax, sub, 2)
                style_axes(ax, xlim, ylim, linear_y)
                note_hidden(ax, sub, plotted, ymax)
                ax.set_xlabel(x_label)
                ax.set_ylabel(y_label)
                label_above(fig, ax, legend_above(ax), text(f"{distribution}, x = {density}"))
                if note:
                    # Just under the x label, wrapped to the page's width.
                    ax.annotate(textwrap.fill(note, 75), xy=(0.5, 0), xycoords=ax.xaxis.label,
                                xytext=(0, -3), textcoords="offset points", ha="center",
                                va="top", fontsize="x-small")
                pdf.savefig(fig, bbox_inches=padded_box(fig))
                plt.close(fig)
    print(f"Saved figure: {path} ({len(rows) * len(columns)} pages)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="*", help="run directories or results.csv files (default: all runs)")
    p.add_argument("--x", default=",".join(X_AXIS),
                   help=f"comma-separated x axes from {list(X_AXIS)}, each drawn into its own "
                        f"<figures>/<x>/ (default: all of them)")
    p.add_argument("--bitwidth-ymax", type=float, metavar="MS", default=None,
                   help="optional top of figure 4's runtime axis, in milliseconds; points above "
                        "it are counted on their panels and in selection.txt (default: the data)")
    p.add_argument("--density", help="comma-separated densities to plot (default: all)")
    p.add_argument("--distribution", help="comma-separated x distributions to plot (default: all)")
    p.add_argument("--select", action="append", metavar="IMPL=RUN",
                   help="take IMPL's measurements from RUN (repeatable)")
    p.add_argument("--gpu", help="the GPU configuration to use, when runs span several")
    p.add_argument("--out", type=Path,
                   help="the figures directory (default: RUN_DIR/figures for one run, "
                        "RESULTS_ROOT/merged/<runs>/figures for several)")
    p.add_argument("--allow-missing", action="store_true",
                   help="draw even if an implementation is missing on some workloads")
    p.add_argument("--allow-mixed-runs", action="store_true",
                   help="draw even if one workload's implementations come from different runs")
    p.add_argument("--allow-mixed-settings", action="store_true",
                   help="draw even if the runs recorded different settings, or some recorded none")
    args = p.parse_args(argv)
    unknown = set(args.x.split(",")) - set(X_AXIS)
    if unknown:
        p.error(f"unknown x axis {sorted(unknown)}; choose from {list(X_AXIS)}")

    rows = results.load(args.paths, gpu=args.gpu)
    if args.density:
        rows = rows[rows["density_label"].isin(args.density.split(","))]
    if args.distribution:
        rows = rows[rows["x_distribution"].isin(args.distribution.split(","))]
    prefer = results.parse_prefer(args.select)
    measured, failed = results.select(rows, prefer)
    if measured.empty:
        raise SystemExit("no successful measurements to plot")
    metadata = results.run_metadata(args.paths)
    problems = results.check(rows, measured, prefer, metadata)
    accepted = {"missing": args.allow_missing, "mixed": args.allow_mixed_runs,
                "settings": args.allow_mixed_settings}
    fatal = {kind: lines for kind, lines in problems.items() if not accepted.get(kind)}
    if fatal:
        print(f"figures.py: no figures drawn ({', '.join(sorted(set(rows['run'])))}):",
              file=sys.stderr)
        for kind, lines in fatal.items():
            print(f"\n{kind}: {results.PROBLEMS[kind]}", file=sys.stderr)
            for line in lines:
                print(f"  {line}", file=sys.stderr)
        sys.exit(1)
    # Problems the user accepted are printed and recorded in selection.txt.
    flags = {"missing": "--allow-missing", "mixed": "--allow-mixed-runs",
             "settings": "--allow-mixed-settings"}
    notes = [f"ACCEPTED {kind} ({flags[kind]}): {line}"
             for kind, lines in problems.items() for line in lines]
    out = args.out if args.out is not None else default_out(args.paths)
    axes = args.x.split(",")
    paired, pair_lines = results.ablation_pairs(rows, prefer)
    for x in axes:
        draw_axis(args, rows, measured, failed, paired, pair_lines, x, out / x, notes, metadata)
    stats.write(out / "win_stats.md", rows, measured, failed, metadata, LABELS, FIGURES, axes,
                accepted=problems, paired=paired)


def default_out(paths):
    """The figures directory for the runs named by paths (see the module docstring): the run's
    own figures/ for one run, RESULTS_ROOT/merged/<runs>/figures for several, and
    RESULTS_ROOT/merged/all_runs/figures when no runs are named."""
    if not paths:
        return results.RESULTS_ROOT / "merged" / "all_runs" / "figures"
    run_dirs = sorted({file.parent.resolve() for file in results.result_files(paths)})
    if len(run_dirs) == 1:
        return run_dirs[0] / "figures"
    names = [run.name for run in run_dirs]
    if len(names) <= MERGED_NAME_RUNS:
        merged = "+".join(names)
    else:
        digest = hashlib.sha1("\n".join(names).encode()).hexdigest()[:8]
        merged = f"{names[0]}..{names[-1]}_{len(names)}runs_{digest}"
    return results.RESULTS_ROOT / "merged" / merged / "figures"


def draw_axis(args, rows, measured, failed, paired, pair_lines, x, out, notes, metadata):
    """All figures with x on the x axis and selection.txt, in out (= <figures>/<x>). paired,
    pair_lines: results.ablation_pairs(); notes: the problems the user accepted, recorded in
    selection.txt; metadata: results.run_metadata(), for figure 4's sort policy."""
    x_column, x_label = X_AXIS[x]
    compared = results.EXTERNAL_BASELINES + results.TECHNIQUES  # figures 1, 2 and 3
    main_measured = measured[measured["impl"].isin(compared)]
    wide = workload_table(main_measured, x_column) if len(main_measured) else None
    hash_measured = measured[measured["impl"].isin(results.HASH_VARIANTS)]
    hash_wide = workload_table(hash_measured, x_column) if len(hash_measured) else None
    # The statistics' view of the same selection: the figure notes and figure 3's oracle.
    table = stats.workload_table(measured)
    omitted_note = stats.omitted_note(table, LABELS)

    lines = [f"runs: {', '.join(sorted(rows['run'].unique()))}"]
    zero = measured.groupby(results.WORKLOAD_KEY)[x_column].first()
    if (zero <= 0).any():
        lines.append(f"{int((zero <= 0).sum())} workloads have {x_label} = 0 and cannot be "
                     f"drawn on its log axis; they are in the statistics")
    lines += list(notes)
    lines += results.report(measured, failed)
    lines += results.nacho_control(rows)
    if wide is not None:
        lines.append(f"workloads plotted (figures 1 and 3): {len(wide)}")
        for impl in compared:
            missing = len(wide) - (int(wide[impl].notna().sum()) if impl in wide else 0)
            if missing:
                lines.append(f"  {impl} missing on {missing} of {len(wide)} workloads")
        best_label = stats.oracle_label(table)
        lines.append(f"figure 3 series: {best_label}")
        winner, _ = stats.wins(table, results.TECHNIQUES)
        lines.append("  fastest main technique per workload: "
                     + ", ".join(f"{LABELS[i]} {int((winner == i).sum())}"
                                 for i in results.TECHNIQUES))
        lines.append(f"figure 1 note: {omitted_note}")
        head = (wide[wide[list(HEAD_TO_HEAD)].notna().all(axis=1)]
                if all(i in wide for i in HEAD_TO_HEAD) else wide.iloc[0:0])
        lines.append(f"figure 2 ({FIGURES['nacho_vs_esc']}): {len(head)} workloads with both "
                     f"Nacho and ESC"
                     + (f"; {len(wide) - len(head)} left out (one of them not measured)"
                        if len(head) < len(wide) else ""))
        if len(head):
            esc_faster = int((head["esc"] < head["nacho"]).sum())
            lines.append(f"  faster: ESC (optimized) on {esc_faster}, Nacho on {len(head) - esc_faster}")
            lines.append(f"figure 2 note: {stats.figure2_note(table, LABELS)}")
    else:
        lines.append(f"figures 1, 2 and 3: skipped, no successful {', '.join(compared)} "
                     f"measurements")
    if hash_wide is not None:
        counts = {i: int(hash_wide[i].notna().sum()) if i in hash_wide else 0
                  for i in results.HASH_VARIANTS}
        lines.append(f"figure 5 ({FIGURES['hash_variants']}): {len(hash_wide)} workloads; "
                     f"measured: "
                     + ", ".join(f"{STYLE[i][0]} {n}" for i, n in counts.items()))
    else:
        lines.append(f"figure 5 ({FIGURES['hash_variants']}): skipped, no successful "
                     f"{', '.join(results.HASH_VARIANTS)} measurements")
    lines += pair_lines
    ablation_name = f"{FIGURES['esc_bitwidth']}_{x}"
    ablation = None
    if not paired.empty:
        ablation = workload_table(paired, x_column)
        assert ablation[list(ABLATION_STYLE)].notna().all(axis=None), "unpaired workload"
        if args.bitwidth_ymax:
            above = (ablation[list(ABLATION_STYLE)] > args.bitwidth_ymax).sum()
            lines.append(f"figure 4 y axis capped at {args.bitwidth_ymax:g} ms; not shown: "
                         + ", ".join(f"{ABLATION_STYLE[i][0]} {int(above[i])}"
                                     for i in ABLATION_STYLE))
    else:
        stale = sorted(path.name for path in (out / "overview").glob(f"{ablation_name}*"))
        lines.append(f"figure 4 ({ablation_name}): skipped, no workload has esc and esc_full_bits "
                     f"measured successfully in the same run (run bench.py --impl esc,esc_full_bits)"
                     + (f"; {out / 'overview'} still holds {len(stale)} {ablation_name}* files from an "
                        f"earlier invocation" if stale else ""))

    out.mkdir(parents=True, exist_ok=True)
    print("\n".join(lines))
    (out / "selection.txt").write_text("\n".join(lines) + "\n")

    if wide is not None:
        figure(wide, draw_techniques, list(results.FIGURE1),
               f"{FIGURES['techniques']}_{x}", x_label, out, note=omitted_note)
        if len(head):
            figure(head, draw_head_to_head, list(HEAD_TO_HEAD),
                   f"{FIGURES['nacho_vs_esc']}_{x}", x_label, out,
                   note=stats.figure2_note(table, LABELS))
        else:
            print(f"{FIGURES['nacho_vs_esc']}_{x}: skipped, no workload has both Nacho "
                  f"and ESC")
        figure(wide, lambda ax, sub, size: draw_best(ax, sub, size, best_label),
               list(compared), f"{FIGURES['best']}_{x}", x_label, out,
               note=stats.oracle_note(LABELS))
    if ablation is not None:
        figure(ablation, draw_ablation, list(ABLATION_STYLE), ablation_name, x_label, out,
               ymax=args.bitwidth_ymax)
        ablation["speedup"] = ablation["esc_full_bits"] / ablation["esc"]
        esc_rows = paired[paired["impl"] == "esc"].set_index(results.WORKLOAD_KEY)
        index = ablation.set_index(results.WORKLOAD_KEY).index
        ablation["key_bits"] = pd.to_numeric(esc_rows["radix_bits"], errors="coerce").reindex(index).to_numpy()
        ablation["W_value"] = esc_rows["W_num"].reindex(index).to_numpy()
        policy, reason, _ = stats.sort_policy(sorted(paired["run"].unique()), metadata)
        marks = ("Corner: geomean per colour"
                 + ("; shaded: single-block region" if x == "W" else "") if policy
                 else f"Markers not split by key width or sorting path: {reason.split(',')[0].lower()}")
        figure(ablation, speedup_drawer(policy, x, ablation), ["speedup"],
               f"{FIGURES['esc_speedup']}_{x}", x_label, out, y_label="Speedup",
               linear_y=True, ylim=speedup_limits(ablation["speedup"]),
               note=f"Speedup = {ABLATION_STYLE['esc_full_bits'][0]} time / "
                    f"{ABLATION_STYLE['esc'][0]} time; all {len(ablation):,} workloads: geomean "
                    f"{stats.geomean(ablation['speedup']):.2f}×. {marks}.")
    if hash_wide is not None:
        figure(hash_wide, draw_hash_variants, list(results.HASH_VARIANTS),
               f"{FIGURES['hash_variants']}_{x}", x_label, out)


if __name__ == "__main__":
    main()
