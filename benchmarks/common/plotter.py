"""Shared plotting for the benchmark scripts.

Every plot also writes an .npz of its raw series next to the figure, so a run can be
re-plotted without re-benchmarking. Output goes to config.RESULTS_DIR.

Figures are typeset with LaTeX to match the paper, falling back to matplotlib's own text
rendering where LaTeX is not installed. NACHO_PLOT_USETEX forces either one.
"""

import os
import shutil

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

import config


def _latex_installed():
    """Whether matplotlib can typeset with LaTeX, which needs both of these on PATH."""
    return all(shutil.which(program) for program in ("latex", "dvipng"))


_usetex_default = "1" if _latex_installed() else "0"
matplotlib.rcParams["text.usetex"] = os.environ.get("NACHO_PLOT_USETEX",
                                                    _usetex_default) == "1"

# Said once, by the first figure written, rather than on import: a --no-plot run has no
# figures to say it about.
_report_missing_latex = (_usetex_default == "0"
                         and not matplotlib.rcParams["text.usetex"])

matplotlib.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.titlesize": 8,
})

# Colourblind-safe palette, one entry per series that can appear in a scatter.
SERIES_COLORS = {
    "Nacho": "#88CCEE",
    "Nacho Unfused": "#332288",
    "cuSPARSE": "#117733",
    "PyTorch": "#CC6677",
    "Intel MKL": "#DDCC77",
    "Taco": "#AA4499",
    "LBS": "#EE7733",
}


def _results_path(name, suffix):
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return str(config.RESULTS_DIR / f"{name}{suffix}")


# Vector formats the paper figures are written in: EPS for LaTeX, PDF to view directly.
FIGURE_FORMATS = ("eps", "pdf")


def _save_figure(name, **savefig_kwargs):
    """Write the current figure once per entry in FIGURE_FORMATS."""
    global _report_missing_latex
    if _report_missing_latex:
        print("LaTeX not found: figures use matplotlib's text rendering, which crowds the "
              "rotated axis labels and embeds Type 3 fonts.")
        _report_missing_latex = False

    for extension in FIGURE_FORMATS:
        path = _results_path(name, f".{extension}")
        plt.savefig(path, format=extension, **savefig_kwargs)
        print(f"Saved figure: {path}")


def plot(nnz, manual, cusparse, pytorch, name):
    """Runtime against total nnz, on log-log axes."""
    np.savez(_results_path(name, ".npz"), nnz=nnz, manual=manual,
             cusparse=cusparse, pytorch=pytorch)

    plt.figure(figsize=(8, 6))
    plt.scatter(nnz, manual, label="Nacho", alpha=0.7, color="blue", marker="o", s=2)
    if cusparse is not None and len(cusparse) != 0:
        plt.scatter(nnz, cusparse, label="Nacho unfused", alpha=0.7, color="red", marker="o", s=2)
    if pytorch is not None and len(pytorch) != 0:
        plt.scatter(nnz, pytorch, label="PyTorch", alpha=0.7, color="green", marker="o", s=2)

    plt.xscale("log")
    plt.yscale("log")
    for axis in (plt.gca().xaxis, plt.gca().yaxis):
        axis.set_major_locator(ticker.LogLocator(base=10.0))
        axis.set_major_formatter(ticker.LogFormatterMathtext(base=10.0))

    plt.xlabel("Total Non-Zeros (nnzA + nnzB + nnzC)")
    plt.ylabel("Runtime (ms)")
    plt.title("Runtime vs Non-Zeros")
    plt.legend()
    plt.grid(True)
    plt.savefig(_results_path(name, ".png"), dpi=300, bbox_inches="tight")
    plt.close()


def _legend_above(handles, labels, ncol=None, markerscale=5, fontsize=None, compact=False):
    """The legend in a band above the axes, so it never covers data. By default as many
    columns (up to three) as the longest label leaves room for in the figure's width."""
    if ncol is None:
        longest = max(len(label) for label in labels)
        ncol = 3 if longest <= 16 else 2 if longest <= 24 else 1
    extra = {"fontsize": fontsize} if fontsize else {}
    if compact:  # short handles, so long labels fit their column
        extra.update(handlelength=0.8, handletextpad=0.4, columnspacing=0.8)
    plt.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1.02, 1, 0),
               mode="expand", ncol=ncol, borderaxespad=0, markerscale=markerscale, **extra)


def _draw_styled_series(filename, x, series, styles):
    """Draws each series of `series` (name -> (values, correct), one entry per point of x;
    None for a missing value) with its style from `styles` (name -> {"color", "marker",
    "filled"}): correct points as that marker, filled or as an outline, and incorrect
    ones as crosses in the same color. Returns (legend handles, labels, drawn values).
    Missing points are counted in the label and printed rather than dropped silently."""
    handles, labels, drawn = [], [], []
    any_incorrect = False
    for name, (data, correct) in series.items():
        if len(data) != len(x) or len(correct) != len(x):
            raise ValueError(f"x has {len(x)} points but the {name} series has "
                             f"{len(data)} values and {len(correct)} flags")
        style = styles[name]
        color, marker, filled = style["color"], style["marker"], style.get("filled", True)
        values = np.array([np.nan if v is None else v for v in data], dtype=float)
        ok = np.array(correct, dtype=bool)
        present = ~np.isnan(values)
        if filled:
            plt.scatter(x[present & ok], values[present & ok], color=color, marker=marker,
                        s=4, linewidths=0, alpha=0.8, zorder=2)
        else:  # outlines, drawn over the filled series so overlapping points stay visible
            plt.scatter(x[present & ok], values[present & ok], facecolors="none",
                        edgecolors=color, marker=marker, s=8, linewidths=0.5, alpha=0.9,
                        zorder=3)
        if np.any(present & ~ok):
            any_incorrect = True
            plt.scatter(x[present & ~ok], values[present & ~ok], color=color, marker="x",
                        s=6, linewidths=0.5, zorder=4)
        handles.append(plt.Line2D([], [], linestyle="none", marker=marker, markersize=3.5,
                                  color=color, markerfacecolor=color if filled else "none",
                                  markeredgewidth=0 if filled else 0.6))
        missing = int(np.sum(~present))
        labels.append(name if missing == 0 else f"{name} ({missing} missing)")
        drawn.append(values[present])
        print(f"{filename}: {name}: {int(np.sum(present))} plotted, "
              f"{int(np.sum(present & ~ok))} of them incorrect, {missing} missing")
    if any_incorrect:
        handles.append(plt.Line2D([], [], color="black", marker="x", linestyle="none",
                                  markersize=3, markeredgewidth=0.5))
        labels.append("incorrect")
    return handles, labels, np.concatenate(drawn) if drawn else np.array([])


def _save_series_npz(filename, x_data, series, point_ids):
    arrays = {"x": np.array(x_data)}
    if point_ids is not None:
        arrays["point_ids"] = np.array(point_ids)
    for name, (values, correct) in series.items():
        key = name.lower().replace(" ", "_")
        arrays[key] = np.array([np.nan if v is None else v for v in values], dtype=float)
        arrays[key + "_correct"] = np.array(correct, dtype=bool)
    np.savez(_results_path(filename, ".npz"), **arrays)


def _log10_x_axis(axes):
    axes.xaxis.set_major_locator(ticker.LogLocator(base=10.0))
    axes.xaxis.set_major_formatter(ticker.LogFormatterMathtext(base=10.0))
    axes.xaxis.set_minor_locator(ticker.NullLocator())


def plot_runtime(filename, x_data, x_label, series, styles, point_ids=None, save=True):
    """Runtime against x_data on log-log axes, one styled series per entry of series
    (name -> (runtimes, correct), see _draw_styled_series), with incorrect results as
    crosses. Writes the values, correctness flags and point_ids to the .npz."""
    if save:
        _save_series_npz(filename, x_data, series, point_ids)
    plt.figure(figsize=(3.33, 1.15))
    x = np.array(x_data, dtype=float)
    handles, labels, _ = _draw_styled_series(filename, x, series, styles)
    plt.xscale("log")
    plt.yscale("log")
    axes = plt.gca()
    _log10_x_axis(axes)
    axes.yaxis.set_major_locator(ticker.LogLocator(base=10.0))
    axes.yaxis.set_major_formatter(ticker.LogFormatterMathtext(base=10.0))
    axes.yaxis.set_minor_locator(ticker.NullLocator())
    plt.xlabel(x_label)
    plt.ylabel("Runtime (ms)")
    _legend_above(handles, labels, ncol=3, markerscale=1.5, fontsize=7, compact=True)
    plt.grid(True)
    _save_figure(filename, bbox_inches="tight", pad_inches=.02)
    plt.close()


def plot_scatter(filename, x_data, x_label, nacho, cusparse=None, pytorch=None, taco=None,
                 unfused=None, lbs=None, pytorch_as_mkl=False, save=True):
    """Runtime against x_data for each implementation, on log-log axes.

    A None entry in a series marks a run that did not complete (out of memory or timeout);
    those points are dropped rather than plotted. Passing None for a whole series omits it.
    """
    if save:
        np.savez(_results_path(filename, ".npz"), x=x_data, nacho=nacho,
                 cusparse=cusparse, pytorch=pytorch, taco=taco, unfused=unfused, lbs=lbs)

    plt.figure(figsize=(3.33, 1.15))

    def add_series(data, name):
        if data is None:
            return
        if len(x_data) != len(data):
            raise ValueError(
                f"x_data has {len(x_data)} points but the {name} series has {len(data)}")
        x = np.array(x_data)
        y = np.array(data, dtype=object)
        present = np.array([value is not None for value in y])
        if not np.any(present):
            return
        plt.scatter(x[present], np.maximum(y[present].astype(float), 1e-12),
                    label=name, color=SERIES_COLORS[name], marker=".", s=2, alpha=0.7)

    add_series(taco, "Taco")
    add_series(pytorch, "Intel MKL" if pytorch_as_mkl else "PyTorch")
    add_series(cusparse, "cuSPARSE")
    add_series(lbs, "LBS")
    add_series(unfused, "Nacho Unfused")
    add_series(nacho, "Nacho")

    plt.xscale("log")
    plt.yscale("log")
    axes = plt.gca()
    for axis in (axes.xaxis, axes.yaxis):
        axis.set_major_locator(ticker.LogLocator(base=10.0))
        axis.set_major_formatter(ticker.LogFormatterMathtext(base=10.0))
        axis.set_minor_locator(ticker.NullLocator())

    plt.xlabel(x_label)
    plt.ylabel("Runtime (ms)")

    # Nacho first in the legend, the baselines after it in plotting order.
    handles, labels = axes.get_legend_handles_labels()
    order = ([labels.index("Nacho")] if "Nacho" in labels else []) + \
            [i for i, label in enumerate(labels) if label != "Nacho"]
    _legend_above([handles[i] for i in order], [labels[i] for i in order])
    plt.grid(True)

    _save_figure(filename, bbox_inches="tight", pad_inches=.02)
    plt.close()

    compute_stats("cuSPARSE", cusparse, nacho)
    compute_stats("Intel MKL" if pytorch_as_mkl else "PyTorch", pytorch, nacho)
    compute_stats("TACO", taco, nacho)
    compute_stats("Nacho Unfused", unfused, nacho)
    compute_stats("LBS", lbs, nacho)


# Speedup-axis ticks, powers of two; the axis always spans at least 0.5x-2x, so 0.5x,
# 1x and 2x are always shown.
SPEEDUP_TICKS = [1 / 16, 1 / 8, 0.25, 0.5, 1, 2, 4, 8, 16]


# Styles of the occupancy speedup plots (T_default / T_occupancy), shared by the benchmarks
# that draw one.
OCCUPANCY_SPEEDUP_STYLES = {
    "Nacho (occupancy)": {"color": "#56B4E9", "marker": "o"},
    "LBS (occupancy)": {"color": "#E69F00", "marker": "o"},
}


def plot_speedup(filename, x_data, x_label, y_label, series, point_ids=None, save=True,
                 styles=None):
    """Per-point speedup against x_data: log x-axis, log y-axis, a reference line at 1x.

    series maps a SERIES_COLORS name to (speedups, correct), one entry per point of x_data:
    the speedup, or None where either measurement is missing, and whether both
    measurements behind it were correct. Missing points cannot be drawn, so each series'
    count of them goes in its legend label and is printed. Points behind an incorrect
    measurement are drawn as crosses rather than dropped. point_ids (e.g. matrix indices)
    are written to the .npz alongside the values. styles, if given, maps each series name
    to {"color", "marker", "filled"} (see _draw_styled_series) in place of SERIES_COLORS
    and the default small dots.
    """
    if save:
        arrays = {"x": np.array(x_data)}
        if point_ids is not None:
            arrays["point_ids"] = np.array(point_ids)
        for name, (speedups, correct) in series.items():
            key = name.lower().replace(" ", "_")
            arrays[key] = np.array([np.nan if v is None else v for v in speedups], dtype=float)
            arrays[key + "_correct"] = np.array(correct, dtype=bool)
        np.savez(_results_path(filename, ".npz"), **arrays)

    plt.figure(figsize=(3.33, 1.15))
    plt.axhline(1.0, color="black", linewidth=0.6, zorder=1)
    x = np.array(x_data, dtype=float)
    handles, labels = [], []
    drawn = []
    any_incorrect = False
    if styles is not None:
        handles, labels, drawn = _draw_styled_series(filename, x, series, styles)
        drawn = [drawn]
        series = {}
    for name, (speedups, correct) in series.items():
        if len(speedups) != len(x) or len(correct) != len(x):
            raise ValueError(f"x_data has {len(x)} points but the {name} series has "
                             f"{len(speedups)} speedups and {len(correct)} flags")
        values = np.array([np.nan if v is None else v for v in speedups], dtype=float)
        ok = np.array(correct, dtype=bool)
        present = ~np.isnan(values)
        missing = int(np.sum(~present))
        color = SERIES_COLORS[name]
        handles.append(plt.scatter(x[present & ok], values[present & ok], color=color,
                                   marker=".", s=2, alpha=0.7))
        if np.any(present & ~ok):
            any_incorrect = True
            plt.scatter(x[present & ~ok], values[present & ~ok], color=color, marker="x",
                        s=6, linewidths=0.5)
        labels.append(name if missing == 0 else f"{name} ({missing} missing)")
        drawn.append(values[present])
        print(f"{filename}: {name}: {int(np.sum(present))} plotted, "
              f"{int(np.sum(present & ~ok))} of them incorrect, {missing} missing")
    if any_incorrect:
        handles.append(plt.Line2D([], [], color="black", marker="x", linestyle="none",
                                  markersize=0.6, markeredgewidth=0.5))
        labels.append("incorrect")

    plt.xscale("log")
    plt.yscale("log", base=2)
    drawn = np.concatenate(drawn) if drawn else np.array([])
    drawn = drawn[drawn > 0]
    plt.ylim(min(0.5, drawn.min() / 1.1) if drawn.size else 0.5,
             max(2.0, drawn.max() * 1.1) if drawn.size else 2.0)
    axes = plt.gca()
    axes.xaxis.set_major_locator(ticker.LogLocator(base=10.0))
    axes.xaxis.set_major_formatter(ticker.LogFormatterMathtext(base=10.0))
    axes.xaxis.set_minor_locator(ticker.NullLocator())
    # Ratios on a log axis, so 2x faster and 2x slower sit equally far from 1x.
    axes.yaxis.set_major_locator(ticker.FixedLocator(SPEEDUP_TICKS))
    axes.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}$\\times$"))
    axes.yaxis.set_minor_locator(ticker.NullLocator())

    plt.xlabel(x_label)
    plt.ylabel(y_label)
    if styles is not None:
        _legend_above(handles, labels, ncol=2, markerscale=1.5, fontsize=7, compact=True)
    else:
        _legend_above(handles, labels)
    plt.grid(True)

    _save_figure(filename, bbox_inches="tight", pad_inches=.02)
    plt.close()


def plot_heatmap(filename, data, exponents, x_label, y_label):
    """Speedup over a grid of two parameters, as a fixed 1.5 x 1.5 inch figure.

    The axes are placed at hardcoded fractions of the figure rather than by a layout
    engine, and the figure is saved without a tight bounding box, so every panel comes
    out the same size whatever the tick labels are.
    """
    np.savez(_results_path(filename, ".npz"), speedups=data, exponents=exponents)

    font_size = 6
    figure = plt.figure(figsize=(1.5, 1.5))

    # Room to the right of the bar for its tick labels and the "Speedup" label, wide
    # enough for the three-digit ticks a GPU panel reaches.
    left, bottom, width, height = 0.24, 0.26, 0.46, 0.56
    gap, bar_width = 0.02, 0.04
    axes = figure.add_axes([left, bottom, width, height])
    bar_axes = figure.add_axes([left + width + gap, bottom, bar_width, height])

    # imshow with aspect="auto" fills the axes box exactly rather than forcing square
    # pixels, which would shrink the map away from the size fixed above.
    image = axes.imshow(data, cmap="viridis", aspect="auto", origin="upper")

    bar = figure.colorbar(image, cax=bar_axes)
    bar.ax.tick_params(labelsize=font_size, pad=1, length=2)
    bar.set_label("Speedup", fontsize=font_size, labelpad=1)

    axes.set_xticks(np.arange(len(exponents)))
    axes.set_yticks(np.arange(len(exponents)))
    axes.set_xticklabels([f"{e:.1f}" for e in exponents], fontsize=font_size,
                         rotation=45, ha="right", rotation_mode="anchor")
    axes.set_yticklabels([f"{e:.1f}" for e in exponents], fontsize=font_size)
    axes.xaxis.set_ticks_position("bottom")
    axes.tick_params(axis="both", which="major", labelsize=font_size, pad=2, length=2)
    axes.set_xlabel(x_label, fontsize=font_size, labelpad=2)
    axes.set_ylabel(y_label, fontsize=font_size, labelpad=2)

    _save_figure(filename)
    plt.close(figure)


def compute_stats(name, baseline, nacho):
    """Print the speedup distribution of nacho over one baseline series."""
    if baseline is None:
        return

    nacho_arr = np.array(nacho, dtype=object)
    base_arr = np.array(baseline, dtype=object)

    nacho_timeouts = np.sum([n is None for n in nacho_arr])
    base_timeouts = np.sum([b is None for b in base_arr])

    comparable = np.array([
        (n is not None) and (b is not None) and (n > 0) and (b > 0)
        for n, b in zip(nacho_arr, base_arr)
    ])
    n_valid = int(np.sum(comparable))
    n_total = len(nacho_arr)

    print(f"\n=== Nacho vs {name} ===")
    if n_valid == 0:
        print("No valid comparisons.")
        print(f"Nacho timeouts: {nacho_timeouts}")
        print(f"{name} timeouts: {base_timeouts}")
        return

    speedups = base_arr[comparable].astype(float) / nacho_arr[comparable].astype(float)

    print(f"Total benchmarks: {n_total}")
    print(f"Valid comparisons: {n_valid}")
    print(f"\nTimeouts:\n  Nacho   : {nacho_timeouts}\n  {name:<8}: {base_timeouts}")
    print("\nSpeedup (baseline / nacho):")
    print(f"  Geomean: {np.exp(np.mean(np.log(speedups))):.3f}x")
    print(f"  Median : {np.median(speedups):.3f}x")
    print(f"  Min    : {np.min(speedups):.3f}x")
    print(f"  Max    : {np.max(speedups):.3f}x")
    print("\nDistribution:")
    print(f"  p25 / p75: {np.percentile(speedups, 25):.3f}x / {np.percentile(speedups, 75):.3f}x")
    print(f"  >=2x speedup: {np.sum(speedups >= 2.0) / n_valid * 100:.1f}%")
    print(f"  <1x (losses): {np.sum(speedups < 1.0) / n_valid * 100:.1f}%")
    print("\nWin/Loss:")
    print(f"  Wins  : {int(np.sum(speedups > 1.0))}")
    print(f"  Losses: {int(np.sum(speedups < 1.0))}")
    print(f"  Ties  : {int(np.sum(np.isclose(speedups, 1.0)))}")
