"""Comparing generated CSR results against PyTorch, and summarising runtimes."""

import contextlib
import sys

import numpy as np
import torch

import config


def csr_equal(result, reference):
    """Whether a generated CSR result matches a torch sparse CSR tensor exactly."""
    return (torch.equal(reference.crow_indices(), result.dim_j_offsets) and
            torch.equal(reference.col_indices(), result.dim_j_indices) and
            torch.equal(reference.values(), result.values))


def csr_failure_reason(result, reference):
    """Print the first way a generated CSR result diverges from the reference."""
    if not torch.equal(result.dim_j_offsets, reference.crow_indices()):
        difference = result.dim_j_offsets != reference.crow_indices()
        if difference.any():
            index = torch.nonzero(difference, as_tuple=True)[0][0].item()
            print(f"  indptr mismatch at {index}: nacho={result.dim_j_offsets[index]}  "
                  f"ref={reference.crow_indices()[index]}")
    if len(result.dim_j_indices) != reference.col_indices().numel():
        print(f"  nnz mismatch: nacho={len(result.dim_j_indices)}  "
              f"ref={reference.col_indices().numel()}")
        return
    relative_error = ((reference.values() - result.values).abs() /
                      reference.values().abs().clamp_min(1))
    if relative_error.max() > 1e-4:
        index = torch.nonzero(relative_error > 1e-4, as_tuple=True)[0][0].item()
        print(f"  values mismatch at {index}: nacho={result.values[index]}  "
              f"ref={reference.values()[index]}")


def csr_result_to_coo(result):
    """A generated CSR result as (rows, cols, values), with explicit zeros dropped.

    An elementwise product stores a zero wherever both operands were non-zero but the
    product cancelled; torch's sparse multiply prunes those, so they have to go before
    the two can be compared.
    """
    empty = torch.tensor([], dtype=torch.int32, device=result.dim_j_indices.device)
    if result.dim_j_offsets is None or result.dim_j_offsets.numel() == 0:
        return empty, empty, empty.to(torch.float32)

    rows = torch.repeat_interleave(
        torch.arange(result.dim_j_offsets.numel() - 1,
                     dtype=result.dim_j_indices.dtype,
                     device=result.dim_j_indices.device),
        torch.diff(result.dim_j_offsets),
    )
    kept = result.values != 0
    return rows[kept], result.dim_j_indices[kept], result.values[kept]


def csr_close(result, reference, atol=1e-5):
    """Whether two generated CSR results agree, values to within atol.

    An addition visits each output coordinate's two contributions in a fixed order, so
    unlike a contraction its values are comparable directly.
    """
    return (torch.equal(reference.dim_j_offsets, result.dim_j_offsets) and
            torch.equal(reference.dim_j_indices, result.dim_j_indices) and
            torch.allclose(result.values, reference.values, atol=atol))


def csr_structure_equal(result, reference):
    """Whether two generated CSR results have identical sparsity structure.

    Values are deliberately left out. A contraction sums each output coordinate's
    contributions in whatever order its partitioning visits them, and nacho's order
    differs from cuSPARSE's, so a product that cancels to near zero lands on a different
    float in each. The disagreement is in the last bits of a value whose magnitude is
    itself an accident of the summation order, which no fixed tolerance describes well.
    What is worth checking is that both agree on which coordinates the product produces.
    """
    return (torch.equal(reference.dim_j_offsets, result.dim_j_offsets) and
            torch.equal(reference.dim_j_indices, result.dim_j_indices))


def csr_structure_failure_reason(result, reference):
    """Print the first way two generated CSR results disagree on structure."""
    if not torch.equal(result.dim_j_offsets, reference.dim_j_offsets):
        if result.dim_j_offsets.numel() != reference.dim_j_offsets.numel():
            print(f"  row count mismatch: nacho={result.dim_j_offsets.numel() - 1}  "
                  f"ref={reference.dim_j_offsets.numel() - 1}")
            return
        difference = torch.nonzero(result.dim_j_offsets != reference.dim_j_offsets,
                                   as_tuple=True)[0]
        row = difference[0].item()
        print(f"  indptr mismatch at row {row}: nacho={result.dim_j_offsets[row]}  "
              f"ref={reference.dim_j_offsets[row]}")
        return
    if result.dim_j_indices.numel() != reference.dim_j_indices.numel():
        print(f"  nnz mismatch: nacho={result.dim_j_indices.numel()}  "
              f"ref={reference.dim_j_indices.numel()}")
        return
    difference = torch.nonzero(result.dim_j_indices != reference.dim_j_indices,
                               as_tuple=True)[0]
    if difference.numel():
        at = difference[0].item()
        print(f"  column mismatch at {at}: nacho={result.dim_j_indices[at]}  "
              f"ref={reference.dim_j_indices[at]}")


def csr_as_coo_equal(result, reference):
    """Whether a generated CSR result matches a coalesced torch sparse COO tensor."""
    rows, cols, values = csr_result_to_coo(result)
    return (torch.equal(reference.indices()[0], rows) and
            torch.equal(reference.indices()[1], cols) and
            torch.equal(reference.values(), values))


def coo_equal(result, reference, prune=False):
    """Whether a generated COO result matches a coalesced torch sparse COO tensor.

    prune drops stored zeros from the result first, which an elementwise product needs:
    nacho stores a position wherever both operands were non-zero, torch does not.
    """
    rows, cols, values = result.dim_i_indices, result.dim_j_indices, result.values
    if prune:
        kept = values != 0
        rows, cols, values = rows[kept], cols[kept], values[kept]
    return (torch.equal(reference.indices()[0], rows) and
            torch.equal(reference.indices()[1], cols) and
            torch.equal(reference.values(), values))


def csf3_result_to_coordinates(result):
    """A generated CSF3 result as ((3, nnz) coordinates, values), as torch indices are.

    Walks the level tree outwards: each i coordinate is repeated once per j fibre beneath
    it, and each of those once per stored k. Vectorised rather than looped, because these
    tensors run to tens of millions of non-zeros.
    """
    j_per_i = torch.diff(result.dim_j_offsets.to(torch.int64))
    i_of_j = torch.repeat_interleave(result.dim_i_indices, j_per_i)

    k_per_j = torch.diff(result.dim_k_offsets.to(torch.int64))
    i_of_k = torch.repeat_interleave(i_of_j, k_per_j)
    j_of_k = torch.repeat_interleave(result.dim_j_indices, k_per_j)

    return torch.stack([i_of_k, j_of_k, result.dim_k_indices], dim=0), result.values


def coo3_result_to_coordinates(result):
    """A generated COO3 result as ((3, nnz) coordinates, values)."""
    return torch.stack([result.dim_i_indices, result.dim_j_indices,
                        result.dim_k_indices], dim=0), result.values


def coordinates_equal(actual, expected, rtol=1e-4):
    """Whether two (coordinates, values) pairs agree; (ok, reason).

    Coordinates have to match exactly, values only to within rtol: an addition visits its
    operands in a different order in each implementation.
    """
    actual_coordinates, actual_values = actual
    expected_coordinates, expected_values = expected

    if actual_values.numel() != expected_values.numel():
        return False, (f"nnz mismatch: {actual_values.numel()} vs "
                       f"{expected_values.numel()}")

    for axis, name in enumerate("ijk"):
        if not torch.equal(actual_coordinates[axis].to(torch.int64),
                           expected_coordinates[axis].to(torch.int64)):
            differing = torch.nonzero(
                actual_coordinates[axis].to(torch.int64) !=
                expected_coordinates[axis].to(torch.int64), as_tuple=True)[0]
            at = differing[0].item()
            return False, (f"{name} mismatch at {at}: "
                           f"{actual_coordinates[axis][at]} vs {expected_coordinates[axis][at]}")

    if not torch.allclose(actual_values, expected_values, rtol=rtol):
        relative = ((actual_values - expected_values).abs() /
                    expected_values.abs().clamp_min(1))
        at = relative.argmax().item()
        return False, (f"value mismatch at {at}: {actual_values[at]} vs "
                       f"{expected_values[at]}")
    return True, "ok"


def prune_zeros(sparse):
    """A torch sparse tensor as coalesced COO with explicit zeros removed."""
    coo = sparse.to_sparse_coo()
    kept = coo.values() != 0
    return torch.sparse_coo_tensor(coo.indices()[:, kept], coo.values()[kept],
                                   coo.size()).coalesce()


def summarize(tag, nacho_runtimes, baseline_label, baseline_runtimes, failed,
              nacho_label="Nacho"):
    """Print runtime distributions and the speedup of nacho (or whatever nacho_label
    names) over one baseline."""
    if not nacho_runtimes:
        print("No results to summarise.")
        return

    from scipy.stats import gmean

    nacho = np.array(nacho_runtimes)
    baseline = np.array(baseline_runtimes)
    speedup = baseline / nacho

    rule = "-" * 60
    print(f"\n{rule}")
    print(f"  BENCHMARK SUMMARY  [{tag}]  ({len(nacho)} matrix pairs)")
    print(rule)
    print("\n  Runtimes (ms):")
    print(f"    {nacho_label + ':':<9} mean={nacho.mean():.4f}  median={np.median(nacho):.4f}  "
          f"std={nacho.std():.4f}")
    print(f"    {baseline_label:<9} mean={baseline.mean():.4f}  "
          f"median={np.median(baseline):.4f}  std={baseline.std():.4f}")
    print(f"\n  Speedup over {baseline_label}:")
    print(f"    Mean:    {speedup.mean():.4f}x")
    print(f"    Geomean: {gmean(speedup):.4f}x")
    print(f"    Median:  {np.median(speedup):.4f}x")
    print(f"    Min:     {speedup.min():.4f}x  (idx {speedup.argmin()})")
    print(f"    Max:     {speedup.max():.4f}x  (idx {speedup.argmax()})")
    print(f"    % faster: {np.mean(speedup > 1.0) * 100:.1f}%")
    print(f"\n  Failures: {len(failed)} / {len(nacho)}  {failed if failed else ''}")
    print(rule)


def summarize_speedups(tag, label, speedups, correct, ids, heading="SPEEDUP",
                       skipped=None, skipped_label="skipped"):
    """Print the distribution of one implementation's per-matrix speedups (e.g. one
    configuration's latency over another's, paired by matrix). speedups has None where a measurement is
    missing; correct says whether both measurements behind each were correct; ids name
    the matrices. skipped, if given, flags matrices with no speedup to report for a reason
    other than a missing measurement (e.g. nothing to sort); they are counted under
    skipped_label rather than as missing. Statistics cover the speedups that are present
    and correct; the rest are counted, not dropped silently."""
    skipped = skipped or [False] * len(speedups)
    present = [s is not None and not k for s, k in zip(speedups, skipped)]
    usable = [p and c for p, c in zip(present, correct)]
    values = np.array([s for s, u in zip(speedups, usable) if u], dtype=float)
    names = [i for i, u in zip(ids, usable) if u]
    missing = sum(not p and not k for p, k in zip(present, skipped))
    print(f"\n  {heading}  [{tag}]  {label}")
    print(f"    matrices: {len(speedups)}, used: {len(values)}, missing: {missing}, "
          + (f"{skipped_label}: {sum(skipped)}, " if any(skipped) else "")
          + f"incorrect: {sum(p and not c for p, c in zip(present, correct))}")
    if values.size == 0:
        return
    print(f"    Geomean: {np.exp(np.mean(np.log(values))):.4f}x   "
          f"Median: {np.median(values):.4f}x")
    print(f"    Min:     {values.min():.4f}x  ({names[int(values.argmin())]})")
    print(f"    Max:     {values.max():.4f}x  ({names[int(values.argmax())]})")
    print(f"    faster (>1x): {np.mean(values > 1) * 100:.1f}%   "
          f"slower (<1x): {np.mean(values < 1) * 100:.1f}%")



# Decades with fewer valid matrices than this are flagged as limited data.
CROSSOVER_MIN_MATRICES = 5


def summarize_crossover(tag, label, x, x_label, speedups, correct):
    """Print one implementation's per-matrix speedups grouped by decade of x (e.g. the
    number of elements sorted), and two crossovers, which are different claims:

    - geomean: the lowest decade from which the geomean speedup is above 1x in that
      decade and every larger one with data. Decades below it where the geomean is also
      above 1x are listed, since a win there is not sustained.
    - every matrix: the lowest decade from which the speedup is above 1x on every matrix
      in that decade and every larger one.

    Each decade's matrix count is printed, and a decade with fewer than
    CROSSOVER_MIN_MATRICES valid matrices is flagged as limited data; the crossovers are
    computed the same way regardless. Matrices whose x is zero, whose x or speedup is
    missing, or whose result is incorrect are left out, and each kind is counted."""
    zero = [xi is not None and xi <= 0 for xi in x]
    no_x = sum(zero)
    missing = sum(not z and (xi is None or s is None) for xi, s, z in zip(x, speedups, zero))
    incorrect = sum(not z and xi is not None and s is not None and not c
                    for xi, s, c, z in zip(x, speedups, correct, zero))
    usable = [(xi, s) for xi, s, c in zip(x, speedups, correct)
              if s is not None and c and xi is not None and xi > 0]
    print(f"\n  CROSSOVER  [{tag}]  {label}, by {x_label}")
    print(f"    matrices: {len(speedups)}, used: {len(usable)}, left out: no {x_label} {no_x}, "
          f"missing {missing}, incorrect {incorrect}")
    decades = {}
    for xi, s in usable:
        decades.setdefault(int(np.floor(np.log10(xi))), []).append(s)
    geomean_wins, all_wins = {}, {}
    for decade in sorted(decades):
        values = np.array(decades[decade])
        geomean = float(np.exp(np.mean(np.log(values))))
        geomean_wins[decade] = geomean > 1
        all_wins[decade] = bool(np.all(values > 1))
        limited = "  (limited data)" if len(values) < CROSSOVER_MIN_MATRICES else ""
        print(f"    {x_label} 1e{decade}-1e{decade + 1}: n={len(values):4d}  "
              f"geomean={geomean:.3f}x  faster on {np.mean(values > 1) * 100:5.1f}%{limited}")

    def lowest_sustained(wins):
        return next((d for d in sorted(wins) if all(wins[e] for e in wins if e >= d)), None)

    for name, wins in (("geomean", geomean_wins), ("every matrix", all_wins)):
        crossover = lowest_sustained(wins)
        if crossover is None:
            print(f"    crossover ({name}): none; not faster in the largest decade")
        else:
            print(f"    crossover ({name}): faster in every decade from {x_label} 1e{crossover} up")
    crossover = lowest_sustained(geomean_wins)
    unsustained = [d for d in sorted(geomean_wins)
                   if geomean_wins[d] and (crossover is None or d < crossover)]
    if unsustained:
        print("    also faster on geomean, but not sustained, in: "
              + ", ".join(f"1e{d}-1e{d + 1}" for d in unsustained))


class _Tee:
    """A stream that writes to several streams."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


@contextlib.contextmanager
def summary_file(filename, save=True):
    """Everything printed inside the block is also written to config.RESULTS_DIR /
    filename, so a sweep's end-of-run summaries are kept with its figures. With save
    False, nothing is written."""
    if not save:
        yield
        return
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_DIR / filename
    with open(path, "w") as file:
        terminal = sys.stdout
        sys.stdout = _Tee(terminal, file)
        try:
            yield
        finally:
            sys.stdout = terminal
    print(f"Saved summary: {path}")
