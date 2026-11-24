"""Correctness of every SpMSpV implementation against the float64 reference, of the output check
itself, of the radix sorts' key widths, of memory use over repeated calls, and of the workload
generators.

    python -m pytest tests/test_spmspv.py

Each correctness case runs on every implementation in bench.IMPLEMENTATIONS.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "spmspv"))

import bench  # noqa: E402
import reference  # noqa: E402
import workloads  # noqa: E402

IMPLS = list(bench.IMPLEMENTATIONS)


def csc(m, n, columns):
    """CSR(A^T) on the GPU from {column: [(row, value), ...]}."""
    offsets, rows, values = [0], [], []
    for j in range(n):
        entries = sorted(columns.get(j, []))
        rows += [r for r, _ in entries]
        values += [v for _, v in entries]
        offsets.append(len(rows))
    return torch.sparse_csr_tensor(torch.tensor(offsets, dtype=torch.int32).cuda(),
                                   torch.tensor(rows, dtype=torch.int32).cuda(),
                                   torch.tensor(values, dtype=torch.float32).cuda(),
                                   (n, m), check_invariants=False)


def check(name, A, x_indices, x_values):
    x_indices = torch.as_tensor(x_indices, dtype=torch.int32).cuda()
    x_values = torch.as_tensor(x_values, dtype=torch.float32).cuda()
    y_indices, y_values = bench.prepare(name, A, x_indices, x_values)()
    torch.cuda.synchronize()
    assert y_indices.dtype == torch.int32 and y_values.dtype == torch.float32
    assert y_indices.numel() == y_values.numel()
    assert reference.check_sparse(name, y_indices, y_values,
                                  reference.reference(A, x_indices, x_values))


# --- small and edge cases --------------------------------------------------------------------

@pytest.mark.parametrize("name", IMPLS)
@pytest.mark.parametrize("m,n,density,seed", [(1, 1, 1.0, 0), (37, 19, 0.2, 1), (300, 200, 0.05, 2),
                                              (1000, 64, 0.5, 3), (64, 1000, 0.01, 4)])
def test_random(name, m, n, density, seed):
    rng = np.random.default_rng(seed)
    mask = rng.random((n, m)) < density
    A = csc(m, n, {j: [(int(i), float(rng.standard_normal())) for i in np.flatnonzero(mask[j])]
                   for j in range(n)})
    rng = np.random.default_rng(seed + 100)
    k = max(1, n // 3)
    check(name, A, np.sort(rng.choice(n, size=k, replace=False)), rng.standard_normal(k))


@pytest.mark.parametrize("name", IMPLS)
def test_empty_x(name):
    check(name, csc(50, 40, {j: [(j, 1.0), (49 - j, 2.0)] for j in range(40)}), [], [])


@pytest.mark.parametrize("name", IMPLS)
def test_x_selects_only_empty_columns(name):
    # W = 0: every selected column of A is empty.
    A = csc(10, 6, {0: [(1, 1.0)], 2: [(3, 2.0)], 5: [(9, 3.0)]})
    check(name, A, [1, 3, 4], [1.0, 2.0, 3.0])


@pytest.mark.parametrize("name", IMPLS)
def test_empty_matrix(name):
    check(name, csc(20, 10, {}), [0, 4, 9], [1.0, 2.0, 3.0])


# y[3] = 1*1 + (-1)*1 = 0 (cancels: may be stored as 0 or omitted); y[5] = 2*1 + 0.5*4 = 4.
CANCELLING_A = {0: [(3, 1.0), (5, 2.0)], 1: [(3, -1.0)], 2: [(5, 0.5)]}
CANCELLING_X = ([0, 1, 2], [1.0, 1.0, 4.0])


@pytest.mark.parametrize("name", IMPLS)
def test_cancellation(name):
    check(name, csc(8, 3, CANCELLING_A), *CANCELLING_X)


@pytest.mark.parametrize("indices,values,correct", [
    ([3, 5], [0.0, 4.0], True),            # the cancelled row stored as 0
    ([5], [4.0], True),                    # ... or omitted
    ([3, 5], [5e-7, 4.0], True),           # within tolerance, stored
    ([3, 5], [1e-3, 4.0], False),          # a cancelled row stored as a nonzero
    ([], [], False),                       # a missing nonzero (y[5])
    ([3], [0.0], False),                   # ... with only the cancelled row stored
    ([1, 5], [2.0, 4.0], False),           # an extra nonzero
    ([1, 5], [0.0, 4.0], True),            # an extra explicit zero
    ([5, 3], [4.0, 0.0], False),           # not sorted
    ([5, 5], [2.0, 2.0], False),           # not unique
    ([5, 8], [4.0, 0.0], False),           # out of range (m = 8)
    ([5], [4.0, 0.0], False),              # lengths differ
    ([5], [4.0 + 1e-3], False),            # wrong value
])
def test_check_sparse(indices, values, correct):
    """The output check: indices must be sorted, unique and in range with one value each, and
    stored and omitted rows are judged against the same tolerance."""
    A = csc(8, 3, CANCELLING_A)
    x_indices, x_values = (torch.tensor(v, dtype=t).cuda() for v, t in
                           zip(CANCELLING_X, (torch.int32, torch.float32)))
    expected = reference.reference(A, x_indices, x_values)
    assert reference.check_sparse("case", torch.tensor(indices, dtype=torch.int32).cuda(),
                                  torch.tensor(values, dtype=torch.float32).cuda(),
                                  expected) == correct


@pytest.mark.parametrize("name", IMPLS)
def test_one_dense_column(name):
    m = 5000
    A = csc(m, 3, {1: [(i, float(i % 7) + 1) for i in range(m)], 2: [(17, 1.0)]})
    check(name, A, [1], [2.0])


@pytest.mark.parametrize("name", IMPLS)
def test_every_column_selected(name):
    A, _ = workloads.synthetic_csc(500, 300, 25)
    check(name, A, np.arange(300), np.random.default_rng(7).standard_normal(300))


# --- the shared-memory hash table (hash_esc_one_pass/two_pass, hash_dense; run on all) ------------
# Contributions are numbered in x order, then by row within a column. A hash block takes 1024
# consecutive ones in 4 rounds of 256 (spmspv_lbs.cuh) and flushes before a round when its occupied
# slots plus the round's active threads exceed 768 (spmspv_hash_table.cuh), and once more after its
# last round.

@pytest.mark.parametrize("name", IMPLS)
def test_hash_distinct_rows_flush_every_block(name):
    # 3000 distinct rows: each full block fills 768 of its 1024 slots in rounds 0-2 (so inserts
    # probe past collisions), flushes before round 3, then flushes again at the end; the third
    # block is partially active (952 contributions, 184 in its last round).
    m = 5000
    A = csc(m, 1, {0: [(i, float(i % 13) + 1) for i in range(3000)]})
    check(name, A, [0], [1.5])


@pytest.mark.parametrize("name", IMPLS)
def test_hash_repeated_rows_within_and_across_rounds(name):
    # 400 columns hitting the same 3 rows: within a round about 85 threads update each slot, the
    # same keys recur in every round without new insertions, and both blocks (1024 + 176
    # contributions) flush the same 3 rows.
    rng = np.random.default_rng(11)
    A = csc(1001, 400, {j: [(0, float(rng.standard_normal())), (7, float(rng.standard_normal())),
                            (1000, float(rng.standard_normal()))] for j in range(400)})
    check(name, A, np.arange(400), rng.standard_normal(400))


@pytest.mark.parametrize("name", IMPLS)
def test_hash_cancellation_across_flushes_and_blocks(name):
    # Rows 0-799 get +1 from column 0 and -1 from column 1. Block 0 holds rows 0-767 of column 0
    # after round 2 and flushes before round 3, which brings -1 for rows 0-223: those cancel
    # across the flush; rows 224-799 cancel across blocks. Row 4999 (column 2) is the only nonzero.
    m = 5000
    A = csc(m, 3, {0: [(i, 1.0) for i in range(800)], 1: [(i, -1.0) for i in range(800)],
                   2: [(m - 1, 2.0)]})
    check(name, A, [0, 1, 2], [1.0, 1.0, 3.0])


# --- output dimensions: the radix sort's key bits come from m ----------------------------------

@pytest.mark.parametrize("name", IMPLS)
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 7, 8, 9, 255, 256, 257, 65535, 65536, 65537,
                               (1 << 20) + 1, (1 << 24) + 3])
def test_output_dimension(name, m):
    # Rows 0, m // 2 and m - 1 receive contributions from several columns in interleaved order,
    # so the result is only right if the sort orders keys over all the bits m - 1 needs. Column 4
    # puts row 0 after row m // 2: when m is a power of two, m // 2 differs from 0 only in the top
    # bit, so a sort that dropped that bit would keep it ahead of the 0.
    hi, mid = m - 1, m // 2
    columns = {0: [(hi, 1.0), (0, 2.0)], 1: [(0, 3.0), (mid, 4.0), (hi, 5.0)],
               2: [(mid, 6.0)], 3: [(hi, 7.0), (mid, 8.0)], 4: [(0, 9.0)]}
    # For m <= 2 these rows coincide: keep one entry per row and column.
    columns = {j: list(dict(entries).items()) for j, entries in columns.items()}
    check(name, csc(m, 5, columns), [0, 1, 2, 3, 4], [1.0, -2.0, 0.5, 3.0, -1.5])


@pytest.mark.parametrize("m,end_bit", [(0, 1), (1, 1), (2, 1), (3, 2), (4, 2), (5, 3), (7, 3),
                                       (8, 3), (9, 4), (255, 8), (256, 8), (257, 9), (65535, 16),
                                       (65536, 16), (65537, 17), ((1 << 24) + 3, 25),
                                       ((1 << 31) - 1, 31)])
def test_esc_radix_end_bit(m, end_bit):
    """esc sorts over max(1, bit_width(m - 1)) bits (1 for an empty dimension); esc_full_bits
    over all 32."""
    assert bench.RADIX_END_BIT["esc"](m) == end_bit
    assert bench.RADIX_END_BIT["esc_full_bits"](m) == 32


def test_generated_radix_sort_is_device_wide_full_width():
    """The Nacho baseline's contraction uses the device-wide radix sort, never a segmented one, and
    every call sorts the full key width, bits [0, sizeof(index_t) * 8): no bit-width
    specialization."""
    source = ROOT / "generated" / "spmspv_sparse_y_gpu.cu"
    if not source.is_file():
        pytest.skip("generate it first: ./build/compiler --kernels spmspv_sparse_y")
    text = source.read_text()
    assert not re.search(r"DeviceSegmented\w*Sort", text)
    calls = re.findall(r"cub::DeviceRadixSort::SortPairs\s*\((.*?)\)\s*;", text, re.DOTALL)
    assert calls, "no cub::DeviceRadixSort::SortPairs call"
    for call in calls:
        # (..., num_items, begin_bit, end_bit, stream): whitespace and casts aside.
        *_, begin_bit, end_bit, _stream = re.sub(r"\s+|\(int\)", "", call).split(",")
        assert begin_bit == "0", call
        assert end_bit.strip("()") == "sizeof(index_t)*8", call


# --- large contribution counts ---------------------------------------------------------------

@pytest.mark.parametrize("name", IMPLS)
@pytest.mark.parametrize("rows", ["uniform", "zipf"])
def test_large(name, rows):
    # About 5.0M (uniform) or 3.3M (zipf) contributions into m = 3,000,017 rows (22 key bits);
    # Zipf rows give long runs of equal keys.
    A, _ = workloads.synthetic_csc(3_000_017, 200_000, 50, rows=rows)
    x_indices, x_values, _ = workloads.generate_x(200_000, "50%", "uniform")
    check(name, A, x_indices, x_values)


@pytest.mark.parametrize("name", IMPLS)
def test_zipf_x_zipf_rows(name):
    A, _ = workloads.synthetic_csc(100_003, 50_000, 20, rows="zipf", alpha=1.5)
    x_indices, x_values, _ = workloads.generate_x(50_000, "10%", "zipf", alpha=1.2)
    check(name, A, x_indices, x_values)


# --- memory ------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["nacho", "cusparse", "esc", "esc_full_bits", "hash_esc_one_pass",
                                  "hash_esc_two_pass", "hash_dense", "dense"])
def test_repeated_calls_do_not_leak(name):
    A, _ = workloads.synthetic_csc(200_003, 20_000, 20)
    x_indices, x_values, _ = workloads.generate_x(20_000, "10%", "uniform")
    call = bench.prepare(name, A, x_indices, x_values)
    empty = bench.prepare(name, A, [], [])          # empty x: Nacho and the HASH kernels exit early
    for _ in range(3):
        call(), empty()
    torch.cuda.synchronize()
    before = torch.cuda.mem_get_info()[0]
    for _ in range(50):
        call(), empty()
    torch.cuda.synchronize()
    after = torch.cuda.mem_get_info()[0]
    assert before - after < (8 << 20), f"free memory fell by {(before - after) >> 20} MiB"


# --- workloads: fixed-seed generation is reproducible and well formed ----------------------------

@pytest.mark.parametrize("dist", ["uniform", "zipf"])
def test_x_is_reproducible_and_valid(dist):
    n = 51537
    indices, values, info = workloads.generate_x(n, "1%", dist)
    again, again_values, _ = workloads.generate_x(n, "1%", dist)
    assert np.array_equal(indices, again) and np.array_equal(values, again_values)
    assert indices.size == info["nnz_x"] == 515
    assert np.all(np.diff(indices) > 0) and 0 <= indices[0] and indices[-1] < n  # sorted, unique
    assert np.all(values != 0)


@pytest.mark.parametrize("rows", ["uniform", "zipf"])
def test_synthetic_a_is_reproducible_and_valid(rows):
    m, n = 5000, 300
    A, info = workloads.synthetic_csc(m, n, 16, rows=rows)
    again, _ = workloads.synthetic_csc(m, n, 16, rows=rows)
    arrays = [t.cpu().numpy() for t in (A.crow_indices(), A.col_indices(), A.values())]
    assert all(np.array_equal(a, b.cpu().numpy())
               for a, b in zip(arrays, (again.crow_indices(), again.col_indices(), again.values())))
    offsets, row, values = arrays
    assert A.shape == (n, m) and offsets[0] == 0 and offsets[-1] == row.size == info["nnz_a"]
    for j in range(n):  # rows sorted and unique within each column, in [0, m)
        column = row[offsets[j]:offsets[j + 1]]
        assert np.all(np.diff(column) > 0) and (column.size == 0 or (column[0] >= 0 and column[-1] < m))
    assert np.all(values != 0)
