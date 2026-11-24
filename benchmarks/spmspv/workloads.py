"""Reproducible SpMSpV workloads: the sparse input x and a synthetic matrix A.

x (generate_x): k sorted, distinct column indices and nonzero standard-normal float32 values,
k = round(n * density) (halves up, at least 1). Columns are chosen uniformly, or Zipf-weighted
(weight rank^-alpha, ranks starting at a reproducibly chosen column c0 and wrapping), without
replacement, so Zipf inclusion probabilities are not proportional to the weights. The generator
is reset to SEED for every workload, so x depends only on n, the density and the distribution
(and alpha), not on the matrix.

A (synthetic_csc): every column draws col_nnz row indices independently, uniformly or
Zipf-weighted (weight rank^-alpha over a random permutation of the rows, so the hot rows are
scattered rather than adjacent), and a row drawn twice in one column is stored once. A column
therefore holds at most col_nnz entries; fewer when its draws repeat, which Zipf rows make
common. Values are nonzero standard-normal float32.

synthetic_csc returns CSR(A^T) == CSC(A) on the GPU: a torch sparse CSR tensor of shape (n, m)
with int32 column offsets and row indices and float32 values (bench.py loads SuiteSparse matrices
in the same form).
"""

import hashlib
from fractions import Fraction

import numpy as np
import torch


SEED = 42
ZIPF_ALPHA = 1.2
DISTRIBUTIONS = ("uniform", "zipf")

DENSITIES = (
    ("0.001%", Fraction(1, 100_000)),
    ("0.01%", Fraction(1, 10_000)),
    ("0.1%", Fraction(1, 1_000)),
    ("1%", Fraction(1, 100)),
    ("10%", Fraction(1, 10)),
    ("50%", Fraction(1, 2)),
)

DENSITY_BY_LABEL = dict(DENSITIES)


# ---------------------------------------------------------------------------------------------
# x


def nnz_for_density(n, density):
    """(k, clamped): n * density rounded to the nearest integer (halves up), at
    least 1; clamped is True when rounding gave 0."""
    density = Fraction(density)
    p, q = density.numerator, density.denominator

    nearest = (2 * n * p + q) // (2 * q)

    return max(1, nearest), nearest == 0


def sample_indices(n, k, distribution, rng, alpha=ZIPF_ALPHA, c0=0):
    """k distinct column indices of n, uniform or Zipf-weighted from column c0, sorted ascending."""
    if not 1 <= k <= n:
        raise ValueError(f"cannot pick {k} distinct columns of {n}")

    if n > np.iinfo(np.int32).max:
        raise ValueError("column indices exceed int32 range")

    if k == n:
        if distribution not in DISTRIBUTIONS:
            raise ValueError(f"unknown distribution {distribution!r}")
        return np.arange(n, dtype=np.int32)

    if distribution == "uniform":
        indices = rng.choice(n, size=k, replace=False)

    elif distribution == "zipf":
        ranks = (np.arange(n, dtype=np.int64) - c0) % n + 1
        weights = ranks.astype(np.float64) ** -alpha
        probabilities = weights / weights.sum()

        indices = rng.choice(
            n,
            size=k,
            replace=False,
            p=probabilities,
        )

    else:
        raise ValueError(f"unknown distribution {distribution!r}")

    return np.sort(indices).astype(np.int32)


def sample_values(k, rng):
    """k nonzero standard-normal float32 values (zeros are redrawn)."""
    values = rng.standard_normal(k).astype(np.float32)

    zero = values == 0
    while np.any(zero):
        values[zero] = rng.standard_normal(
            np.count_nonzero(zero)
        ).astype(np.float32)
        zero = values == 0

    return values


def x_digest(indices, values):
    """SHA-256 fingerprint of the generated sparse vector."""
    digest = hashlib.sha256()

    digest.update(
        np.ascontiguousarray(indices, dtype=np.int32).tobytes()
    )
    digest.update(
        np.ascontiguousarray(values, dtype=np.float32).tobytes()
    )

    return digest.hexdigest()


def generate_x(n, density_label, distribution, alpha=ZIPF_ALPHA):
    """A reproducible sparse x of length n: (indices int32, values float32, info)."""
    density = DENSITY_BY_LABEL[density_label]
    k, clamped = nnz_for_density(n, density)

    # Reset the generator for every workload.
    rng = np.random.default_rng(SEED)

    # The Zipf starting column, from a generator of its own so that it depends only on n.
    c0 = int(np.random.default_rng(SEED).integers(n)) if distribution == "zipf" else 0

    indices = sample_indices(n, k, distribution, rng, alpha, c0)
    values = sample_values(k, rng)

    info = {
        "density_label": density_label,
        "nnz_x": k,
        "density_clamped": clamped,
        "x_distribution": distribution,
        "x_alpha": alpha if distribution == "zipf" else None,
        "x_seed": SEED,
        "x_sha256": x_digest(indices, values),
    }

    return indices, values, info


# ---------------------------------------------------------------------------------------------
# A


def _csc_on_gpu(col_offsets, row_indices, values, m, n):
    """CSR(A^T) == CSC(A) as a torch sparse CSR tensor of shape (n, m) on the GPU."""
    return torch.sparse_csr_tensor(
        torch.as_tensor(col_offsets, dtype=torch.int32).cuda(),
        torch.as_tensor(row_indices, dtype=torch.int32).cuda(),
        torch.as_tensor(values, dtype=torch.float32).cuda(),
        (n, m),
        check_invariants=False,
    )


def synthetic_csc(m, n, col_nnz, rows="uniform", alpha=ZIPF_ALPHA, seed=SEED):
    """A reproducible synthetic m x n matrix: (CSR(A^T) on the GPU, info). See the module
    docstring for the model."""
    if not (1 <= m <= np.iinfo(np.int32).max and 1 <= n <= np.iinfo(np.int32).max):
        raise ValueError(f"dimensions {m} x {n} out of int32 range")
    if col_nnz < 0:
        raise ValueError("col_nnz must be non-negative")
    rng = np.random.default_rng(seed)
    draws = n * col_nnz

    if rows == "uniform":
        drawn = rng.integers(m, size=draws, dtype=np.int64)
    elif rows == "zipf":
        rank = rng.permutation(m).astype(np.float64) + 1  # rank of each row
        cumulative = np.cumsum(rank ** -alpha)
        drawn = np.searchsorted(cumulative, rng.random(draws) * cumulative[-1], side="right")
        drawn = np.minimum(drawn, m - 1)  # in case float rounding reaches past the last row
    else:
        raise ValueError(f"unknown row distribution {rows!r}")

    # Sorting (column, row) keys orders the entries column-major with ascending rows, and
    # unique() drops a row drawn twice in one column.
    keys = np.unique(np.repeat(np.arange(n, dtype=np.int64), col_nnz) * m + drawn)
    column, row = keys // m, keys % m
    values = sample_values(keys.size, rng)
    col_offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(column, minlength=n), out=col_offsets[1:])

    digest = hashlib.sha256()
    for array in (col_offsets.astype(np.int32), row.astype(np.int32), values):
        digest.update(np.ascontiguousarray(array).tobytes())

    info = {
        "matrix": f"synthetic_{m}x{n}_c{col_nnz}_{rows}" + (f"{alpha:g}" if rows == "zipf" else ""),
        "m": m, "n": n, "nnz_a": int(keys.size),
        "col_nnz": col_nnz, "rows": rows,
        "rows_alpha": alpha if rows == "zipf" else None,
        "a_seed": seed,
        "a_sha256": digest.hexdigest(),
    }
    return _csc_on_gpu(col_offsets, row, values, m, n), info

