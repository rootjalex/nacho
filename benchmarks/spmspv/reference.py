"""The float64 SpMSpV reference and the sparse-output check (GPU; torch).

- y's indices must be sorted, unique and in [0, m), with one value per index.
- y is compared as a dense vector, a row it does not store counting as 0: every row i, stored or
  not, must be within RTOL * (|A| |x|)_i + ATOL of the float64 sum. So a row whose contributions
  cancel may be stored (as ~0) or omitted, while a missing or extra nonzero fails. The bound scales
  with the magnitude of the terms summed rather than with |y|: implementations accumulate in
  different orders (with atomics, not even the same order run to run), and when terms cancel, y can
  be near zero while the rounding error stays proportional to the terms.
"""

import torch

RTOL = 1e-4
ATOL = 1e-6

# Nonzeros of A visited per step, so the temporaries stay a fixed size rather than several times A.
CHUNK = 1 << 25


def reference(A, x_indices, x_values):
    """(y float64[m], |A||x| float64[m], pattern: the sorted int64 rows that receive at least one
    contribution, number of contributions W), computed directly from A = CSR(A^T) == CSC(A): every
    stored a[i, j] whose column j is in x contributes a[i, j] * x[j] to y[i]."""
    n, m = A.shape
    col_offsets, rows_of_entry, values = A.crow_indices(), A.col_indices(), A.values()
    in_x = torch.zeros(n, dtype=torch.bool, device="cuda")
    in_x[x_indices.long()] = True
    x_dense = torch.zeros(n, dtype=torch.float64, device="cuda")
    x_dense[x_indices.long()] = x_values.double()

    y = torch.zeros(m, dtype=torch.float64, device="cuda")
    bound = torch.zeros(m, dtype=torch.float64, device="cuda")
    stored = torch.zeros(m, dtype=torch.bool, device="cuda")
    contributions = 0
    for begin in range(0, values.numel(), CHUNK):
        stop = min(begin + CHUNK, values.numel())
        position = torch.arange(begin, stop, dtype=col_offsets.dtype, device="cuda")
        column = torch.searchsorted(col_offsets, position, right=True) - 1
        selected = in_x[column]
        rows = rows_of_entry[begin:stop][selected].long()
        terms = values[begin:stop][selected].double() * x_dense[column[selected]]
        y.index_add_(0, rows, terms)
        bound.index_add_(0, rows, terms.abs())
        stored[rows] = True
        contributions += int(selected.sum())
    return y, bound, stored.nonzero().squeeze(1), contributions


def check_sparse(label, indices, values, expected):
    """Whether (indices, values) is the reference's y; prints why not."""
    y_ref, bound = expected[0], expected[1]
    m = y_ref.numel()
    indices = indices.long()
    if indices.numel() != values.numel():
        print(f"  {label} has {indices.numel()} indices but {values.numel()} values")
        return False
    if indices.numel() > 1 and not bool((indices[1:] > indices[:-1]).all()):
        print(f"  {label} indices are not sorted and unique")
        return False
    if indices.numel() and (int(indices[0]) < 0 or int(indices[-1]) >= m):
        print(f"  {label} indices are outside [0, {m})")
        return False
    y = torch.zeros(m, dtype=torch.float64, device=y_ref.device)
    y[indices] = values.double()
    tolerance = RTOL * bound + ATOL
    excess = (y - y_ref).abs() - tolerance
    if not bool((excess <= 0).all()):  # a NaN fails too
        row = int(excess.nan_to_num(nan=float("inf")).argmax())
        stored = bool((indices == row).any())
        print(f"  {label} max error at row {row} ({'stored' if stored else 'not stored'}): "
              f"result={float(y[row])} ref={float(y_ref[row])} tolerance={float(tolerance[row])}")
        return False
    return True
