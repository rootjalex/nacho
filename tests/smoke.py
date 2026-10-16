"""Correctness check for the generated kernels against scipy on small random inputs.

Run this after rebuilding the extension and before any timing work:

    python tests/smoke.py

Kernels absent from the build are reported as skipped rather than failing, so this works
whatever subset `./build/compiler --kernels ...` last emitted.
"""

import functools
import sys

import numpy as np
import scipy.sparse as sp
import torch

import nacho


RNG = np.random.default_rng(0)
ROWS, COLS, DENSITY = 200, 180, 0.05
SHAPE_3D, NNZ_3D = (40, 30, 25), 900
TOLERANCE = 1e-4


def random_csr(rows=ROWS, cols=COLS):
    matrix = sp.random(rows, cols, density=DENSITY, format="csr", dtype=np.float32,
                       random_state=RNG.integers(2**31))
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix


def random_coo_3d():
    """Sorted, deduplicated (coordinates, values) for a 3D tensor."""
    coordinates = np.unique(
        np.stack([RNG.integers(0, extent, NNZ_3D) for extent in SHAPE_3D], axis=1), axis=0)
    return coordinates, RNG.random(coordinates.shape[0]).astype(np.float32)


def as_torch_csr(matrix):
    return torch.sparse_csr_tensor(
        torch.from_numpy(matrix.indptr.astype(np.int32)),
        torch.from_numpy(matrix.indices.astype(np.int32)),
        torch.from_numpy(matrix.data.astype(np.float32)),
        size=matrix.shape,
    )


def buffer(array):
    """A kernel result buffer as a numpy array, whichever device it was produced on."""
    if array.is_cuda:
        torch.cuda.synchronize()
    return array.cpu().numpy()


def from_csr_result(result):
    """nacho CSR_cpu / CSR_gpu -> scipy CSR."""
    return sp.csr_matrix(
        (buffer(result.values), buffer(result.dim_j_indices), buffer(result.dim_j_offsets)),
        shape=(int(result.shape[0]), int(result.shape[1])),
    )


def from_dcsr_result(result, shape):
    """nacho DCSR_cpu / DCSR_gpu -> scipy CSR, re-expanding the compressed row dimension."""
    row_ids = buffer(result.dim_i_indices)
    offsets = buffer(result.dim_j_offsets)
    indptr = np.zeros(shape[0] + 1, dtype=np.int64)
    indptr[row_ids + 1] = offsets[1:] - offsets[:-1]
    return sp.csr_matrix(
        (buffer(result.values), buffer(result.dim_j_indices), np.cumsum(indptr)),
        shape=shape,
    )


def from_coo_result(result):
    """nacho COO_cpu / COO_gpu -> scipy CSR."""
    return sp.coo_matrix(
        (buffer(result.values), (buffer(result.dim_i_indices), buffer(result.dim_j_indices))),
        shape=(int(result.shape[0]), int(result.shape[1])),
    ).tocsr()


def from_coo3_result(result):
    """nacho COO3_cpu / COO3_gpu -> {(i, j, k): value}, since scipy has no 3D sparse type."""
    return {
        (int(i), int(j), int(k)): float(v)
        for i, j, k, v in zip(buffer(result.dim_i_indices), buffer(result.dim_j_indices),
                              buffer(result.dim_k_indices), buffer(result.values))
    }


def from_csf3_result(result):
    """nacho CSF3_cpu / CSF3_gpu -> {(i, j, k): value}, since scipy has no 3D sparse type."""
    dim_i_indices = buffer(result.dim_i_indices)
    dim_j_offsets, dim_j_indices = buffer(result.dim_j_offsets), buffer(result.dim_j_indices)
    dim_k_offsets, dim_k_indices = buffer(result.dim_k_offsets), buffer(result.dim_k_indices)
    values = buffer(result.values)

    entries = {}
    for i_p, i in enumerate(dim_i_indices):
        for j_p in range(dim_j_offsets[i_p], dim_j_offsets[i_p + 1]):
            for k_p in range(dim_k_offsets[j_p], dim_k_offsets[j_p + 1]):
                entries[(int(i), int(dim_j_indices[j_p]), int(dim_k_indices[k_p]))] = \
                    float(values[k_p])
    return entries


def matches(actual, expected):
    if isinstance(actual, np.ndarray):
        return actual.shape == expected.shape and np.allclose(actual, expected, atol=TOLERANCE)
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            return False
        return all(abs(actual[key] - expected[key]) < TOLERANCE for key in expected)
    actual = actual.tocsr()
    actual.sum_duplicates()
    actual.sort_indices()
    expected = expected.tocsr()
    expected.eliminate_zeros()
    expected.sum_duplicates()
    expected.sort_indices()
    difference = abs(actual - expected)
    return difference.nnz == 0 or difference.max() < TOLERANCE


# Each case takes the device its kernel runs on and returns (actual, expected).
def case_csr_add(device):
    a, b = random_csr(), random_csr()
    result = kernel("csr_add", device)(
        nacho.to_csr(as_torch_csr(a), device), nacho.to_csr(as_torch_csr(b), device))
    return from_csr_result(result), a + b


def case_csr_add_3(device):
    a, b, c = random_csr(), random_csr(), random_csr()
    result = kernel("csr_add_3", device)(
        nacho.to_csr(as_torch_csr(a), device), nacho.to_csr(as_torch_csr(b), device),
        nacho.to_csr(as_torch_csr(c), device))
    return from_csr_result(result), a + b + c


def case_csr_mul(device):
    a, b = random_csr(), random_csr()
    result = kernel("csr_mul", device)(
        nacho.to_csr(as_torch_csr(a), device), nacho.to_csr(as_torch_csr(b), device))
    return from_csr_result(result), a.multiply(b)


def case_dcsr_add(device):
    a, b = random_csr(), random_csr()
    result = kernel("dcsr_add", device)(
        nacho.to_dcsr(as_torch_csr(a), device), nacho.to_dcsr(as_torch_csr(b), device))
    return from_dcsr_result(result, a.shape), a + b


def case_dcsr_mul(device):
    a, b = random_csr(), random_csr()
    result = kernel("dcsr_mul", device)(
        nacho.to_dcsr(as_torch_csr(a), device), nacho.to_dcsr(as_torch_csr(b), device))
    return from_dcsr_result(result, a.shape), a.multiply(b)


def case_dcsr_mul_without_recursive_partitioning(device):
    a, b = random_csr(), random_csr()
    result = kernel("dcsr_mul_without_recursive_partitioning", device)(
        nacho.to_dcsr(as_torch_csr(a), device), nacho.to_dcsr(as_torch_csr(b), device))
    return from_dcsr_result(result, a.shape), a.multiply(b)


def case_coo_add(device):
    a, b = random_csr(), random_csr()
    to_coo = lambda m: nacho.to_coo(as_torch_csr(m).to_sparse_coo(), device)
    result = kernel("coo_add", device)(to_coo(a), to_coo(b))
    return from_coo_result(result), a + b


def case_coo_mul(device):
    a, b = random_csr(), random_csr()
    to_coo = lambda m: nacho.to_coo(as_torch_csr(m).to_sparse_coo(), device)
    result = kernel("coo_mul", device)(to_coo(a), to_coo(b))
    return from_coo_result(result), a.multiply(b)


def case_coo_csr_add(device):
    """Mixed operands: a CSR left-hand side and a COO right-hand side, giving CSR."""
    a, b = random_csr(), random_csr()
    result = kernel("coo_csr_add", device)(
        nacho.to_csr(as_torch_csr(a), device),
        nacho.to_coo(as_torch_csr(b).to_sparse_coo(), device))
    return from_csr_result(result), a + b


def _expected_sum(a_coordinates, a_values, b_coordinates, b_values):
    """The union of two coordinate lists, summing values where they coincide."""
    expected = {tuple(int(x) for x in c): float(v) for c, v in zip(a_coordinates, a_values)}
    for coordinate, value in zip(b_coordinates, b_values):
        key = tuple(int(x) for x in coordinate)
        expected[key] = expected.get(key, 0.0) + float(value)
    return expected


def case_csf_add(device):
    a_coordinates, a_values = random_coo_3d()
    b_coordinates, b_values = random_coo_3d()
    result = kernel("csf_add", device)(
        nacho.to_csf3(a_coordinates, a_values, SHAPE_3D, device),
        nacho.to_csf3(b_coordinates, b_values, SHAPE_3D, device))

    return from_csf3_result(result), _expected_sum(a_coordinates, a_values,
                                                   b_coordinates, b_values)


def case_spgemm(device):
    """Contracts j out of a[i,j] * b[j,k], so the inner dimensions have to agree."""
    a, b = random_csr(ROWS, COLS), random_csr(COLS, ROWS)
    result = kernel("spgemm", device)(
        nacho.to_csr(as_torch_csr(a), device), nacho.to_csr(as_torch_csr(b), device))
    return from_csr_result(result), a @ b


def case_sssmm(device):
    """The same contraction, masked by a third operand over the result's coordinates."""
    a, b = random_csr(ROWS, COLS), random_csr(COLS, ROWS)
    c = random_csr(ROWS, ROWS)
    result = kernel("sssmm", device)(
        nacho.to_csr(as_torch_csr(a), device), nacho.to_csr(as_torch_csr(b), device),
        nacho.to_csr(as_torch_csr(c), device))
    return from_csr_result(result), (a @ b).multiply(c)


def case_spmv_dense_x(device):
    """y = A x with A in CSC: each column j scatters into a dense y. The kernel's CSC layout
    is the CSR class over transposed data, so A is passed as the CSR of its transpose."""
    a = random_csr(ROWS, COLS)
    x = RNG.random(COLS).astype(np.float32)
    dense_vector = nacho.DenseVector_cpu if device == "cpu" else nacho.DenseVector_gpu
    result = kernel("spmv_dense_x", device)(
        nacho.to_csr(as_torch_csr(a.T.tocsr()), device),
        dense_vector(torch.from_numpy(x).to(device), torch.tensor([COLS], dtype=torch.int32)))
    return buffer(result.values), a @ x


def _spmv_sparse_x(name, device):
    """case_spmv with x sparse: only the columns of A that x selects are visited."""
    a = random_csr(ROWS, COLS)
    x = sp.random(COLS, 1, density=0.2, format="csc", dtype=np.float32,
                  random_state=RNG.integers(2**31))
    x.sort_indices()
    result = kernel(name, device)(
        nacho.to_csr(as_torch_csr(a.T.tocsr()), device),
        nacho.to_sparse_vector(torch.from_numpy(x.indices.astype(np.int32)),
                               torch.from_numpy(x.data), COLS, device))
    return result, a @ x


def case_spmv_sparse_x_dense_y(device):
    result, expected = _spmv_sparse_x("spmv_sparse_x_dense_y", device)
    return buffer(result.values), expected.toarray().ravel()


def case_spmv_sparse_x_sparse_y(device):
    """y is sparse too. Its class is shared with x's, so the indices it holds are i's but
    the field is named after j."""
    result, expected = _spmv_sparse_x("spmv_sparse_x_sparse_y", device)
    expected = expected.tocoo()
    return ({(int(i),): float(v) for i, v in zip(buffer(result.dim_j_indices),
                                                 buffer(result.values))},
            {(int(i),): float(v) for i, v in zip(expected.row, expected.data)})


def case_spmv_sparse_x_sparse_y_radix(device):
    """The same ESC with a device-wide radix sort instead of the segmented sort."""
    result, expected = _spmv_sparse_x("spmv_sparse_x_sparse_y_radix", device)
    expected = expected.tocoo()
    return ({(int(i),): float(v) for i, v in zip(buffer(result.dim_j_indices),
                                                 buffer(result.values))},
            {(int(i),): float(v) for i, v in zip(expected.row, expected.data)})


def case_spmv_sparse_x_sparse_y_radix_vs_segmented(device):
    """Device-wide radix sort and segmented sort ESC on the same large input (see
    _many_contributions). Each is first checked against an independent float64
    reference, so a bug both share cannot pass: sorted, unique indices, exactly the rows
    some selected column stores, and values within tolerance. Then they must match each
    other, up to rounding (the two sorts may order the values of equal keys
    differently)."""
    a, x_indices, x_values = _many_contributions()
    x = np.zeros(a.shape[1])
    x[x_indices] = x_values
    y = a.astype(np.float64) @ x
    reference = {(int(i),): float(y[i]) for i in np.unique(a[:, x_indices].tocoo().row)}
    outputs = []
    for name in ("spmv_sparse_x_sparse_y_radix", "spmv_sparse_x_sparse_y"):
        result = kernel(name, device)(
            nacho.to_csr(as_torch_csr(a.T.tocsr()), device),
            nacho.to_sparse_vector(torch.from_numpy(x_indices.astype(np.int32)),
                                   torch.from_numpy(x_values.astype(np.float32)),
                                   a.shape[1], device))
        indices = buffer(result.dim_j_indices)
        if np.any(np.diff(indices) <= 0):
            raise AssertionError(f"{name}: output indices are not sorted and unique")
        output = {(int(i),): float(v) for i, v in zip(indices, buffer(result.values))}
        if not matches(output, reference):
            raise AssertionError(f"{name}: result differs from the float64 reference")
        outputs.append(output)
    return outputs[0], outputs[1]


# Sparse-x inputs that reach paths random ones do not: empty-result early exit,
# contraction with no products, and rows whose contributions cancel. Each returns
# (A as scipy CSR, x's indices, x's values).
def _empty_x():
    return random_csr(ROWS, COLS), np.zeros(0, np.int32), np.zeros(0, np.float32)


def _empty_columns():
    """x selects only columns of A that store nothing, so nothing is contributed."""
    a = random_csr(ROWS, COLS).tolil()
    a[:, 10:20] = 0
    a = a.tocsr()
    a.eliminate_zeros()
    return a, np.arange(10, 20), RNG.random(10).astype(np.float32)


def _cancellation():
    """Columns come in identical pairs and x gives each pair +v and -v, so every row
    a selected column stores is zero valued, but still stored in a sparse y."""
    base = random_csr(ROWS, COLS // 2)
    v = RNG.random(COLS // 2).astype(np.float32)
    return (sp.hstack([base, base]).tocsr(), np.arange(2 * (COLS // 2)),
            np.concatenate([v, -v]))


def _many_contributions():
    """About 5e6 contributions, far more than one thread block sorts, which is where a
    device-wide radix sort and a segmented sort of the single segment part ways."""
    n, nnz = 200000, 10_000_000
    # From coordinates: sp.random would sample positions out of all n * n.
    a = sp.csr_matrix((RNG.random(nnz).astype(np.float32),
                       (RNG.integers(0, n, nnz), RNG.integers(0, n, nnz))), shape=(n, n))
    a.sum_duplicates()
    a.sort_indices()
    x_indices = np.sort(RNG.choice(200000, 100000, replace=False))
    return a, x_indices, RNG.random(100000).astype(np.float32)


SPARSE_X_EDGE_INPUTS = {"empty x": _empty_x, "empty columns": _empty_columns,
                        "cancellation": _cancellation,
                        "many contributions": _many_contributions}


def _spmv_sparse_x_edge_case(name, build):
    """A case running kernel `name` on one SPARSE_X_EDGE_INPUTS input. The expected
    sparse y holds every row a selected column stores, as nacho does, even where the
    contributions cancel (scipy's own product would drop those)."""
    def run(device):
        a, x_indices, x_values = build()
        k = a.shape[1]
        result = kernel(name, device)(
            nacho.to_csr(as_torch_csr(a.T.tocsr()), device),
            nacho.to_sparse_vector(torch.from_numpy(x_indices.astype(np.int32)),
                                   torch.from_numpy(x_values.astype(np.float32)), k, device))
        x = np.zeros(k)
        x[x_indices] = x_values
        y = a.astype(np.float64) @ x
        if name.endswith("dense_y"):
            return buffer(result.values), y
        rows = np.unique(a[:, x_indices].tocoo().row)
        return ({(int(i),): float(v) for i, v in zip(buffer(result.dim_j_indices),
                                                     buffer(result.values))},
                {(int(i),): float(y[i]) for i in rows})
    return run


def _expected_inner_product(a_coordinates, a_values, b_coordinates, b_values):
    """Sum over the coordinates the two tensors share."""
    a_entries = {tuple(int(x) for x in c): float(v)
                 for c, v in zip(a_coordinates, a_values)}
    return sum(a_entries[key] * float(value)
               for coordinate, value in zip(b_coordinates, b_values)
               if (key := tuple(int(x) for x in coordinate)) in a_entries)


def case_inner_prod(device):
    """Reduces every dimension away, so the result is a single value."""
    a_coordinates, a_values = random_coo_3d()
    b_coordinates, b_values = random_coo_3d()
    result = kernel("inner_prod", device)(
        nacho.to_csf3(a_coordinates, a_values, SHAPE_3D, device),
        nacho.to_csf3(b_coordinates, b_values, SHAPE_3D, device))

    expected = _expected_inner_product(a_coordinates, a_values, b_coordinates, b_values)
    return {(): float(buffer(result.values)[0])}, {(): expected}


def case_inner_prod_coo(device):
    """The same contraction over a flat coordinate list rather than a level tree."""
    a_coordinates, a_values = random_coo_3d()
    b_coordinates, b_values = random_coo_3d()
    result = kernel("inner_prod_coo", device)(
        nacho.to_coo3(a_coordinates, a_values, SHAPE_3D, device),
        nacho.to_coo3(b_coordinates, b_values, SHAPE_3D, device))

    expected = _expected_inner_product(a_coordinates, a_values, b_coordinates, b_values)
    return {(): float(buffer(result.values)[0])}, {(): expected}


def case_coo3d_add(device):
    a_coordinates, a_values = random_coo_3d()
    b_coordinates, b_values = random_coo_3d()
    result = kernel("coo3d_add", device)(
        nacho.to_coo3(a_coordinates, a_values, SHAPE_3D, device),
        nacho.to_coo3(b_coordinates, b_values, SHAPE_3D, device))

    return from_coo3_result(result), _expected_sum(a_coordinates, a_values,
                                                   b_coordinates, b_values)


CASES = [
    ("csr_add", case_csr_add),
    ("csr_add_3", case_csr_add_3),
    ("csr_mul", case_csr_mul),
    ("dcsr_add", case_dcsr_add),
    ("dcsr_mul", case_dcsr_mul),
    ("dcsr_mul_without_recursive_partitioning",
     case_dcsr_mul_without_recursive_partitioning),
    ("coo_add", case_coo_add),
    ("coo_mul", case_coo_mul),
    ("coo_csr_add", case_coo_csr_add),
    ("csf_add", case_csf_add),
    ("coo3d_add", case_coo3d_add),
    ("inner_prod", case_inner_prod),
    ("inner_prod_coo", case_inner_prod_coo),
    ("spmv_dense_x", case_spmv_dense_x),
    ("spmv_sparse_x_dense_y", case_spmv_sparse_x_dense_y),
    ("spmv_sparse_x_sparse_y", case_spmv_sparse_x_sparse_y),
    ("spmv_sparse_x_sparse_y_radix", case_spmv_sparse_x_sparse_y_radix),
    ("spmv_sparse_x_sparse_y_radix (matches segmented)",
     case_spmv_sparse_x_sparse_y_radix_vs_segmented),
    ("spgemm", case_spgemm),
    ("sssmm", case_sssmm),
] + [
    # "<kernel> (<input>)": the kernel is the part before the space.
    (f"{name} ({label})", _spmv_sparse_x_edge_case(name, build))
    for name in ("spmv_sparse_x_dense_y", "spmv_sparse_x_sparse_y",
                 "spmv_sparse_x_sparse_y_radix")
    for label, build in SPARSE_X_EDGE_INPUTS.items()
]

DEVICES = ["cpu", "cuda"]

# Set by main(): when true, GPU kernels run with their occupancy-guided launch
# configuration (<entry point>_launch_config()) instead of the 256x256 default.
OCCUPANCY = False


def entry_point(name, device):
    """Name of the generated wrapper for a kernel on a device."""
    return f"{'cpu' if device == 'cpu' else 'gpu'}_{name}_f32"


def kernel(name, device):
    entry = getattr(nacho, entry_point(name, device))
    if OCCUPANCY and device != "cpu":
        num_blocks, threads_per_block = launch_config(name)
        return functools.partial(entry, num_blocks=num_blocks, threads_per_block=threads_per_block)
    return entry


def launch_config(name):
    return getattr(nacho, entry_point(name, "cuda") + "_launch_config")()


def main():
    global OCCUPANCY
    failures = 0
    # Each device at the default launch configuration, then the GPU again at the
    # occupancy-guided one.
    for device, occupancy in [(device, False) for device in DEVICES] + [("cuda", True)]:
        OCCUPANCY = occupancy
        for name, run in CASES:
            kernel_name, _, variant = name.partition(" ")
            entry = entry_point(kernel_name, device)
            label = f"{entry} {variant}" if variant else entry
            if not hasattr(nacho, entry):
                print(f"  SKIP  {label} (not in this build)")
                continue
            try:
                if occupancy:
                    label += " [occupancy %dx%d]" % launch_config(kernel_name)
                actual, expected = run(device)
            except Exception as error:  # noqa: BLE001 - report and keep going
                print(f"  ERROR {label}: {type(error).__name__}: {error}")
                failures += 1
                continue
            if matches(actual, expected):
                print(f"  ok    {label}")
            else:
                print(f"  FAIL  {label}: result differs from the reference")
                failures += 1

    print(f"\n{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
