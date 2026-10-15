"""Loading SuiteSparse matrices as torch sparse tensors.

Conversion into nacho tensor classes lives in the nacho package itself
(nacho.to_csr and friends).
"""

import os

import pandas as pd
import torch

import nacho

import config


def _candidate_paths(name):
    """The places `name` can sit under SUITESPARSE_DIR.

    A SuiteSparse tarball unpacks into a directory named after the matrix, so
    `1138_bus.mtx` arrives as `1138_bus/1138_bus.mtx`. Files placed directly in
    SUITESPARSE_DIR are accepted too.
    """
    return (config.SUITESPARSE_DIR / name,
            config.SUITESPARSE_DIR / name.removesuffix(".mtx") / name)


def matrix_path(name):
    """Where `name` can be read from, or None if it is unusable on this machine."""
    for candidate in _candidate_paths(name):
        if candidate.is_file() and os.access(candidate, os.R_OK):
            return candidate
    return None


def parsable(path):
    """Whether parse2D can read the file, judged from its Matrix Market banner.

    The banner is `%%MatrixMarket <object> <format> <field> <symmetry>`. parse2D reads a
    coordinate list of real values, and expects `rows cols nnz` on the dimension line --
    an `array` file gives only `rows cols`, so the missing count is read as garbage.
    """
    with open(path, errors="replace") as banner:
        fields = banner.readline().split()
    return (len(fields) > 4
            and fields[2] == "coordinate"
            and fields[3] == "real"
            and fields[4] in ("general", "symmetric", "skew-symmetric"))


def matrix_list():
    """SuiteSparse matrices readable on this machine, ascending by nnz."""
    df = pd.read_csv(config.STATS_CSV)
    df.columns = ["name", "nnz", "percent_nnz", "total_elements", "rows", "columns"]

    df["nnz"] = df["nnz"].astype(int)
    df["total_elements"] = df["total_elements"].astype(int)
    df["rows"] = df["rows"].astype(int)
    df["columns"] = df["columns"].astype(int)
    df["percent_nnz"] = df["percent_nnz"].astype(float)

    config.require_dataset_dir(config.SUITESPARSE_DIR, "SuiteSparse", "NACHO_SUITESPARSE_DIR")

    usable = df["name"].apply(lambda f: matrix_path(f) is not None)
    on_disk = df["name"].apply(lambda f: any(c.is_file() for c in _candidate_paths(f)))
    unreadable = int((on_disk & ~usable).sum())
    if unreadable:
        print(f"  {unreadable} matrices under {config.SUITESPARSE_DIR} are not readable "
              f"and were skipped")

    df = df[usable]

    supported = df["name"].apply(lambda f: parsable(matrix_path(f)))
    unsupported = int((~supported).sum())
    if unsupported:
        print(f"  {unsupported} matrices are not real-valued coordinate Matrix Market "
              f"files and were skipped")
    df = df[supported]

    if df.empty:
        raise FileNotFoundError(
            f"No matrices from {config.STATS_CSV.name} found in {config.SUITESPARSE_DIR}.\n"
            f"Set NACHO_SUITESPARSE_DIR to the directory holding the SuiteSparse .mtx files.")
    return df.sort_values(by=["nnz"], ascending=[True])


def parse_matrix(matrix, return_coo=False, device="cuda"):
    """Load a .mtx as a torch sparse tensor, CSR unless return_coo."""
    coo = nacho.parse2D(str(matrix_path(matrix)))

    row = coo.row.to(dtype=torch.long, device=device)
    col = coo.col.to(dtype=torch.long, device=device)
    indices = torch.stack([row, col], dim=0)
    values = coo.data.to(dtype=torch.float32, device=device)
    tensor = torch.sparse_coo_tensor(indices, values, (coo.N, coo.M))

    if return_coo:
        return tensor
    return tensor.to_sparse_csr()


def _compressed(major, minor, values, shape):
    """Construct a sparse CSR tensor on the GPU from CPU COO arrays.

    Sort entries and merge duplicates on the CPU, then transfer only the
    final offsets, indices, and values to the GPU. This avoids temporary
    GPU allocations during COO-to-CSR conversion.
    """
    n_major, n_minor = shape
    key = major.long() * n_minor
    key += minor.long()
    key, perm = torch.sort(key)
    values = values[perm]
    del perm
    if bool((key[1:] == key[:-1]).any()):
        # Duplicate entries are summed, as coalesce() would.
        key, inverse = torch.unique_consecutive(key, return_inverse=True)
        values = torch.zeros(key.numel(), dtype=values.dtype).index_add_(0, inverse, values)
    starts = torch.arange(n_major + 1, dtype=torch.long) * n_minor
    crow = torch.searchsorted(key, starts).to(torch.int32)
    col = (key % n_minor).to(torch.int32)
    del key
    return torch.sparse_csr_tensor(crow.cuda(), col.cuda(), values.cuda(), shape,
                                   check_invariants=False)


def load_csc(matrix):
    """Load CSC(A) as CSR(A^T) on the GPU with int32 indices.

    Construct the compressed representation on the CPU and transfer only
    the final buffers to the GPU, avoiding large temporary GPU allocations.
    """
    coo = nacho.parse2D(str(matrix_path(matrix)))
    return _compressed(coo.col, coo.row, coo.data, (coo.M, coo.N))


def parse_vector(matrix):
    """Load a .mtx flattened column-major into a sorted (indices, values, length)."""
    coo = nacho.parse2D(str(matrix_path(matrix)))

    row = coo.row.to(dtype=torch.long, device="cuda")
    col = coo.col.to(dtype=torch.long, device="cuda")
    indices = col * coo.N + row
    indices, _ = torch.sort(indices)
    values = coo.data.to(dtype=torch.float32, device="cuda")
    return indices, values, coo.N * coo.M
