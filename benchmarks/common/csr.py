"""Convert CSR tensors between PyTorch, baseline, and generated kernel types.

Reuse GPU buffers when their dtypes match (int32 indices, float32 values);
otherwise, cast them to the required dtypes.
"""

import torch

import nacho


def to_baseline_csr(csr, device):
    """A torch sparse CSR as the class the hand-written comparison kernels take."""
    cls = nacho.BaselineCSR_cpu if device == "cpu" else nacho.BaselineCSR_gpu
    return cls(
        csr.crow_indices().to(dtype=torch.int32, device=device),
        csr.col_indices().to(dtype=torch.int32, device=device),
        csr.values().to(dtype=torch.float32, device=device),
        torch.tensor([csr.shape[0], csr.shape[1]], dtype=torch.int32),
    )


def as_nacho_csr(baseline, device="cuda"):
    """A baseline kernel's result as the class the generated kernels take.

    Nothing is copied, so the baseline result has to outlive whatever reads through it.
    """
    cls = nacho.CSR_cpu if device == "cpu" else nacho.CSR_gpu
    return cls(baseline.indptr, baseline.indices, baseline.values, baseline.shape)
