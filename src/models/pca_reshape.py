"""Frozen PCA projection for controlled 384d-to-64d RoCR ablations."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn


class PCAReshape(nn.Module):
    """Apply a fitted, non-whitened PCA transform as a frozen Torch module."""

    def __init__(self, mean: Tensor, components: Tensor) -> None:
        super().__init__()
        if mean.ndim != 1:
            raise ValueError("PCA mean must be one-dimensional.")
        if components.ndim != 2 or components.shape[1] != mean.shape[0]:
            raise ValueError("PCA components must have shape (output_dim, input_dim).")
        if not mean.is_floating_point() or not components.is_floating_point():
            raise TypeError("PCA parameters must be floating point.")
        if not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(components).all()):
            raise ValueError("PCA parameters must be finite.")

        self.input_dim = int(mean.shape[0])
        self.output_dim = int(components.shape[0])
        self.register_buffer("mean", mean.detach().clone())
        self.register_buffer("components", components.detach().clone())

    @classmethod
    def from_numpy(cls, mean: np.ndarray, components: np.ndarray) -> "PCAReshape":
        return cls(
            torch.as_tensor(np.asarray(mean), dtype=torch.float32),
            torch.as_tensor(np.asarray(components), dtype=torch.float32),
        )

    def forward(self, embedding: Tensor) -> Tensor:
        if embedding.ndim != 2 or embedding.shape[-1] != self.input_dim:
            raise ValueError(
                "PCAReshape input must have shape "
                f"(batch, {self.input_dim})."
            )
        mean = self.mean.to(device=embedding.device, dtype=embedding.dtype)
        components = self.components.to(
            device=embedding.device,
            dtype=embedding.dtype,
        )
        return (embedding - mean) @ components.T


__all__ = ["PCAReshape"]
