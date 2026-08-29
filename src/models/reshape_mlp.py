"""Trainable MLP reshape module for RoCR embeddings."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class MLPReshape(nn.Module):
    """Project 384-dimensional MiniLM embeddings into 64 dimensions."""

    def __init__(
        self,
        input_dim: int = 384,
        output_dim: int = 64,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or output_dim <= 0:
            raise ValueError("input_dim and output_dim must be positive.")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, embedding: Tensor) -> Tensor:
        if embedding.ndim != 2 or embedding.shape[-1] != self.input_dim:
            raise ValueError(
                "MLPReshape input must have shape "
                f"(batch, {self.input_dim})."
            )
        return self.layers(embedding)


__all__ = ["MLPReshape"]
