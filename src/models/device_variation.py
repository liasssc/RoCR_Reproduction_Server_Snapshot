"""Differentiable FeFET2 device-variation simulation for RoCR."""

from __future__ import annotations

import torch
from torch import Tensor, nn


DEVICE_SIGMAS = {
    "FeFET2": [
        0.0067,
        0.0135,
        0.0135,
        0.0067,
    ],
}


class DeviceVariation(nn.Module):
    """Apply fake-int8 quantization and noisy four-cell FeFET2 storage."""

    def __init__(
        self,
        embedding_dim: int = 64,
        precision: str = "int8",
        device_name: str = "FeFET2",
        global_sigma: float | None = None,
    ) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if precision != "int8":
            raise ValueError("DeviceVariation currently supports int8 only.")
        if device_name not in DEVICE_SIGMAS:
            supported = ", ".join(sorted(DEVICE_SIGMAS))
            raise ValueError(
                f"Unsupported device_name {device_name!r}; "
                f"supported devices: {supported}."
            )
        if global_sigma is not None and global_sigma < 0:
            raise ValueError("global_sigma must be non-negative or None.")

        self.embedding_dim = embedding_dim
        self.precision = precision
        self.device_name = device_name
        self.global_sigma = (
            None if global_sigma is None else float(global_sigma)
        )
        self.register_buffer(
            "cell_levels",
            torch.tensor([0.0, 1.0, 2.0, 3.0]),
        )
        self.register_buffer(
            "sigma_by_level",
            torch.tensor(
                DEVICE_SIGMAS[device_name],
                dtype=torch.float32,
            ),
        )

    @staticmethod
    def _ste_round(value: Tensor) -> Tensor:
        """Round in forward while using identity gradient in backward."""
        return value + (torch.round(value) - value).detach()

    def _fake_int8_quantize(self, embedding: Tensor) -> tuple[Tensor, Tensor]:
        max_abs = embedding.detach().abs().amax(dim=-1, keepdim=True)
        scale = (max_abs / 127.0).clamp_min(torch.finfo(embedding.dtype).eps)
        quantized = self._ste_round(embedding / scale).clamp(-128.0, 127.0)
        return quantized, scale

    def forward(self, embedding: Tensor) -> Tensor:
        if embedding.ndim != 2 or embedding.shape[-1] != self.embedding_dim:
            raise ValueError(
                "DeviceVariation input must have shape "
                f"(batch, {self.embedding_dim})."
            )
        if not embedding.is_floating_point():
            raise TypeError("DeviceVariation input must be floating point.")

        fake_int8, scale = self._fake_int8_quantize(embedding)
        # Map signed fake-int8 values to the uint8 storage domain. The integer
        # view is used only to select 2-bit cell states; the output retains an
        # identity gradient path through the original embedding.
        uint8_values = (fake_int8.detach() + 128.0).clamp(0.0, 255.0).long()
        shifts = torch.tensor(
            [0, 2, 4, 6],
            device=embedding.device,
            dtype=torch.long,
        )
        cell_states = (uint8_values.unsqueeze(-1) >> shifts) & 0b11
        levels = self.cell_levels.to(dtype=embedding.dtype)[cell_states]

        if self.global_sigma is None:
            sigma = self.sigma_by_level[cell_states].to(
                dtype=embedding.dtype
            )
        else:
            sigma = torch.full_like(levels, self.global_sigma)
        epsilon = torch.randn_like(levels) * sigma
        noisy_levels = (levels + epsilon).clamp(0.0, 3.0)
        weights = torch.tensor(
            [1.0, 4.0, 16.0, 64.0],
            device=embedding.device,
            dtype=embedding.dtype,
        )
        clean_uint8 = (levels * weights).sum(dim=-1)
        noisy_uint8 = (noisy_levels * weights).sum(dim=-1)
        delta = (noisy_uint8 - clean_uint8) * scale
        return embedding + delta


__all__ = ["DEVICE_SIGMAS", "DeviceVariation"]
