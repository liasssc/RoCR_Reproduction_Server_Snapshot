"""End-to-end differentiable RoCR model."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

import torch
from sentence_transformers import SentenceTransformer
from torch import Tensor, nn

from .device_variation import DeviceVariation
from .reshape_mlp import MLPReshape


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT / "models/all-MiniLM-L6-v2"


class RoCRModel(nn.Module):
    """Sentence encoder, MLP reshape, and FeFET2 variation pipeline."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        embedding_dim: int = 64,
        precision: str = "int8",
        device_name: str = "FeFET2",
        device_variation_sigma: float | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        path = Path(model_path)
        if not path.is_dir():
            raise FileNotFoundError(f"Local sentence model not found: {path}")
        selected_device = torch.device(
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.sentence_encoder = SentenceTransformer(
            str(path),
            device=str(selected_device),
            local_files_only=True,
        )
        input_dim = self.sentence_encoder.get_sentence_embedding_dimension()
        if input_dim is None:
            raise ValueError("Sentence encoder did not report its dimension.")
        self.reshape_module = MLPReshape(int(input_dim), embedding_dim)
        self.device_variation = DeviceVariation(
            embedding_dim=embedding_dim,
            precision=precision,
            device_name=device_name,
            global_sigma=device_variation_sigma,
        )
        self.to(selected_device)

    @property
    def current_device(self) -> torch.device:
        return next(self.sentence_encoder.parameters()).device

    @property
    def transformer_module(self) -> nn.Module:
        module = self.sentence_encoder._first_module()
        if not isinstance(module, nn.Module):
            raise TypeError("SentenceTransformer first module is invalid.")
        return module

    @contextmanager
    def _transformer_dropout(self, rate: float) -> Iterator[None]:
        if not 0.0 <= rate < 1.0:
            raise ValueError("dropout rate must be in [0, 1).")
        dropouts = [
            module
            for module in self.transformer_module.modules()
            if isinstance(module, nn.Dropout)
        ]
        if not dropouts:
            raise RuntimeError("No Transformer nn.Dropout modules were found.")
        states = {
            module: module.training
            for module in self.sentence_encoder.modules()
        }
        probabilities = {module: module.p for module in dropouts}
        try:
            self.sentence_encoder.eval()
            self.transformer_module.train(rate > 0.0)
            for module in dropouts:
                module.p = rate
            yield
        finally:
            for module, probability in probabilities.items():
                module.p = probability
            for module, training in states.items():
                module.training = training

    def encode_texts(
        self,
        texts: Sequence[str],
        dropout_rate: float = 0.0,
    ) -> Tensor:
        text_batch = list(texts)
        if not text_batch or any(
            not isinstance(text, str) or not text.strip()
            for text in text_batch
        ):
            raise ValueError("texts must contain non-empty strings.")
        features = self.sentence_encoder.tokenize(text_batch)
        features = {
            key: value.to(self.current_device)
            if isinstance(value, Tensor)
            else value
            for key, value in features.items()
        }
        with self._transformer_dropout(dropout_rate):
            output = self.sentence_encoder(features)
        embedding = output.get("sentence_embedding")
        if not isinstance(embedding, Tensor):
            raise RuntimeError("Sentence encoder returned no sentence embedding.")
        return embedding

    def forward(
        self,
        texts: Sequence[str],
        dropout_rate: float = 0.0,
    ) -> dict[str, Tensor]:
        sentence_embedding = self.encode_texts(texts, dropout_rate)
        embedding_clean = self.reshape_module(sentence_embedding)
        embedding_noisy = self.device_variation(embedding_clean)
        return {
            "embedding_clean": embedding_clean,
            "embedding_noisy": embedding_noisy,
        }


__all__ = ["RoCRModel"]
