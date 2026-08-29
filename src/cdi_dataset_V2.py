"""RoCR CDI dataset and encoder with Transformer-internal dropout views.

This V2 module preserves the text Dataset and validation interfaces from
``cdi_dataset.py``. Unlike V1, view perturbation happens inside the
Transformer forward pass; no dropout is applied to the final sentence
embedding.
"""

from __future__ import annotations

import hashlib
import json
import random
import warnings
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from torch import Tensor, nn
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECORDS = ROOT / "data/triplets/cdi_content_records.json"
DEFAULT_MODEL = ROOT / "models/all-MiniLM-L6-v2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class CDITextDataset(Dataset[dict[str, str]]):
    """Return one source ID and one text; views are created by the encoder."""

    def __init__(
        self,
        records_path: str | Path = DEFAULT_RECORDS,
    ) -> None:
        path = Path(records_path)
        if not path.exists():
            raise FileNotFoundError(f"CDI content file does not exist: {path}")
        input_hash = sha256(path)
        with path.open("r", encoding="utf-8") as stream:
            records = json.load(stream)
        if not isinstance(records, list):
            raise TypeError("CDI content input must be a JSON list.")

        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise TypeError(f"CDI record {index} is not a JSON object.")
            source_id = record.get("source_id")
            content = record.get("content")
            if source_id in (None, "") or not str(source_id).strip():
                raise ValueError(f"CDI record {index} has an empty source_id.")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"CDI record {index} has invalid content.")

        source_id_counts = Counter(str(record["source_id"]) for record in records)
        self.duplicate_source_id_count = sum(
            count - 1 for count in source_id_counts.values() if count > 1
        )
        if self.duplicate_source_id_count:
            warnings.warn(
                "CDI dataset contains "
                f"{self.duplicate_source_id_count} duplicate source_id occurrence(s).",
                RuntimeWarning,
                stacklevel=2,
            )

        self.records = records
        self.records_path = path
        self.input_sha256 = input_hash

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, str]:
        record = self.records[index]
        return {
            "source_id": str(record["source_id"]),
            "text": record["content"],
        }


class CDIEncoder(nn.Module):
    """Create CDI views using dropout inside the Transformer itself."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL,
        *,
        device: str | torch.device | None = None,
        anchor_dropout_rate: float = 0.0,
        positive_dropout_rate: float = 0.1,
        negative_dropout_rate: float = 0.9,
    ) -> None:
        super().__init__()
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Local model does not exist: {path}")

        selected_device = torch.device(
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.sentence_model = SentenceTransformer(
            str(path),
            device=str(selected_device),
            local_files_only=True,
        )
        dimension = self.sentence_model.get_embedding_dimension()
        if dimension is None:
            raise ValueError(
                "SentenceTransformer did not report an embedding dimension."
            )
        self.embedding_dimension = int(dimension)
        self.anchor_dropout_rate = self._validate_dropout(
            anchor_dropout_rate,
            "anchor_dropout_rate",
        )
        if self.anchor_dropout_rate != 0.0:
            raise ValueError(
                "anchor_dropout_rate must be 0.0 because anchor is clean view"
            )
        self.positive_dropout_rate = self._validate_dropout(
            positive_dropout_rate,
            "positive_dropout_rate",
        )
        self.negative_dropout_rate = self._validate_dropout(
            negative_dropout_rate,
            "negative_dropout_rate",
        )
        if not (
            self.anchor_dropout_rate
            < self.positive_dropout_rate
            < self.negative_dropout_rate
        ):
            raise ValueError(
                "CDI dropout rates must satisfy "
                "anchor < positive < negative."
            )
        self.to(selected_device)

    @property
    def current_device(self) -> torch.device:
        return next(self.sentence_model.parameters()).device

    @staticmethod
    def _validate_dropout(value: float, name: str) -> float:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError(f"{name} must be numeric.")
        value = float(value)
        if not 0.0 <= value < 1.0:
            raise ValueError(f"{name} must be in [0.0, 1.0).")
        return value

    @property
    def transformer_module(self) -> nn.Module:
        """Return the SentenceTransformer Transformer stage."""
        module = self.sentence_model._first_module()
        if not isinstance(module, nn.Module):
            raise TypeError(
                "SentenceTransformer first module is not a PyTorch module."
            )
        return module

    @contextmanager
    def _transformer_internal_dropout(
        self,
        dropout_rate: float,
    ) -> Iterator[None]:
        """Temporarily set dropout inside Transformer forward, then restore it.

        The final pooled/normalized sentence embedding is never passed through
        ``F.dropout``. The temporary mutation is scoped to one synchronous
        forward call and all original module states are restored afterward.
        """
        rate = self._validate_dropout(dropout_rate, "dropout_rate")
        sentence_modules = list(self.sentence_model.modules())
        training_states = {
            module: module.training for module in sentence_modules
        }
        transformer_dropouts = [
            module
            for module in self.transformer_module.modules()
            if isinstance(module, nn.Dropout)
        ]
        if not transformer_dropouts:
            raise RuntimeError(
                "No nn.Dropout modules were found inside Transformer."
            )
        dropout_probabilities = {
            module: module.p for module in transformer_dropouts
        }
        try:
            # Dropout is enabled only within the Transformer view forward.
            self.sentence_model.eval()
            self.transformer_module.train(rate > 0.0)
            for module in transformer_dropouts:
                module.p = rate
            yield
        finally:
            for module, probability in dropout_probabilities.items():
                module.p = probability
            for module, training in training_states.items():
                module.training = training

    def encode(
        self,
        texts: str | Sequence[str],
        dropout_rate: float,
    ) -> Tensor:
        """Run the full pipeline with dropout inside the Transformer stage."""
        if isinstance(texts, str):
            text_batch = [texts]
        else:
            text_batch = list(texts)
        if not text_batch or any(
            not isinstance(text, str) or not text.strip()
            for text in text_batch
        ):
            raise ValueError("texts must contain non-empty strings.")

        features = self.sentence_model.tokenize(text_batch)
        features = {
            key: value.to(self.current_device)
            if isinstance(value, Tensor)
            else value
            for key, value in features.items()
        }

        # This remains differentiable: no no_grad, detach, or CPU transfer.
        with self._transformer_internal_dropout(dropout_rate):
            output_features = self.sentence_model(features)
        sentence_embedding = output_features.get("sentence_embedding")
        if not isinstance(sentence_embedding, Tensor):
            raise RuntimeError(
                "SentenceTransformer output has no sentence_embedding tensor."
            )
        return sentence_embedding

    def forward(
        self,
        batch: dict[str, Sequence[str]],
    ) -> dict[str, Tensor]:
        """Create clean, low-dropout, and high-dropout internal views."""
        if "text" not in batch:
            raise KeyError(
                "CDI batch must contain 'text'."
            )
        text = batch["text"]
        return {
            "anchor_embedding": self.encode(
                text,
                dropout_rate=self.anchor_dropout_rate,
            ),
            "positive_embedding": self.encode(
                text,
                dropout_rate=self.positive_dropout_rate,
            ),
            "negative_embedding": self.encode(
                text,
                dropout_rate=self.negative_dropout_rate,
            ),
        }


def _token_length_statistics(
    texts: Sequence[str],
    encoder: CDIEncoder,
) -> dict[str, float | int]:
    tokenizer = encoder.sentence_model.tokenizer
    tokenized = tokenizer(
        list(texts),
        add_special_tokens=True,
        truncation=False,
        return_length=True,
    )
    lengths = tokenized.get("length")
    if lengths is None:
        lengths = [len(input_ids) for input_ids in tokenized["input_ids"]]
    lengths = [int(length) for length in lengths]
    max_sequence_length = int(encoder.sentence_model.max_seq_length)
    truncation_count = sum(
        length > max_sequence_length for length in lengths
    )
    return {
        "mean_token_count": sum(lengths) / len(lengths),
        "max_token_count": max(lengths),
        "model_max_sequence_length": max_sequence_length,
        "truncation_count": truncation_count,
        "truncation_rate": truncation_count / len(lengths),
    }


def validate_cdi_encoder(
    dataset: CDITextDataset,
    encoder: CDIEncoder,
    *,
    sample_size: int = 5,
    seed: int = 20260805,
) -> dict[str, Any]:
    """Validate dimensions, stochastic views, finite values, and gradients."""
    if len(dataset) == 0:
        raise ValueError("Cannot validate an empty CDI dataset.")
    if sample_size <= 0:
        raise ValueError("sample_size must be positive.")

    rng = random.Random(seed)
    indices = rng.sample(range(len(dataset)), min(sample_size, len(dataset)))
    samples = [dataset[index] for index in indices]
    texts = [sample["text"] for sample in samples]
    checks: list[dict[str, Any]] = []
    cuda_devices = (
        list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    )
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        for index, sample in zip(indices, samples):
            text = sample["text"]
            anchor_first = encoder.encode(
                text, dropout_rate=encoder.anchor_dropout_rate
            )
            anchor_second = encoder.encode(
                text, dropout_rate=encoder.anchor_dropout_rate
            )
            positive_first = encoder.encode(
                text, dropout_rate=encoder.positive_dropout_rate
            )
            positive_second = encoder.encode(
                text, dropout_rate=encoder.positive_dropout_rate
            )
            negative_first = encoder.encode(
                text, dropout_rate=encoder.negative_dropout_rate
            )
            negative_second = encoder.encode(
                text, dropout_rate=encoder.negative_dropout_rate
            )

            embeddings = (
                anchor_first,
                anchor_second,
                positive_first,
                positive_second,
                negative_first,
                negative_second,
            )
            dimensions = {embedding.shape[-1] for embedding in embeddings}
            checks.append(
                {
                    "index": index,
                    "source_id": sample["source_id"],
                    "embedding_dimensions": sorted(dimensions),
                    "dimension_matches_sentence_model": dimensions
                    == {encoder.embedding_dimension},
                    "anchor_dropout_zero_is_consistent": torch.allclose(
                        anchor_first,
                        anchor_second,
                        rtol=1e-5,
                        atol=1e-6,
                    ),
                    "positive_dropout_is_different": not torch.allclose(
                        positive_first,
                        positive_second,
                        rtol=1e-5,
                        atol=1e-6,
                    ),
                    "negative_dropout_is_different": not torch.allclose(
                        negative_first,
                        negative_second,
                        rtol=1e-5,
                        atol=1e-6,
                    ),
                    "all_embeddings_finite": all(
                        bool(torch.isfinite(embedding).all().item())
                        for embedding in embeddings
                    ),
                    "anchor_norm": torch.linalg.vector_norm(
                        anchor_first, dim=-1
                    ).mean().item(),
                    "positive_norm": torch.linalg.vector_norm(
                        positive_first, dim=-1
                    ).mean().item(),
                    "negative_norm": torch.linalg.vector_norm(
                        negative_first, dim=-1
                    ).mean().item(),
                    "cosine_anchor_positive": F.cosine_similarity(
                        anchor_first,
                        positive_first,
                        dim=-1,
                    ).mean().item(),
                    "cosine_anchor_negative": F.cosine_similarity(
                        anchor_first,
                        negative_first,
                        dim=-1,
                    ).mean().item(),
                }
            )

        encoder.zero_grad(set_to_none=True)
        gradient_batch = {"text": [samples[0]["text"]]}
        loss_backward_succeeded = False
        try:
            gradient_views = encoder(gradient_batch)
            validation_loss = (
                gradient_views["anchor_embedding"].pow(2).mean()
                + gradient_views["positive_embedding"].pow(2).mean()
                + gradient_views["negative_embedding"].pow(2).mean()
            )
            validation_loss.backward()
            loss_backward_succeeded = True
        finally:
            gradients = [
                parameter.grad
                for parameter in encoder.parameters()
                if parameter.grad is not None
            ]
            gradient_validation = {
                "loss_backward_succeeded": loss_backward_succeeded,
                "parameters_with_gradients": len(gradients),
                "all_gradients_finite": bool(gradients)
                and all(
                    bool(torch.isfinite(gradient).all().item())
                    for gradient in gradients
                ),
                "valid_nonzero_gradient_exists": any(
                    bool(torch.count_nonzero(gradient).item())
                    for gradient in gradients
                ),
            }
            encoder.zero_grad(set_to_none=True)

    return {
        "sample_size": len(checks),
        "seed": seed,
        "dropout_rates": {
            "anchor": encoder.anchor_dropout_rate,
            "positive": encoder.positive_dropout_rate,
            "negative": encoder.negative_dropout_rate,
        },
        "duplicate_source_id_count": dataset.duplicate_source_id_count,
        "sentence_embedding_dimension":
            encoder.sentence_model.get_embedding_dimension(),
        "all_dimensions_match_sentence_model": all(
            check["dimension_matches_sentence_model"] for check in checks
        ),
        "all_anchor_forwards_consistent": all(
            check["anchor_dropout_zero_is_consistent"] for check in checks
        ),
        "all_positive_forwards_different": all(
            check["positive_dropout_is_different"] for check in checks
        ),
        "all_negative_forwards_different": all(
            check["negative_dropout_is_different"] for check in checks
        ),
        "all_embeddings_finite": all(
            check["all_embeddings_finite"] for check in checks
        ),
        "cosine_similarity_computed": all(
            isinstance(check["cosine_anchor_positive"], float)
            and isinstance(check["cosine_anchor_negative"], float)
            for check in checks
        ),
        "gradient_validation": gradient_validation,
        "text_length_statistics": _token_length_statistics(texts, encoder),
        "input_file_unchanged": (
            sha256(dataset.records_path) == dataset.input_sha256
        ),
        "checks": checks,
    }


__all__ = [
    "CDIEncoder",
    "CDITextDataset",
    "validate_cdi_encoder",
]
