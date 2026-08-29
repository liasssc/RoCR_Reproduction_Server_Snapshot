"""RoCR CDE text dataset with Transformer-internal dropout views."""

from __future__ import annotations

import json
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from torch import Tensor, nn
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRIPLETS = ROOT / "data/triplets/content_triplets.json"
DEFAULT_MODEL = ROOT / "models/all-MiniLM-L6-v2"


class CDETextDataset(Dataset[dict[str, str]]):
    """Load CDE triplets and return text; positive always equals anchor."""

    def __init__(
        self,
        triplet_path: str | Path = DEFAULT_TRIPLETS,
    ) -> None:
        path = Path(triplet_path)
        if not path.exists():
            raise FileNotFoundError(f"CDE triplet file does not exist: {path}")
        with path.open("r", encoding="utf-8") as stream:
            records = json.load(stream)
        if not isinstance(records, list):
            raise TypeError("CDE triplet input must be a JSON array.")

        for index, record in enumerate(records):
            valid = (
                isinstance(record, dict)
                and record.get("movie_id") not in (None, "")
                and isinstance(record.get("anchor"), str)
                and bool(record["anchor"].strip())
                and isinstance(record.get("negative"), str)
                and bool(record["negative"].strip())
            )
            if not valid:
                raise ValueError(f"Invalid CDE triplet at index {index}.")
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, str]:
        record = self.records[index]
        anchor = record["anchor"]
        return {
            "movie_id": str(record["movie_id"]),
            "anchor": anchor,
            "positive": anchor,
            "negative": record["negative"],
        }


class CDEEncoder(nn.Module):
    """Encode CDE views with dropout inside the Transformer forward pass."""

    anchor_dropout_rate = 0.0
    positive_dropout_rate = 0.1
    negative_dropout_rate = 0.0

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL,
        *,
        device: str | torch.device | None = None,
        max_length: int | None = None,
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
        sentence_model = SentenceTransformer(
            str(path),
            device=str(selected_device),
            local_files_only=True,
        )
        transformer_module = sentence_model._first_module()
        if not hasattr(transformer_module, "tokenizer") or not hasattr(
            transformer_module, "auto_model"
        ):
            raise TypeError(
                "The local SentenceTransformer must expose tokenizer and "
                "auto_model in its first module."
            )

        self.tokenizer = transformer_module.tokenizer
        self.transformer: nn.Module = transformer_module.auto_model
        inferred_length = getattr(transformer_module, "max_seq_length", None)
        if max_length is None:
            max_length = inferred_length or 128
        if not isinstance(max_length, int) or isinstance(max_length, bool):
            raise ValueError("max_length must be a positive integer.")
        if max_length <= 0:
            raise ValueError("max_length must be greater than zero.")
        max_position_embeddings = getattr(
            self.transformer.config,
            "max_position_embeddings",
            None,
        )
        if (
            isinstance(max_position_embeddings, int)
            and max_length > max_position_embeddings
        ):
            raise ValueError(
                "max_length cannot exceed Transformer "
                f"max_position_embeddings ({max_position_embeddings})."
            )
        self.max_length = max_length
        self.embedding_dimension = int(self.transformer.config.hidden_size)
        self.to(selected_device)

        # Fail early if this model cannot support internal dropout views.
        self._find_transformer_dropouts()

    @property
    def current_device(self) -> torch.device:
        return next(self.transformer.parameters()).device

    @staticmethod
    def mean_pooling(
        token_embeddings: Tensor,
        attention_mask: Tensor,
    ) -> Tensor:
        """Apply attention-mask-aware mean pooling."""
        expanded_mask = attention_mask.unsqueeze(-1).to(
            dtype=token_embeddings.dtype
        )
        summed_embeddings = torch.sum(
            token_embeddings * expanded_mask,
            dim=1,
        )
        token_counts = expanded_mask.sum(dim=1).clamp(min=1e-9)
        return summed_embeddings / token_counts

    def _find_transformer_dropouts(self) -> list[nn.Dropout]:
        # This controls registered nn.Dropout modules in the Transformer. It
        # does not cover dropout implemented through other operators.
        dropout_modules = [
            module
            for module in self.transformer.modules()
            if isinstance(module, nn.Dropout)
        ]
        if len(dropout_modules) < 2:
            raise RuntimeError(
                "Expected multiple nn.Dropout modules inside Transformer; "
                f"found {len(dropout_modules)}."
            )
        return dropout_modules

    @contextmanager
    def _transformer_internal_dropout(
        self,
        dropout_rate: float,
    ) -> Iterator[None]:
        """Apply temporary dropout inside Transformer and restore all state."""
        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError("dropout_rate must be in [0.0, 1.0).")

        dropout_modules = self._find_transformer_dropouts()
        original_rates = {
            module: module.p for module in dropout_modules
        }
        training_states = {
            module: module.training for module in self.transformer.modules()
        }
        try:
            for module in dropout_modules:
                module.p = dropout_rate
            # Perturbation is produced by registered Transformer nn.Dropout
            # modules, not by every possible dropout operator and never by
            # applying F.dropout to the final sentence embedding.
            self.transformer.train(dropout_rate > 0.0)
            yield
        finally:
            for module, original_rate in original_rates.items():
                module.p = original_rate
            for module, original_training in training_states.items():
                module.training = original_training

    def encode(
        self,
        texts: str | Sequence[str],
        dropout_rate: float,
    ) -> Tensor:
        """Tokenize, run Transformer-internal dropout, and mean-pool."""
        if isinstance(texts, str):
            text_batch = [texts]
        else:
            text_batch = list(texts)
        if not text_batch or any(
            not isinstance(text, str) or not text.strip()
            for text in text_batch
        ):
            raise ValueError("texts must contain non-empty strings.")

        tokens = self.tokenizer(
            text_batch,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        tokens = {
            key: value.to(self.current_device)
            for key, value in tokens.items()
        }
        with self._transformer_internal_dropout(dropout_rate):
            outputs = self.transformer(**tokens, return_dict=True)
            embeddings = self.mean_pooling(
                outputs.last_hidden_state,
                tokens["attention_mask"],
            )
        return embeddings

    def encode_cde_batch(
        self,
        batch: dict[str, Sequence[str]],
    ) -> dict[str, Tensor]:
        """Apply the three CDE internal-dropout views to a collated batch."""
        return {
            "anchor_embedding": self.encode(
                batch["anchor"],
                dropout_rate=self.anchor_dropout_rate,
            ),
            "positive_embedding": self.encode(
                batch["positive"],
                dropout_rate=self.positive_dropout_rate,
            ),
            "negative_embedding": self.encode(
                batch["negative"],
                dropout_rate=self.negative_dropout_rate,
            ),
        }

    def forward(
        self,
        batch: dict[str, Sequence[str]],
    ) -> dict[str, Tensor]:
        return self.encode_cde_batch(batch)


def validate_cde_encoder(
    dataset: CDETextDataset,
    encoder: CDEEncoder,
    *,
    sample_size: int = 5,
    seed: int = 20260805,
) -> dict[str, Any]:
    """Validate dimensions and all three internal-dropout behaviors."""
    if len(dataset) == 0:
        raise ValueError("Cannot validate an empty CDE dataset.")
    if sample_size <= 0:
        raise ValueError("sample_size must be positive.")

    rng = random.Random(seed)
    indices = rng.sample(range(len(dataset)), min(sample_size, len(dataset)))
    checks: list[dict[str, Any]] = []

    for index in indices:
        sample = dataset[index]
        with torch.inference_mode():
            anchor_first = encoder.encode(
                sample["anchor"], encoder.anchor_dropout_rate
            )
            anchor_second = encoder.encode(
                sample["anchor"], encoder.anchor_dropout_rate
            )
            positive_first = encoder.encode(
                sample["positive"], encoder.positive_dropout_rate
            )
            positive_second = encoder.encode(
                sample["positive"], encoder.positive_dropout_rate
            )
            negative_first = encoder.encode(
                sample["negative"], encoder.negative_dropout_rate
            )
            negative_second = encoder.encode(
                sample["negative"], encoder.negative_dropout_rate
            )

        embeddings = (
            anchor_first,
            anchor_second,
            positive_first,
            positive_second,
            negative_first,
            negative_second,
        )
        dimensions = {tensor.shape[-1] for tensor in embeddings}
        embedding_shapes = [list(tensor.shape) for tensor in embeddings]
        shapes_are_complete = all(
            tensor.ndim == 2
            and tensor.shape[0] == 1
            and tensor.shape[1] == encoder.embedding_dimension
            for tensor in embeddings
        )
        embeddings_are_finite = all(
            bool(torch.isfinite(tensor).all().item())
            for tensor in embeddings
        )
        checks.append(
            {
                "index": index,
                "movie_id": sample["movie_id"],
                "transformer_dropout_module_count": len(
                    encoder._find_transformer_dropouts()
                ),
                "embedding_dimensions": sorted(dimensions),
                "embedding_shapes": embedding_shapes,
                "embedding_shapes_are_complete": shapes_are_complete,
                "dimension_matches_encoder": dimensions
                == {encoder.embedding_dimension},
                "embeddings_are_finite": embeddings_are_finite,
                "anchor_forwards_consistent": torch.allclose(
                    anchor_first, anchor_second, rtol=1e-5, atol=1e-6
                ),
                "positive_forwards_different": not torch.allclose(
                    positive_first, positive_second, rtol=1e-5, atol=1e-6
                ),
                "negative_forwards_consistent": torch.allclose(
                    negative_first, negative_second, rtol=1e-5, atol=1e-6
                ),
                "cosine_anchor_positive": F.cosine_similarity(
                    anchor_first, positive_first, dim=-1
                ).mean().item(),
                "cosine_anchor_negative": F.cosine_similarity(
                    anchor_first, negative_first, dim=-1
                ).mean().item(),
            }
        )

    return {
        "sample_size": len(checks),
        "seed": seed,
        "transformer_dropout_module_count": len(
            encoder._find_transformer_dropouts()
        ),
        "multiple_transformer_dropouts_found": len(
            encoder._find_transformer_dropouts()
        ) >= 2,
        "all_dimensions_match_encoder": all(
            check["dimension_matches_encoder"] for check in checks
        ),
        "all_embedding_shapes_are_complete": all(
            check["embedding_shapes_are_complete"] for check in checks
        ),
        "all_embeddings_are_finite": all(
            check["embeddings_are_finite"] for check in checks
        ),
        "all_anchor_forwards_consistent": all(
            check["anchor_forwards_consistent"] for check in checks
        ),
        "all_positive_forwards_different": all(
            check["positive_forwards_different"] for check in checks
        ),
        "all_negative_forwards_consistent": all(
            check["negative_forwards_consistent"] for check in checks
        ),
        "checks": checks,
    }


__all__ = [
    "CDEEncoder",
    "CDETextDataset",
    "validate_cde_encoder",
]
