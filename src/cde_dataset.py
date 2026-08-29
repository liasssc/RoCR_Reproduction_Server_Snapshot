"""Text dataset and differentiable encoder for RoCR CDE training."""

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
    """Load CDE triplets and return text only; positive always equals anchor."""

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
    """Differentiable local MiniLM encoder with per-forward dropout control."""
    # 构建一个可精细控制 Dropout 的编码器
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
        # 设定最大序列长度，序列长度书用来规定输入模型的单词数量（token）
        inferred_length = getattr(transformer_module, "max_seq_length", None)
        if max_length is None:
            max_length = inferred_length or 128
        if not isinstance(max_length, int) or isinstance(max_length, bool):
            raise ValueError("max_length must be a positive integer.")
        if max_length <= 0:
            raise ValueError("max_length must be greater than zero.")
        self.max_length = max_length
        self.embedding_dimension = int(
            self.transformer.config.hidden_size
        )
        self.to(selected_device)

    @property
    def current_device(self) -> torch.device:
        return next(self.transformer.parameters()).device

    # """
    # 将变长的输入文本（不同句子长度不同）统一映射为 384 维的固定长度向量（MiniLM 的隐藏层大小）
    # """

    @staticmethod
    def mean_pooling(
        token_embeddings: Tensor,
        # """
        #     attention_mask 是一个由 0 和 1 组成的张量，用来告诉 Transformer “哪些位置是真实的文本，哪些位置是填充的占位符（Padding）
        # """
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

    @contextmanager
    def _controlled_dropout(self, dropout_rate: float) -> Iterator[None]:
        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError("dropout_rate must be in [0.0, 1.0).")

        dropout_modules = [
            module
            for module in self.transformer.modules()
            if isinstance(module, nn.Dropout)
        ]
        original_rates = [module.p for module in dropout_modules]
        original_training = self.transformer.training
        try:
            for module in dropout_modules:
                module.p = dropout_rate
            self.transformer.train(dropout_rate > 0.0)
            yield
        finally:
            for module, original_rate in zip(
                dropout_modules,
                original_rates,
            ):
                module.p = original_rate
            self.transformer.train(original_training)

    def encode(
        self,
        texts: str | Sequence[str],
        dropout_rate: float,
    ) -> Tensor:
        """Tokenize, forward, and mean-pool while preserving gradients."""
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
        with self._controlled_dropout(dropout_rate):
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
        """Apply RoCR CDE dropout rates to a collated text batch."""
        return {
            "anchor_embedding": self.encode(
                batch["anchor"],
                dropout_rate=0.0,
            ),
            "positive_embedding": self.encode(
                batch["positive"],
                dropout_rate=0.1,
            ),
            "negative_embedding": self.encode(
                batch["negative"],
                dropout_rate=0.0,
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
    """Validate embedding dimensions, dropout behavior, and similarities."""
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
                sample["anchor"],
                dropout_rate=0.0,
            )
            anchor_second = encoder.encode(
                sample["anchor"],
                dropout_rate=0.0,
            )
            positive_first = encoder.encode(
                sample["positive"],
                dropout_rate=0.1,
            )
            positive_second = encoder.encode(
                sample["positive"],
                dropout_rate=0.1,
            )
            negative = encoder.encode(
                sample["negative"],
                dropout_rate=0.0,
            )

        dimensions = {
            tensor.shape[-1]
            for tensor in (
                anchor_first,
                anchor_second,
                positive_first,
                positive_second,
                negative,
            )
        }
        checks.append(
            {
                "index": index,
                "movie_id": sample["movie_id"],
                "embedding_dimensions": sorted(dimensions),
                "dimension_matches_encoder": dimensions
                == {encoder.embedding_dimension},
                "dropout_zero_is_consistent": torch.allclose(
                    anchor_first,
                    anchor_second,
                    rtol=1e-5,
                    atol=1e-6,
                ),
                "dropout_point_one_is_different": not torch.allclose(
                    positive_first,
                    positive_second,
                    rtol=1e-5,
                    atol=1e-6,
                ),
                "cosine_anchor_positive": F.cosine_similarity(
                    anchor_first,
                    positive_first,
                    dim=-1,
                ).mean().item(),
                "cosine_anchor_negative": F.cosine_similarity(
                    anchor_first,
                    negative,
                    dim=-1,
                ).mean().item(),
            }
        )

    return {
        "sample_size": len(checks),
        "seed": seed,
        "all_dimensions_match_encoder": all(
            check["dimension_matches_encoder"] for check in checks
        ),
        "all_dropout_zero_forwards_consistent": all(
            check["dropout_zero_is_consistent"] for check in checks
        ),
        "all_dropout_point_one_forwards_different": all(
            check["dropout_point_one_is_different"] for check in checks
        ),
        "checks": checks,
    }


__all__ = [
    "CDEEncoder",
    "CDETextDataset",
    "validate_cde_encoder",
]
