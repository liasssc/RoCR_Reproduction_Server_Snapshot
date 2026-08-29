"""Audit the CDI embedding pipeline without training or text generation.

The audit compares Original, cosine-CDI, and Euclidean-CDI at the sentence
encoder (x384), reshape (z64_clean), and device variation (z64_noisy) stages.
Retrieval always uses unnormalized raw inner products.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

from models.rocr_model import DEFAULT_MODEL_PATH, RoCRModel


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_PATH = Path(
    "data/profile_candidate/dblp_cdi_abstract_only_train_eval_unique.json"
)
DEFAULT_TEST_PATH = Path(
    "data/profile_candidate/dblp_cdi_abstract_only_test_eval_unique.json"
)
DEFAULT_COSINE_ROOT = Path(
    "outputs/checkpoints_cdi_dblp_abstract_only_global_sigma0p1"
)
DEFAULT_EUCLIDEAN_ROOT = Path(
    "outputs/checkpoints_cdi_dblp_abstract_only_euclidean_sigma0p1"
)
OUTPUT_DIR = ROOT / "outputs/audits"
GLOBAL_SIGMA = 0.1
BASELINE_INITIALIZATION_SEED = 42
NEAR_ZERO_VARIANCE_THRESHOLD = 1e-8
EPSILON = 1e-12
CODE_VERSION = "cdi_embedding_pipeline_audit_v1"
EXPECTED_DATA_NAME = "cdi_dblp_abstract_only_triplets_train.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit Original, cosine-CDI, and Euclidean-CDI embeddings."
    )
    parser.add_argument("--train_path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--test_path", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument(
        "--cosine_checkpoint_root", type=Path, default=DEFAULT_COSINE_ROOT
    )
    parser.add_argument(
        "--euclidean_checkpoint_root", type=Path, default=DEFAULT_EUCLIDEAN_ROOT
    )
    parser.add_argument(
        "--cosine_epochs", type=int, nargs="+", default=[1, 3, 10]
    )
    parser.add_argument(
        "--euclidean_epochs", type=int, nargs="+", default=[1, 2, 3]
    )
    parser.add_argument("--max_profiles", type=int, default=None)
    parser.add_argument("--max_queries", type=int, default=None)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--candidate_pool_size", type=int, default=35)
    parser.add_argument("--candidate_pool_seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument(
        "--noise_seeds", type=int, nargs="+", default=[40, 41, 42, 43, 44]
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--output_tag", default="default")
    parser.add_argument("--save_vectors", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if args.max_profiles is not None and args.max_profiles <= 0:
        raise ValueError("max_profiles must be positive when provided.")
    if args.max_queries is not None and args.max_queries <= 0:
        raise ValueError("max_queries must be positive when provided.")
    if args.candidate_pool_size < 10:
        raise ValueError("candidate_pool_size must be at least 10.")
    if not args.noise_seeds or len(set(args.noise_seeds)) != len(args.noise_seeds):
        raise ValueError("noise_seeds must be a non-empty unique list.")
    if any(epoch <= 0 for epoch in args.cosine_epochs + args.euclidean_epochs):
        raise ValueError("checkpoint epochs must be positive.")
    if len(set(args.cosine_epochs)) != len(args.cosine_epochs):
        raise ValueError("cosine_epochs must not contain duplicates.")
    if len(set(args.euclidean_epochs)) != len(args.euclidean_epochs):
        raise ValueError("euclidean_epochs must not contain duplicates.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.output_tag):
        raise ValueError(
            "output_tag may contain only letters, digits, underscores, "
            "and hyphens."
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def display_project_path(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_records(path: Path, split_name: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"{split_name} input not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        raw = json.load(stream)
    if not isinstance(raw, list):
        raise TypeError(f"{split_name} JSON root must be a list.")
    records: list[dict[str, Any]] = []
    for index, record in enumerate(raw):
        if not isinstance(record, dict):
            raise TypeError(f"Invalid {split_name} record at index {index}.")
        content = record.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Invalid {split_name} content at index {index}.")
        source_index = record.get("source_index", index)
        if not isinstance(source_index, int) or source_index < 0:
            raise ValueError(
                f"Invalid {split_name} source_index at index {index}."
            )
        records.append(
            {
                "raw_index": index,
                "source_index": source_index,
                "content": content,
            }
        )
    return records


def deterministic_indices(total: int, limit: int | None, seed: int) -> list[int]:
    count = total if limit is None else min(limit, total)
    if count == total and limit is None:
        return list(range(total))
    return random.Random(seed).sample(range(total), count)


def select_records(
    records: Sequence[dict[str, Any]], indices: Sequence[int]
) -> list[dict[str, Any]]:
    return [records[index] for index in indices]


def normalized_overlap(
    train_records: Sequence[dict[str, Any]],
    test_records: Sequence[dict[str, Any]],
) -> int:
    normalized_train = {
        " ".join(record["content"].casefold().split())
        for record in train_records
    }
    return sum(
        " ".join(record["content"].casefold().split()) in normalized_train
        for record in test_records
    )


def build_candidate_pools(
    query_count: int,
    profile_count: int,
    pool_size: int,
    seed: int,
) -> Tensor:
    if pool_size > profile_count:
        raise ValueError("candidate_pool_size exceeds selected profile count.")
    pools = [
        random.Random(seed + query_index).sample(range(profile_count), pool_size)
        for query_index in range(query_count)
    ]
    return torch.tensor(pools, dtype=torch.long, device="cpu")


def candidate_pool_hash(candidate_pools: Tensor) -> str:
    array = candidate_pools.contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(tuple(array.shape)).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def audit_checkpoint_config(
    config: Any,
    expected_loss_metric: str,
) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise TypeError("Checkpoint config must be an object.")
    required_values = {
        "mode": "cdi",
        "embedding_dim": 64,
        "precision": "int8",
        "anchor_dropout": 0.0,
        "positive_dropout": 0.1,
        "negative_dropout": 0.9,
    }
    for key, expected in required_values.items():
        if config.get(key) != expected:
            raise ValueError(
                f"Checkpoint {key} must be {expected!r}, got {config.get(key)!r}."
            )
    sigma = config.get("device_variation_sigma")
    if not isinstance(sigma, (int, float)) or float(sigma) != GLOBAL_SIGMA:
        raise ValueError("Checkpoint must use global device_variation_sigma=0.1.")
    configured_path = config.get("data_path") or config.get("dataset_path")
    if not isinstance(configured_path, str) or not configured_path.endswith(
        EXPECTED_DATA_NAME
    ):
        raise ValueError("Checkpoint was not trained on abstract-only CDI data.")
    loss_metric = config.get("loss_metric")
    if expected_loss_metric == "euclidean":
        if loss_metric != "euclidean":
            raise ValueError("Euclidean checkpoint loss_metric must be euclidean.")
    elif loss_metric not in (None, "cosine"):
        raise ValueError("Cosine checkpoint has an incompatible loss_metric.")
    return dict(config)


def build_original(device: torch.device) -> RoCRModel:
    set_seed(BASELINE_INITIALIZATION_SEED)
    model = RoCRModel(
        model_path=DEFAULT_MODEL_PATH,
        embedding_dim=64,
        precision="int8",
        device_name="FeFET2",
        device_variation_sigma=GLOBAL_SIGMA,
        device=device,
    )
    model.eval()
    return model


def load_checkpoint_model(
    checkpoint_path: Path,
    expected_loss_metric: str,
    device: torch.device,
) -> tuple[RoCRModel, dict[str, Any]]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid checkpoint: {checkpoint_path}")
    config = audit_checkpoint_config(
        checkpoint.get("config"), expected_loss_metric
    )
    model = RoCRModel(
        model_path=DEFAULT_MODEL_PATH,
        embedding_dim=64,
        precision="int8",
        device_name="FeFET2",
        device_variation_sigma=GLOBAL_SIGMA,
        device=device,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, config


def check_finite(name: str, tensor: Tensor) -> None:
    if not bool(torch.isfinite(tensor).all().item()):
        raise RuntimeError(f"Non-finite tensor detected: {name}.")


@torch.inference_mode()
def encode_layers(
    model: RoCRModel,
    texts: Sequence[str],
    batch_size: int,
) -> tuple[Tensor, Tensor]:
    x_batches: list[Tensor] = []
    z_batches: list[Tensor] = []
    for start in tqdm(range(0, len(texts), batch_size), desc="Encode clean layers"):
        text_batch = texts[start:start + batch_size]
        x384 = model.encode_texts(text_batch, dropout_rate=0.0)
        z64_clean = model.reshape_module(x384)
        check_finite("x384", x384)
        check_finite("z64_clean", z64_clean)
        x_batches.append(x384.cpu())
        z_batches.append(z64_clean.cpu())
    return torch.cat(x_batches), torch.cat(z_batches)


@torch.inference_mode()
def apply_device_noise(
    model: RoCRModel,
    clean_vectors: Tensor,
    batch_size: int,
    noise_seed: int,
) -> Tensor:
    set_seed(noise_seed)
    noisy_batches: list[Tensor] = []
    for start in range(0, clean_vectors.shape[0], batch_size):
        clean_batch = clean_vectors[start:start + batch_size].to(
            model.current_device
        )
        noisy = model.device_variation(clean_batch)
        check_finite("z64_noisy", noisy)
        noisy_batches.append(noisy.cpu())
    return torch.cat(noisy_batches)


def tokenizer_audit(
    model: RoCRModel,
    records: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    transformer = model.sentence_encoder._first_module()
    tokenizer = getattr(transformer, "tokenizer", None)
    max_length = getattr(transformer, "max_seq_length", None)
    if tokenizer is None or not isinstance(max_length, int):
        raise RuntimeError("Sentence Transformer tokenizer metadata unavailable.")
    audited: list[dict[str, Any]] = []
    for record in records:
        content = record["content"]
        token_ids = tokenizer(
            content,
            truncation=False,
            add_special_tokens=True,
        )["input_ids"]
        token_count = len(token_ids)
        audited.append(
            {
                "raw_index": record["raw_index"],
                "source_index": record["source_index"],
                "content": content,
                "character_count": len(content),
                "whitespace_word_count": len(content.split()),
                "token_count": token_count,
                "truncated": token_count > max_length,
            }
        )
    return audited


def distribution(values: Tensor) -> dict[str, float]:
    values = values.detach().double().flatten()
    check_finite("distribution values", values)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(unbiased=False)),
        "min": float(values.min()),
        "p5": float(torch.quantile(values, 0.05)),
        "p50": float(torch.quantile(values, 0.50)),
        "p95": float(torch.quantile(values, 0.95)),
        "max": float(values.max()),
    }


def compact_distribution(values: Tensor) -> dict[str, float]:
    full = distribution(values)
    return {
        "min": full["min"],
        "mean": full["mean"],
        "max": full["max"],
        "p5": full["p5"],
        "p50": full["p50"],
        "p95": full["p95"],
    }


def effective_rank(weights: Tensor) -> float:
    weights = weights.double().clamp_min(0)
    total = weights.sum()
    if float(total) <= 0:
        return 0.0
    probabilities = weights / total
    positive = probabilities[probabilities > 0]
    return float(torch.exp(-(positive * torch.log(positive)).sum()))


def layer_statistics(vectors: Tensor) -> dict[str, Any]:
    vectors = vectors.double()
    if vectors.shape[0] < 2:
        raise ValueError("At least two vectors are required for layer statistics.")
    check_finite("layer vectors", vectors)
    centered = vectors - vectors.mean(dim=0, keepdim=True)
    dimension_std = vectors.std(dim=0, unbiased=False)
    singular_values = torch.linalg.svdvals(centered)
    singular_total = singular_values.sum()
    singular_ratios = (
        singular_values / singular_total
        if float(singular_total) > 0
        else torch.zeros_like(singular_values)
    )
    covariance_eigenvalues = (singular_values ** 2) / (vectors.shape[0] - 1)
    return {
        "norm": compact_distribution(torch.linalg.vector_norm(vectors, dim=1)),
        "dimension_std": compact_distribution(dimension_std),
        "near_zero_variance_dimension_count": int(
            (dimension_std <= NEAR_ZERO_VARIANCE_THRESHOLD).sum()
        ),
        "covariance_effective_rank": effective_rank(covariance_eigenvalues),
        "singular_value_effective_rank": effective_rank(singular_values),
        "largest_singular_value_ratio": float(singular_ratios[0]),
        "first_5_singular_value_ratios": [
            float(value) for value in singular_ratios[:5]
        ],
    }


def cosine_similarity_matrix(vectors: Tensor) -> Tensor:
    vectors = vectors.double()
    norms = torch.linalg.vector_norm(vectors, dim=1)
    if bool((norms <= 0).any()):
        raise ValueError("Zero-norm vector prevents cosine geometry audit.")
    return (vectors @ vectors.T) / (norms[:, None] * norms[None, :])


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks


def pearson(values_a: np.ndarray, values_b: np.ndarray) -> float:
    if values_a.size != values_b.size or values_a.size < 2:
        raise ValueError("Pearson correlation requires equal nontrivial arrays.")
    centered_a = values_a - values_a.mean()
    centered_b = values_b - values_b.mean()
    denominator = np.linalg.norm(centered_a) * np.linalg.norm(centered_b)
    if denominator == 0:
        raise ValueError("Pearson correlation is undefined for constant values.")
    return float(np.dot(centered_a, centered_b) / denominator)


def spearman(values_a: np.ndarray, values_b: np.ndarray) -> float:
    return pearson(average_ranks(values_a), average_ranks(values_b))


def neighbor_retention(
    similarity_a: Tensor,
    similarity_b: Tensor,
    k: int,
) -> float:
    sample_count = similarity_a.shape[0]
    if sample_count <= k:
        raise ValueError(
            f"NeighborRetention@{k} requires more than {k} profile samples."
        )
    a = similarity_a.clone()
    b = similarity_b.clone()
    diagonal = torch.arange(sample_count)
    a[diagonal, diagonal] = -torch.inf
    b[diagonal, diagonal] = -torch.inf
    neighbors_a = torch.topk(a, k=k, dim=1).indices
    neighbors_b = torch.topk(b, k=k, dim=1).indices
    overlap = (
        neighbors_a.unsqueeze(2) == neighbors_b.unsqueeze(1)
    ).any(dim=2).sum(dim=1)
    return float((overlap.double() / k).mean())


def geometry_audit(x384: Tensor, z64_clean: Tensor) -> dict[str, Any]:
    if x384.shape[0] <= 10:
        raise ValueError("Geometry audit requires at least 11 profile samples.")
    similarity_384 = cosine_similarity_matrix(x384)
    similarity_64 = cosine_similarity_matrix(z64_clean)
    upper = torch.triu_indices(x384.shape[0], x384.shape[0], offset=1)
    values_384 = similarity_384[upper[0], upper[1]].numpy()
    values_64 = similarity_64[upper[0], upper[1]].numpy()
    return {
        "pearson_correlation": pearson(values_384, values_64),
        "spearman_correlation": spearman(values_384, values_64),
        "mean_absolute_similarity_distortion": float(
            np.mean(np.abs(values_384 - values_64))
        ),
        "neighbor_retention_at_1": neighbor_retention(
            similarity_384, similarity_64, 1
        ),
        "neighbor_retention_at_5": neighbor_retention(
            similarity_384, similarity_64, 5
        ),
        "neighbor_retention_at_10": neighbor_retention(
            similarity_384, similarity_64, 10
        ),
    }


def single_vector_noise_audit(clean: Tensor, noisy: Tensor) -> dict[str, Any]:
    clean = clean.double()
    noisy = noisy.double()
    clean_norm = torch.linalg.vector_norm(clean, dim=1)
    noisy_norm = torch.linalg.vector_norm(noisy, dim=1)
    delta_norm = torch.linalg.vector_norm(noisy - clean, dim=1)
    cosine = (clean * noisy).sum(dim=1) / (
        clean_norm * noisy_norm + EPSILON
    )
    return {
        "clean_noisy_cosine": distribution(cosine),
        "relative_l2": distribution(delta_norm / (clean_norm + EPSILON)),
        "absolute_l2": distribution(delta_norm),
        "noisy_clean_norm_ratio": distribution(
            noisy_norm / (clean_norm + EPSILON)
        ),
    }


def topk_set_overlap(clean_indices: Tensor, noisy_indices: Tensor) -> float:
    overlap = (
        clean_indices.unsqueeze(2) == noisy_indices.unsqueeze(1)
    ).any(dim=2).sum(dim=1)
    return float((overlap.double() / clean_indices.shape[1]).mean())


def mips_audit(
    query_clean: Tensor,
    profile_clean: Tensor,
    profile_noisy: Tensor,
    candidate_pools: Tensor,
) -> dict[str, Any]:
    candidates_clean = profile_clean[candidate_pools]
    candidates_noisy = profile_noisy[candidate_pools]
    clean_scores = torch.bmm(
        candidates_clean, query_clean.unsqueeze(2)
    ).squeeze(2)
    noisy_scores = torch.bmm(
        candidates_noisy, query_clean.unsqueeze(2)
    ).squeeze(2)
    check_finite("clean raw-inner-product scores", clean_scores)
    check_finite("noisy raw-inner-product scores", noisy_scores)
    if clean_scores.shape[1] < 10:
        raise ValueError("MIPS audit requires at least 10 candidates per query.")

    clean_top2 = torch.topk(clean_scores, k=2, dim=1)
    reference_local = clean_top2.indices[:, 0]
    hard_negative_local = clean_top2.indices[:, 1]
    rows = torch.arange(clean_scores.shape[0])
    clean_reference_score = clean_scores[rows, reference_local]
    clean_hard_negative_score = clean_scores[rows, hard_negative_local]
    clean_margin = clean_reference_score - clean_hard_negative_score

    noisy_reference_score = noisy_scores[rows, reference_local]
    noisy_hard_negative_score = noisy_scores[rows, hard_negative_local]
    masked_noisy = noisy_scores.clone()
    masked_noisy[rows, reference_local] = -torch.inf
    noisy_reference_margin = noisy_reference_score - masked_noisy.max(dim=1).values
    noisy_top1 = torch.argmax(noisy_scores, dim=1)
    stability = noisy_top1 == reference_local

    reference_change = torch.abs(noisy_reference_score - clean_reference_score)
    hard_negative_change = torch.abs(
        noisy_hard_negative_score - clean_hard_negative_score
    )
    margin_denominator = torch.abs(clean_margin) + EPSILON
    clean_top5 = torch.topk(clean_scores, k=5, dim=1).indices
    noisy_top5 = torch.topk(noisy_scores, k=5, dim=1).indices
    clean_top10 = torch.topk(clean_scores, k=10, dim=1).indices
    noisy_top10 = torch.topk(noisy_scores, k=10, dim=1).indices
    return {
        "mips_top1_stability": float(stability.double().mean()),
        "clean_margin": distribution(clean_margin),
        "noisy_reference_margin": distribution(noisy_reference_margin),
        "reference_score_change": distribution(reference_change),
        "hard_negative_score_change": distribution(hard_negative_change),
        "reference_change_margin_ratio": distribution(
            reference_change / margin_denominator
        ),
        "hard_negative_change_margin_ratio": distribution(
            hard_negative_change / margin_denominator
        ),
        "margin_change_ratio": distribution(
            torch.abs(noisy_reference_margin - clean_margin) / margin_denominator
        ),
        "top_5_set_overlap_rate": topk_set_overlap(clean_top5, noisy_top5),
        "top_10_set_overlap_rate": topk_set_overlap(clean_top10, noisy_top10),
    }


def seed_summary(
    per_seed: dict[str, dict[str, Any]],
    metric_path: Sequence[str],
    higher_is_better: bool,
) -> dict[str, Any]:
    values: list[tuple[int, float]] = []
    for seed_text, result in per_seed.items():
        current: Any = result
        for key in metric_path:
            current = current[key]
        values.append((int(seed_text), float(current)))
    numeric = np.asarray([value for _, value in values], dtype=np.float64)
    ordered = sorted(values, key=lambda item: item[1], reverse=higher_is_better)
    return {
        "metric": ".".join(metric_path),
        "direction": "higher_is_better" if higher_is_better else "lower_is_better",
        "seed_means": {str(seed): value for seed, value in values},
        "mean_across_seeds": float(numeric.mean()),
        "std_across_seeds": float(numeric.std()),
        "best_seed": ordered[0][0],
        "worst_seed": ordered[-1][0],
    }


def vector_preview(tensor: Tensor) -> dict[str, Any]:
    cpu = tensor.detach().cpu()
    return {
        "shape": list(cpu.shape),
        "dtype": str(cpu.dtype),
        "first_5_vectors_first_8_values": cpu[:5, :8].tolist(),
    }


def numeric_differences(reference: Any, target: Any) -> Any:
    if (
        isinstance(reference, (int, float))
        and not isinstance(reference, bool)
        and isinstance(target, (int, float))
        and not isinstance(target, bool)
    ):
        return float(target) - float(reference)
    if isinstance(reference, dict) and isinstance(target, dict):
        return {
            key: numeric_differences(reference[key], target[key])
            for key in reference.keys() & target.keys()
            if isinstance(reference[key], (dict, int, float))
        }
    return None


def audit_model(
    model_name: str,
    loss_metric: str,
    model: RoCRModel,
    checkpoint_path: Path | None,
    checkpoint_epoch: int | None,
    checkpoint_config: dict[str, Any] | None,
    query_records: Sequence[dict[str, Any]],
    profile_records: Sequence[dict[str, Any]],
    candidate_pools: Tensor,
    noise_seeds: Sequence[int],
    batch_size: int,
    input_audit: dict[str, Any] | None,
    vector_path: Path | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    query_texts = [record["content"] for record in query_records]
    profile_texts = [record["content"] for record in profile_records]
    if input_audit is None:
        input_audit = {
            "query_records": tokenizer_audit(model, query_records),
            "profile_records": tokenizer_audit(model, profile_records),
            "query_preview": query_texts[:5],
            "profile_preview": profile_texts[:5],
        }
    query_x384, query_z64_clean = encode_layers(model, query_texts, batch_size)
    profile_x384, profile_z64_clean = encode_layers(
        model, profile_texts, batch_size
    )
    noisy_vectors: dict[str, Tensor] = {}
    noise_per_seed: dict[str, dict[str, Any]] = {}
    mips_per_seed: dict[str, dict[str, Any]] = {}
    for noise_seed in noise_seeds:
        noisy = apply_device_noise(
            model, profile_z64_clean, batch_size, noise_seed
        )
        noisy_vectors[str(noise_seed)] = noisy
        noise_per_seed[str(noise_seed)] = single_vector_noise_audit(
            profile_z64_clean, noisy
        )
        mips_per_seed[str(noise_seed)] = mips_audit(
            query_z64_clean, profile_z64_clean, noisy, candidate_pools
        )

    vector_sha256: str | None = None
    if vector_path is not None:
        vector_payload = {
            "selected_query_indices": torch.tensor(
                [record["raw_index"] for record in query_records]
            ),
            "selected_profile_indices": torch.tensor(
                [record["raw_index"] for record in profile_records]
            ),
            "query_x384": query_x384,
            "query_z64_clean": query_z64_clean,
            "profile_x384": profile_x384,
            "profile_z64_clean": profile_z64_clean,
            "profile_z64_noisy_by_seed": noisy_vectors,
            "noise_seeds": list(noise_seeds),
            "global_sigma": GLOBAL_SIGMA,
            "checkpoint_path": display_project_path(checkpoint_path),
            "checkpoint_epoch": checkpoint_epoch,
            "loss_metric": loss_metric,
        }
        with vector_path.open("xb") as stream:
            torch.save(vector_payload, stream)
        vector_sha256 = sha256_file(vector_path)

    metrics = {
        "geometry_384_to_64": geometry_audit(profile_x384, profile_z64_clean),
        "x384_statistics": layer_statistics(profile_x384),
        "z64_clean_statistics": layer_statistics(profile_z64_clean),
        "single_vector_noise_by_seed": noise_per_seed,
        "mips_by_seed": mips_per_seed,
        "single_vector_noise_cross_seed": {
            "clean_noisy_cosine": seed_summary(
                noise_per_seed, ("clean_noisy_cosine", "mean"), True
            ),
            "relative_l2": seed_summary(
                noise_per_seed, ("relative_l2", "mean"), False
            ),
            "absolute_l2": seed_summary(
                noise_per_seed, ("absolute_l2", "mean"), False
            ),
            "noisy_clean_norm_ratio": seed_summary(
                noise_per_seed, ("noisy_clean_norm_ratio", "mean"), False
            ),
        },
        "mips_cross_seed": {
            "mips_top1_stability": seed_summary(
                mips_per_seed, ("mips_top1_stability",), True
            ),
            "clean_margin": seed_summary(
                mips_per_seed, ("clean_margin", "mean"), True
            ),
            "noisy_reference_margin": seed_summary(
                mips_per_seed, ("noisy_reference_margin", "mean"), True
            ),
            "reference_score_change": seed_summary(
                mips_per_seed, ("reference_score_change", "mean"), False
            ),
            "hard_negative_score_change": seed_summary(
                mips_per_seed, ("hard_negative_score_change", "mean"), False
            ),
            "reference_change_margin_ratio": seed_summary(
                mips_per_seed, ("reference_change_margin_ratio", "mean"), False
            ),
            "hard_negative_change_margin_ratio": seed_summary(
                mips_per_seed,
                ("hard_negative_change_margin_ratio", "mean"),
                False,
            ),
            "margin_change_ratio": seed_summary(
                mips_per_seed, ("margin_change_ratio", "mean"), False
            ),
            "top_5_set_overlap_rate": seed_summary(
                mips_per_seed, ("top_5_set_overlap_rate",), True
            ),
            "top_10_set_overlap_rate": seed_summary(
                mips_per_seed, ("top_10_set_overlap_rate",), True
            ),
        },
    }
    result = {
        "model_name": model_name,
        "loss_metric": loss_metric,
        "checkpoint": display_project_path(checkpoint_path),
        "checkpoint_epoch": checkpoint_epoch,
        "checkpoint_config": checkpoint_config,
        "global_sigma": GLOBAL_SIGMA,
        "metrics": metrics,
        "vector_preview": {
            "query_x384": vector_preview(query_x384),
            "query_z64_clean": vector_preview(query_z64_clean),
            "profile_x384": vector_preview(profile_x384),
            "profile_z64_clean": vector_preview(profile_z64_clean),
            "profile_z64_noisy_by_seed": {
                seed: vector_preview(tensor)
                for seed, tensor in noisy_vectors.items()
            },
        },
        "vector_tensor_file": display_project_path(vector_path),
        "vector_tensor_sha256": vector_sha256,
    }
    return result, input_audit


def model_specs(
    cosine_root: Path,
    euclidean_root: Path,
    cosine_epochs: Sequence[int],
    euclidean_epochs: Sequence[int],
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {
            "name": "original",
            "loss_metric": "untrained",
            "checkpoint": None,
            "epoch": None,
        }
    ]
    specs.extend(
        {
            "name": f"cosine_cdi_epoch_{epoch}",
            "loss_metric": "cosine",
            "checkpoint": cosine_root / "cdi" / f"epoch_{epoch}.pt",
            "epoch": epoch,
        }
        for epoch in cosine_epochs
    )
    specs.extend(
        {
            "name": f"euclidean_cdi_epoch_{epoch}",
            "loss_metric": "euclidean",
            "checkpoint": euclidean_root / "cdi" / f"epoch_{epoch}.pt",
            "epoch": epoch,
        }
        for epoch in euclidean_epochs
    )
    return specs


def main() -> None:
    args = parse_args()
    validate_args(args)
    train_path = resolve_project_path(args.train_path)
    test_path = resolve_project_path(args.test_path)
    cosine_root = resolve_project_path(args.cosine_checkpoint_root)
    euclidean_root = resolve_project_path(args.euclidean_checkpoint_root)
    raw_profiles = load_records(train_path, "profile")
    raw_queries = load_records(test_path, "query")
    overlap_count = normalized_overlap(raw_profiles, raw_queries)

    profile_indices = deterministic_indices(
        len(raw_profiles), args.max_profiles, args.sample_seed
    )
    query_indices = deterministic_indices(
        len(raw_queries), args.max_queries, args.sample_seed + 1
    )
    profiles = select_records(raw_profiles, profile_indices)
    queries = select_records(raw_queries, query_indices)
    if len(profiles) <= 10:
        raise ValueError("At least 11 selected profiles are required.")
    candidate_pools = build_candidate_pools(
        len(queries),
        len(profiles),
        args.candidate_pool_size,
        args.candidate_pool_seed,
    )
    pool_hash = candidate_pool_hash(candidate_pools)
    pool_label = f"pool{args.candidate_pool_size}"
    basename = (
        f"cdi_embedding_pipeline_audit_global_sigma0p1_"
        f"p{len(profiles)}_q{len(queries)}_{pool_label}_{args.output_tag}"
    )
    output_path = OUTPUT_DIR / f"{basename}.json"
    specs = model_specs(
        cosine_root,
        euclidean_root,
        args.cosine_epochs,
        args.euclidean_epochs,
    )
    vector_paths = {
        spec["name"]: OUTPUT_DIR / f"{basename}_{spec['name']}_vectors.pt"
        for spec in specs
    }
    targets = [output_path]
    if args.save_vectors:
        targets.extend(vector_paths.values())
    existing = [path for path in targets if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite output(s): "
            + ", ".join(str(path) for path in existing)
        )
    for spec in specs:
        checkpoint = spec["checkpoint"]
        if checkpoint is not None and not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    selected_device = torch.device(
        args.device
        if args.device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    input_audit: dict[str, Any] | None = None
    for spec in specs:
        print(f"Auditing {spec['name']}...")
        checkpoint_config: dict[str, Any] | None = None
        if spec["checkpoint"] is None:
            model = build_original(selected_device)
        else:
            model, checkpoint_config = load_checkpoint_model(
                spec["checkpoint"], spec["loss_metric"], selected_device
            )
        result, input_audit = audit_model(
            model_name=spec["name"],
            loss_metric=spec["loss_metric"],
            model=model,
            checkpoint_path=spec["checkpoint"],
            checkpoint_epoch=spec["epoch"],
            checkpoint_config=checkpoint_config,
            query_records=queries,
            profile_records=profiles,
            candidate_pools=candidate_pools,
            noise_seeds=args.noise_seeds,
            batch_size=args.batch_size,
            input_audit=input_audit,
            vector_path=(vector_paths[spec["name"]] if args.save_vectors else None),
        )
        results[spec["name"]] = result
        model.to("cpu")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    original_metrics = results["original"]["metrics"]
    deltas = {
        name: numeric_differences(original_metrics, result["metrics"])
        for name, result in results.items()
        if name != "original"
    }
    if input_audit is None:
        raise RuntimeError("Input token audit was not generated.")
    input_audit.update(
        {
            "train_path": display_project_path(train_path),
            "test_path": display_project_path(test_path),
            "train_sha256": sha256_file(train_path),
            "test_sha256": sha256_file(test_path),
            "train_test_normalized_overlap_count": overlap_count,
            "selected_profile_count": len(profiles),
            "selected_query_count": len(queries),
            "selected_profile_indices": profile_indices,
            "selected_query_indices": query_indices,
        }
    )
    payload = {
        "code_version": CODE_VERSION,
        "global_sigma": GLOBAL_SIGMA,
        "retrieval_score": "raw_inner_product",
        "query_embedding_noise": False,
        "profile_embedding_noise": True,
        "arguments": {
            key: display_project_path(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "input_audit": input_audit,
        "candidate_pool": {
            "strategy": "per_query_deterministic_uniform_without_replacement",
            "size": args.candidate_pool_size,
            "seed": args.candidate_pool_seed,
            "shape": list(candidate_pools.shape),
            "sha256": pool_hash,
        },
        "noise_seeds": args.noise_seeds,
        "models": results,
        "differences_from_original": deltas,
    }
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Audit saved to: {output_path}")


if __name__ == "__main__":
    main()
