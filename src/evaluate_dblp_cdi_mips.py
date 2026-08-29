"""Evaluate DBLP-domain CDI clean/noisy MIPS stability.

Queries come exclusively from the held-out DBLP test split, while the
retrieval bank comes exclusively from the DBLP training split.  This script
does not load a generator and does not apply external embedding normalization.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from models.rocr_model import DEFAULT_MODEL_PATH, RoCRModel


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data/profile_candidate/dblp_cdi_sampled_train.json"
TEST_PATH = ROOT / "data/profile_candidate/dblp_cdi_sampled_test.json"
DEFAULT_CHECKPOINT_ROOT = Path("outputs/checkpoints_global_sigma0p1")
OUTPUT_DIR = ROOT / "outputs/mips"
BASELINE_INITIALIZATION_SEED = 42
DEVICE_NAME = "FeFET2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Original and RoCR-CDI clean/noisy raw-inner-product "
            "MIPS stability on held-out DBLP queries."
        )
    )
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--query_batch_size", type=int, default=128)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Device-noise seed; baseline weights always use seed 42.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--max_queries", type=int, default=None)
    parser.add_argument("--max_profiles", type=int, default=None)
    parser.add_argument(
        "--train_path",
        type=Path,
        default=TRAIN_PATH,
        help="DBLP profile-bank JSON; relative paths resolve from project ROOT.",
    )
    parser.add_argument(
        "--test_path",
        type=Path,
        default=TEST_PATH,
        help="DBLP held-out query JSON; relative paths resolve from project ROOT.",
    )
    parser.add_argument(
        "--candidate_pool_size",
        type=int,
        default=None,
        help=(
            "Optional per-query candidate count. Omit to use the complete "
            "global profile bank."
        ),
    )
    parser.add_argument(
        "--candidate_pool_seed",
        type=int,
        default=42,
        help="Independent seed used only for deterministic candidate pools.",
    )
    parser.add_argument(
        "--device_variation_sigma",
        type=float,
        default=None,
        help=(
            "Optional global uniform sigma override. Explicit 0.0 is valid; "
            "when omitted, Original uses Device-2 level sigmas and CDI uses "
            "its checkpoint configuration."
        ),
    )
    parser.add_argument(
        "--checkpoint_root",
        type=Path,
        default=DEFAULT_CHECKPOINT_ROOT,
        help="Checkpoint root; relative paths are resolved from project ROOT.",
    )
    parser.add_argument(
        "--checkpoint_epoch",
        type=int,
        default=10,
        help="CDI checkpoint epoch to evaluate (1 through 10).",
    )
    parser.add_argument(
        "--output_tag",
        default=None,
        help="Optional suffix containing only letters, digits, '_' or '-'.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if args.query_batch_size <= 0:
        raise ValueError("query_batch_size must be positive.")
    if args.max_queries is not None and args.max_queries <= 0:
        raise ValueError("max_queries must be positive when provided.")
    if args.max_profiles is not None and args.max_profiles <= 0:
        raise ValueError("max_profiles must be positive when provided.")
    if args.candidate_pool_size is not None and args.candidate_pool_size < 2:
        raise ValueError("candidate_pool_size must be at least 2 when provided.")
    if not 1 <= args.checkpoint_epoch <= 10:
        raise ValueError("checkpoint_epoch must be between 1 and 10.")
    if (
        args.device_variation_sigma is not None
        and args.device_variation_sigma < 0
    ):
        raise ValueError("device_variation_sigma must be non-negative.")
    if args.output_tag is not None and not re.fullmatch(
        r"[A-Za-z0-9_-]+", args.output_tag
    ):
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


def display_project_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_content_records(path: Path, split_name: str) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"DBLP {split_name} file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        raw_records = json.load(stream)
    if not isinstance(raw_records, list):
        raise TypeError(f"DBLP {split_name} JSON root must be a list.")

    texts: list[str] = []
    for index, record in enumerate(raw_records):
        if not isinstance(record, dict):
            raise TypeError(
                f"DBLP {split_name} record {index} must be an object."
            )
        content = record.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"DBLP {split_name} record {index} has invalid content."
            )
        texts.append(content)
    return texts


def normalize_overlap_text(text: str) -> str:
    """Normalize only for train/test leakage detection, never for encoding."""
    return " ".join(text.casefold().split())


def count_train_test_overlap(train_texts: list[str], test_texts: list[str]) -> int:
    normalized_train = {normalize_overlap_text(text) for text in train_texts}
    return sum(
        normalize_overlap_text(text) in normalized_train for text in test_texts
    )


def build_candidate_pools(
    query_count: int,
    profile_count: int,
    candidate_pool_size: int | None,
    candidate_pool_seed: int,
) -> torch.Tensor | None:
    """Build shared deterministic per-query profile indices on the CPU."""
    if candidate_pool_size is None:
        return None
    if candidate_pool_size < 2:
        raise ValueError("candidate_pool_size must be at least 2.")
    if candidate_pool_size > profile_count:
        raise ValueError(
            "candidate_pool_size cannot exceed the actual profile count: "
            f"{candidate_pool_size} > {profile_count}."
        )
    pools = [
        random.Random(candidate_pool_seed + query_index).sample(
            range(profile_count), candidate_pool_size
        )
        for query_index in range(query_count)
    ]
    return torch.tensor(pools, dtype=torch.long, device="cpu")


def build_original_model(
    device: str | None,
    sigma_override: float | None,
) -> RoCRModel:
    set_seed(BASELINE_INITIALIZATION_SEED)
    model = RoCRModel(
        model_path=DEFAULT_MODEL_PATH,
        embedding_dim=64,
        precision="int8",
        device_name=DEVICE_NAME,
        device_variation_sigma=sigma_override,
        device=device,
    )
    model.eval()
    return model


def load_cdi_model(
    checkpoint_path: Path,
    device: str | None,
    sigma_override: float | None,
) -> RoCRModel:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"CDI checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid CDI checkpoint: {checkpoint_path}")
    config = checkpoint.get("config", {})
    if not isinstance(config, dict):
        raise TypeError("CDI checkpoint config must be an object.")

    checkpoint_sigma = config.get("device_variation_sigma", None)
    effective_sigma = (
        sigma_override if sigma_override is not None else checkpoint_sigma
    )
    model = RoCRModel(
        model_path=DEFAULT_MODEL_PATH,
        embedding_dim=int(config.get("embedding_dim", 64)),
        precision=str(config.get("precision", "int8")),
        device_name=str(config.get("device_name", DEVICE_NAME)),
        device_variation_sigma=effective_sigma,
        device=device,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model


def noise_audit(
    model: RoCRModel,
    sigma_override: float | None,
) -> dict[str, Any]:
    effective_sigma = model.device_variation.global_sigma
    return {
        "device_name": model.device_variation.device_name,
        "device_variation_sigma_override": sigma_override,
        "effective_device_variation_sigma": effective_sigma,
        "noise_model": (
            "global_uniform_sigma"
            if effective_sigma is not None
            else "device2_level_dependent_sigma"
        ),
    }


def _check_finite(tensor: torch.Tensor, name: str) -> None:
    if not bool(torch.isfinite(tensor).all().item()):
        raise RuntimeError(f"Non-finite values found in {name}.")


def norm_summary(
    embeddings: torch.Tensor,
    include_percentiles: bool,
) -> dict[str, float]:
    """Report embedding norms without modifying or normalizing embeddings."""
    norms = torch.linalg.vector_norm(embeddings, dim=1)
    _check_finite(norms, "embedding norms")
    summary = {
        "min": float(norms.min().item()),
        "mean": float(norms.mean().item()),
        "max": float(norms.max().item()),
    }
    if include_percentiles:
        summary["p95"] = float(torch.quantile(norms, 0.95).item())
        summary["p99"] = float(torch.quantile(norms, 0.99).item())
    return summary


@torch.inference_mode()
def encode_clean(
    model: RoCRModel,
    texts: list[str],
    batch_size: int,
    description: str,
) -> torch.Tensor:
    batches: list[torch.Tensor] = []
    for start in tqdm(
        range(0, len(texts), batch_size),
        desc=description,
        unit="batch",
    ):
        output = model(texts[start:start + batch_size], dropout_rate=0.0)
        clean = output["embedding_clean"]
        _check_finite(clean, f"{description} clean embeddings")
        batches.append(clean)
    return torch.cat(batches, dim=0)


@torch.inference_mode()
def encode_profiles_clean_and_noisy(
    model: RoCRModel,
    texts: list[str],
    batch_size: int,
    description: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    clean_batches: list[torch.Tensor] = []
    noisy_batches: list[torch.Tensor] = []
    for start in tqdm(
        range(0, len(texts), batch_size),
        desc=description,
        unit="batch",
    ):
        output = model(texts[start:start + batch_size], dropout_rate=0.0)
        clean = output["embedding_clean"]
        noisy = output["embedding_noisy"]
        _check_finite(clean, f"{description} clean embeddings")
        _check_finite(noisy, f"{description} noisy embeddings")
        clean_batches.append(clean)
        noisy_batches.append(noisy)
    return torch.cat(clean_batches, dim=0), torch.cat(noisy_batches, dim=0)


@torch.inference_mode()
def evaluate_mips(
    model_name: str,
    model: RoCRModel,
    query_texts: list[str],
    profile_texts: list[str],
    batch_size: int,
    query_batch_size: int,
    noise_seed: int,
    candidate_pools: torch.Tensor | None,
) -> dict[str, Any]:
    # Query forward also computes device noise. Only clean query embeddings are
    # retained, then the RNG is reset so that discarded query noise cannot
    # alter the profile-noise sequence.
    query_embeddings = encode_clean(
        model, query_texts, batch_size, f"{model_name} queries"
    )
    set_seed(noise_seed)
    clean_profiles, noisy_profiles = encode_profiles_clean_and_noisy(
        model, profile_texts, batch_size, f"{model_name} profiles"
    )

    matched_count = 0
    margin_sum = 0.0
    score_change_sum = 0.0
    query_results: list[dict[str, Any]] = []
    clean_top1_profile_ids: list[int] = []
    noisy_top1_profile_ids: list[int] = []
    next_progress_query = 50

    for start in tqdm(
        range(0, len(query_texts), query_batch_size),
        desc=f"{model_name} raw MIPS",
        unit="query-batch",
    ):
        query_batch = query_embeddings[start:start + query_batch_size]
        if candidate_pools is None:
            # Preserve the original global profile-bank matrix multiply.
            clean_scores = query_batch @ clean_profiles.T
            noisy_scores = query_batch @ noisy_profiles.T
            clean_top2 = torch.topk(clean_scores, k=2, dim=1)
            clean_top1_indices = clean_top2.indices[:, 0]
            noisy_top1_indices = torch.argmax(noisy_scores, dim=1)
        else:
            pool_indices = candidate_pools[
                start:start + query_batch.shape[0]
            ].to(query_batch.device)
            clean_candidates = clean_profiles[pool_indices]
            noisy_candidates = noisy_profiles[pool_indices]
            clean_scores = torch.bmm(
                clean_candidates, query_batch.unsqueeze(2)
            ).squeeze(2)
            noisy_scores = torch.bmm(
                noisy_candidates, query_batch.unsqueeze(2)
            ).squeeze(2)
            clean_top2 = torch.topk(clean_scores, k=2, dim=1)
            clean_local_indices = clean_top2.indices[:, 0]
            noisy_local_indices = torch.argmax(noisy_scores, dim=1)
            clean_top1_indices = torch.gather(
                pool_indices, 1, clean_local_indices.unsqueeze(1)
            ).squeeze(1)
            noisy_top1_indices = torch.gather(
                pool_indices, 1, noisy_local_indices.unsqueeze(1)
            ).squeeze(1)
        _check_finite(clean_scores, f"{model_name} clean MIPS scores")
        _check_finite(noisy_scores, f"{model_name} noisy MIPS scores")

        matches = clean_top1_indices.eq(noisy_top1_indices)
        matched_count += int(matches.sum().item())
        margin_sum += float(
            (clean_top2.values[:, 0] - clean_top2.values[:, 1]).sum().item()
        )

        row_indices = torch.arange(query_batch.shape[0], device=query_batch.device)
        if candidate_pools is None:
            reference_clean = clean_scores[row_indices, clean_top1_indices]
            reference_noisy = noisy_scores[row_indices, clean_top1_indices]
        else:
            reference_local_indices = clean_top2.indices[:, 0]
            reference_clean = clean_scores[row_indices, reference_local_indices]
            reference_noisy = noisy_scores[row_indices, reference_local_indices]
        score_change_sum += float(
            torch.abs(reference_noisy - reference_clean).sum().item()
        )

        for offset in range(query_batch.shape[0]):
            clean_global_id = int(clean_top1_indices[offset].item())
            noisy_global_id = int(noisy_top1_indices[offset].item())
            clean_top1_profile_ids.append(clean_global_id)
            noisy_top1_profile_ids.append(noisy_global_id)
            query_results.append(
                {
                    "query_id": str(start + offset),
                    "reference_profile_id": str(
                        clean_global_id
                    ),
                    "noisy_profile_id": str(
                        noisy_global_id
                    ),
                    "matched": bool(matches[offset].item()),
                    "reference_score_clean": float(reference_clean[offset].item()),
                    "reference_score_noisy": float(reference_noisy[offset].item()),
                }
            )

        processed_queries = min(start + query_batch.shape[0], len(query_texts))
        while processed_queries >= next_progress_query:
            print(
                f"{model_name} MIPS progress: "
                f"{next_progress_query}/{len(query_texts)} queries"
            )
            next_progress_query += 50

    query_count = len(query_texts)
    clean_counts = Counter(clean_top1_profile_ids)
    noisy_counts = Counter(noisy_top1_profile_ids)
    max_clean_frequency = max(clean_counts.values())
    max_noisy_frequency = max(noisy_counts.values())
    return {
        "model": model_name,
        "queries": query_count,
        "profiles": len(profile_texts),
        "matched": matched_count,
        "mips_accuracy": matched_count / query_count,
        "mean_clean_top1_top2_margin": margin_sum / query_count,
        "mean_reference_score_abs_change": score_change_sum / query_count,
        "unique_clean_top1_profiles": len(clean_counts),
        "unique_noisy_top1_profiles": len(noisy_counts),
        "max_clean_top1_frequency": max_clean_frequency,
        "max_noisy_top1_frequency": max_noisy_frequency,
        "max_clean_top1_rate": max_clean_frequency / query_count,
        "max_noisy_top1_rate": max_noisy_frequency / query_count,
        "query_clean_norm": norm_summary(
            query_embeddings, include_percentiles=False
        ),
        "profile_clean_norm": norm_summary(
            clean_profiles, include_percentiles=True
        ),
        "profile_noisy_norm": norm_summary(
            noisy_profiles, include_percentiles=True
        ),
        "query_results": query_results,
    }


def sigma_output_suffix(sigma: float | None) -> str:
    if sigma is None:
        return ""
    value = format(sigma, ".12g")
    safe_value = value.replace("-", "m").replace("+", "").replace(".", "p")
    return f"_global_sigma{safe_value}"


def output_tag_suffix(output_tag: str | None) -> str:
    return f"_{output_tag}" if output_tag is not None else ""


def candidate_pool_output_suffix(
    candidate_pool_size: int | None,
    candidate_pool_seed: int,
) -> str:
    if candidate_pool_size is None:
        return ""
    return f"_pool{candidate_pool_size}_poolseed{candidate_pool_seed}"


def output_path_for(
    seed: int,
    sigma: float | None,
    candidate_pool_size: int | None,
    candidate_pool_seed: int,
    checkpoint_epoch: int,
    output_tag: str | None,
) -> Path:
    suffix = sigma_output_suffix(sigma)
    suffix += candidate_pool_output_suffix(
        candidate_pool_size, candidate_pool_seed
    )
    suffix += f"_epoch{checkpoint_epoch}"
    suffix += output_tag_suffix(output_tag)
    return OUTPUT_DIR / f"dblp_cdi_mips_seed{seed}{suffix}.json"


def print_model_summary(result: dict[str, Any]) -> None:
    print(
        f"{result['model']}: MIPS accuracy={result['mips_accuracy']:.6f} "
        f"({result['matched']}/{result['queries']}), "
        f"mean margin={result['mean_clean_top1_top2_margin']:.8f}, "
        "mean reference |score change|="
        f"{result['mean_reference_score_abs_change']:.8f}"
    )


def main() -> None:
    args = parse_args()
    validate_args(args)

    checkpoint_root = resolve_project_path(args.checkpoint_root)
    cdi_checkpoint = (
        checkpoint_root / "cdi" / f"epoch_{args.checkpoint_epoch}.pt"
    )
    if not cdi_checkpoint.is_file():
        raise FileNotFoundError(f"CDI checkpoint not found: {cdi_checkpoint}")

    train_path = resolve_project_path(args.train_path)
    test_path = resolve_project_path(args.test_path)
    train_texts = load_content_records(train_path, "train")
    test_texts = load_content_records(test_path, "test")
    overlap_count = count_train_test_overlap(train_texts, test_texts)
    if overlap_count:
        raise RuntimeError(
            "Normalized DBLP train/test text overlap detected: "
            f"{overlap_count} test records overlap the train bank."
        )

    if args.max_profiles is not None:
        train_texts = train_texts[:args.max_profiles]
    if args.max_queries is not None:
        test_texts = test_texts[:args.max_queries]
    if len(train_texts) < 2:
        raise ValueError("At least two profile documents are required.")
    if not test_texts:
        raise ValueError("At least one held-out query is required.")
    if (
        args.candidate_pool_size is not None
        and args.candidate_pool_size > len(train_texts)
    ):
        raise ValueError(
            "candidate_pool_size cannot exceed the actual profile count: "
            f"{args.candidate_pool_size} > {len(train_texts)}."
        )

    # Generate exactly once and share unchanged between Original and CDI.
    # The independent per-query Random instances do not touch device-noise RNG.
    candidate_pools = build_candidate_pools(
        query_count=len(test_texts),
        profile_count=len(train_texts),
        candidate_pool_size=args.candidate_pool_size,
        candidate_pool_seed=args.candidate_pool_seed,
    )

    output_path = output_path_for(
        args.seed,
        args.device_variation_sigma,
        args.candidate_pool_size,
        args.candidate_pool_seed,
        args.checkpoint_epoch,
        args.output_tag,
    )
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite output: {output_path}")

    print(f"Train profile bank: {len(train_texts)} records from {train_path}")
    print(f"Held-out test queries: {len(test_texts)} records from {test_path}")
    print(f"Normalized train/test overlap: {overlap_count}")
    print(f"Device noise seed: {args.seed}")
    print(
        "Candidate strategy: "
        + (
            "global profile bank"
            if candidate_pools is None
            else (
                f"{args.candidate_pool_size} deterministic candidates/query "
                f"(pool seed {args.candidate_pool_seed})"
            )
        )
    )

    results: dict[str, dict[str, Any]] = {}
    audits: dict[str, dict[str, Any]] = {}

    original_model = build_original_model(
        device=args.device,
        sigma_override=args.device_variation_sigma,
    )
    audits["original"] = noise_audit(original_model, args.device_variation_sigma)
    results["original"] = evaluate_mips(
        "Original",
        original_model,
        test_texts,
        train_texts,
        args.batch_size,
        args.query_batch_size,
        args.seed,
        candidate_pools,
    )
    print_model_summary(results["original"])
    del original_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cdi_model = load_cdi_model(
        checkpoint_path=cdi_checkpoint,
        device=args.device,
        sigma_override=args.device_variation_sigma,
    )
    audits["cdi"] = noise_audit(cdi_model, args.device_variation_sigma)
    results["cdi"] = evaluate_mips(
        "RoCR-CDI",
        cdi_model,
        test_texts,
        train_texts,
        args.batch_size,
        args.query_batch_size,
        args.seed,
        candidate_pools,
    )
    print_model_summary(results["cdi"])
    del cdi_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    payload = {
        "seed": args.seed,
        "baseline_initialization_seed": BASELINE_INITIALIZATION_SEED,
        "train_path": display_project_path(train_path),
        "test_path": display_project_path(test_path),
        "train_profiles": len(train_texts),
        "test_queries": len(test_texts),
        "train_test_overlap_count": overlap_count,
        "retrieval_score": "raw_inner_product",
        "candidate_pool_size": args.candidate_pool_size,
        "candidate_pool_seed": args.candidate_pool_seed,
        "candidate_pool_strategy": (
            "global_profile_bank"
            if args.candidate_pool_size is None
            else "per_query_deterministic_uniform_without_replacement"
        ),
        "profile_bank_size": len(train_texts),
        "candidates_per_query": (
            len(train_texts)
            if args.candidate_pool_size is None
            else args.candidate_pool_size
        ),
        "device_name": DEVICE_NAME,
        "device_variation_sigma_override": args.device_variation_sigma,
        "checkpoint_root": display_project_path(checkpoint_root),
        "checkpoint_epoch": args.checkpoint_epoch,
        "cdi_checkpoint": display_project_path(cdi_checkpoint),
        "noise_configuration_by_model": audits,
        "results": results,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)

    print("=" * 72)
    print("FINAL DBLP CDI MIPS COMPARISON")
    print_model_summary(results["original"])
    print_model_summary(results["cdi"])
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
