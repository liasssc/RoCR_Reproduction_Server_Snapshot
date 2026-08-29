"""Evaluate MIPS robustness for Original, RoCR-CDE, and RoCR-CDI."""

from __future__ import annotations

import argparse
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

TEST_PATH = ROOT / "data/lamp2/user_based/test_inputs.json"

DEFAULT_CHECKPOINT_ROOT = ROOT / "outputs/checkpoints"
CHECKPOINT_PATHS = {
    "cde": DEFAULT_CHECKPOINT_ROOT / "cde/epoch_10.pt",
    "cdi": DEFAULT_CHECKPOINT_ROOT / "cdi/epoch_10.pt",
}

OUTPUT_DIR = ROOT / "outputs/mips"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate clean-reference vs FeFET2-noisy "
            "Top-1 MIPS accuracy."
        )
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--max_queries",
        type=int,
        default=None,
        help="Optional limit for smoke testing.",
    )
    parser.add_argument(
        "--device_variation_sigma",
        type=float,
        default=None,
        help=(
            "Optional uniform FeFET2 cell sigma override. Omit to preserve "
            "Device-2 level sigmas/checkpoint configuration."
        ),
    )
    parser.add_argument(
        "--checkpoint_root",
        type=Path,
        default=Path("outputs/checkpoints"),
        help="Checkpoint root; relative paths are resolved from project ROOT.",
    )
    parser.add_argument(
        "--output_tag",
        default=None,
        help="Optional safe suffix containing letters, digits, '_' or '-'.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_test_data() -> list[dict[str, Any]]:
    if not TEST_PATH.is_file():
        raise FileNotFoundError(
            f"LaMP2 test file not found: {TEST_PATH}"
        )

    with TEST_PATH.open("r", encoding="utf-8") as stream:
        data = json.load(stream)

    if not isinstance(data, list):
        raise TypeError(
            "LaMP2 test JSON root must be a list."
        )

    for index, record in enumerate(data):
        if not isinstance(record, dict):
            raise TypeError(
                f"Invalid test record at index {index}."
            )

        query = record.get("input")
        profiles = record.get("profile")

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                f"Invalid query at index {index}."
            )

        if not isinstance(profiles, list) or not profiles:
            raise ValueError(
                f"Invalid profile list at index {index}."
            )

        for profile_index, profile in enumerate(profiles):
            if not isinstance(profile, dict):
                raise TypeError(
                    "Invalid profile entry at "
                    f"query {index}, profile {profile_index}."
                )

            description = profile.get("description")

            if (
                not isinstance(description, str)
                or not description.strip()
            ):
                raise ValueError(
                    "Invalid profile description at "
                    f"query {index}, profile {profile_index}."
                )

    return data


def build_original_model(
    device: str | None,
    seed: int,
    device_variation_sigma_override: float | None = None,
) -> RoCRModel:
    # Recreate the training-time initialization deterministically.
    set_seed(seed)

    model = RoCRModel(
        model_path=DEFAULT_MODEL_PATH,
        embedding_dim=64,
        precision="int8",
        device_name="FeFET2",
        device_variation_sigma=device_variation_sigma_override,
        device=device,
    )

    model.eval()

    return model


def load_checkpoint_model(
    checkpoint_path: Path,
    device: str | None,
    device_variation_sigma_override: float | None = None,
) -> RoCRModel:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    if (
        not isinstance(checkpoint, dict)
        or "model_state_dict" not in checkpoint
    ):
        raise ValueError(
            f"Invalid checkpoint: {checkpoint_path}"
        )

    config = checkpoint.get("config", {})

    checkpoint_sigma = config.get(
        "device_variation_sigma",
        None,
    )
    effective_sigma = (
        device_variation_sigma_override
        if device_variation_sigma_override is not None
        else checkpoint_sigma
    )
    model = RoCRModel(
        model_path=DEFAULT_MODEL_PATH,
        embedding_dim=int(
            config.get("embedding_dim", 64)
        ),
        precision=str(
            config.get("precision", "int8")
        ),
        device_name=str(
            config.get("device_name", "FeFET2")
        ),
        device_variation_sigma=effective_sigma,
        device=device,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    return model


def noise_configuration(
    model: RoCRModel,
    device_variation_sigma_override: float | None,
) -> dict[str, Any]:
    effective_sigma = model.device_variation.global_sigma
    return {
        "device_name": model.device_variation.device_name,
        "device_variation_sigma_override": (
            device_variation_sigma_override
        ),
        "effective_device_variation_sigma": effective_sigma,
        "noise_model": (
            "global_uniform_sigma"
            if effective_sigma is not None
            else "device2_level_dependent_sigma"
        ),
    }


def sigma_output_suffix(device_variation_sigma: float | None) -> str:
    if device_variation_sigma is None:
        return ""
    value = format(device_variation_sigma, ".12g")
    safe_value = value.replace("-", "m").replace("+", "").replace(".", "p")
    return f"_global_sigma{safe_value}"


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def checkpoint_paths_for_root(checkpoint_root: Path) -> dict[str, Path]:
    return {
        "cde": checkpoint_root / "cde/epoch_10.pt",
        "cdi": checkpoint_root / "cdi/epoch_10.pt",
    }


def display_project_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def output_tag_suffix(output_tag: str | None) -> str:
    return f"_{output_tag}" if output_tag is not None else ""


@torch.inference_mode()
def encode_clean(
    model: RoCRModel,
    texts: list[str],
    batch_size: int,
) -> torch.Tensor:
    batches: list[torch.Tensor] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        output = model(
            batch,
            dropout_rate=0.0,
        )

        clean = output["embedding_clean"]

        batches.append(clean)

    return torch.cat(
        batches,
        dim=0,
    )


@torch.inference_mode()
def encode_clean_and_noisy(
    model: RoCRModel,
    texts: list[str],
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    clean_batches: list[torch.Tensor] = []
    noisy_batches: list[torch.Tensor] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        output = model(
            batch,
            dropout_rate=0.0,
        )

        clean_batches.append(
            output["embedding_clean"]
        )

        noisy_batches.append(
            output["embedding_noisy"]
        )

    clean = torch.cat(
        clean_batches,
        dim=0,
    )

    noisy = torch.cat(
        noisy_batches,
        dim=0,
    )

    return clean, noisy


@torch.inference_mode()
def evaluate_model(
    model_name: str,
    model: RoCRModel,
    records: list[dict[str, Any]],
    batch_size: int,
) -> dict[str, Any]:
    matched = 0
    total = 0

    clean_margins: list[float] = []
    noisy_score_changes: list[float] = []

    results: list[dict[str, Any]] = []

    for record in tqdm(
        records,
        desc=f"MIPS {model_name}",
    ):
        query_text = record["input"]

        profiles = record["profile"]

        profile_texts = [
            profile["description"]
            for profile in profiles
        ]

        profile_ids = [
            str(
                profile.get(
                    "id",
                    index,
                )
            )
            for index, profile in enumerate(profiles)
        ]

        # Query is not stored in NVM, so use clean query embedding.
        query_embedding = encode_clean(
            model=model,
            texts=[query_text],
            batch_size=1,
        )

        # Profile/document embeddings:
        # clean = no device variation reference
        # noisy = FeFET2 variation
        clean_profiles, noisy_profiles = (
            encode_clean_and_noisy(
                model=model,
                texts=profile_texts,
                batch_size=batch_size,
            )
        )

        # Maximum Inner Product Search.
        clean_scores = torch.matmul(
            clean_profiles,
            query_embedding.squeeze(0),
        )

        noisy_scores = torch.matmul(
            noisy_profiles,
            query_embedding.squeeze(0),
        )

        clean_top_index = int(
            torch.argmax(clean_scores).item()
        )

        noisy_top_index = int(
            torch.argmax(noisy_scores).item()
        )

        clean_top_id = profile_ids[
            clean_top_index
        ]

        noisy_top_id = profile_ids[
            noisy_top_index
        ]

        is_match = (
            clean_top_index == noisy_top_index
        )

        matched += int(is_match)
        total += 1

        if clean_scores.numel() >= 2:
            clean_top2 = torch.topk(
                clean_scores,
                k=2,
            ).values

            clean_margin = float(
                (
                    clean_top2[0]
                    - clean_top2[1]
                ).item()
            )

            clean_margins.append(
                clean_margin
            )

        reference_score_clean = float(
            clean_scores[
                clean_top_index
            ].item()
        )

        reference_score_noisy = float(
            noisy_scores[
                clean_top_index
            ].item()
        )

        noisy_score_changes.append(
            abs(
                reference_score_noisy
                - reference_score_clean
            )
        )

        results.append(
            {
                "query_id": str(
                    record.get(
                        "id",
                        total - 1,
                    )
                ),
                "profile_count": len(
                    profiles
                ),
                "reference_profile_id": (
                    clean_top_id
                ),
                "noisy_profile_id": (
                    noisy_top_id
                ),
                "matched": is_match,
                "reference_score_clean": (
                    reference_score_clean
                ),
                "reference_score_noisy": (
                    reference_score_noisy
                ),
            }
        )

    if total == 0:
        raise RuntimeError(
            "No queries were evaluated."
        )

    accuracy = matched / total

    mean_clean_margin = (
        float(np.mean(clean_margins))
        if clean_margins
        else float("nan")
    )

    mean_score_change = float(
        np.mean(noisy_score_changes)
    )

    return {
        "model": model_name,
        "queries": total,
        "matched": matched,
        "mips_accuracy": accuracy,
        "mean_clean_top1_top2_margin": (
            mean_clean_margin
        ),
        "mean_reference_score_abs_change": (
            mean_score_change
        ),
        "query_results": results,
    }


def print_summary(result: dict[str, Any]) -> None:
    print()
    print("=" * 70)
    print(f"Model: {result['model']}")
    print(
        f"Queries: {result['queries']}"
    )
    print(
        f"Matched: {result['matched']}"
    )
    print(
        "MIPS Accuracy: "
        f"{result['mips_accuracy']:.6f}"
    )
    print(
        "Mean clean Top1-Top2 margin: "
        f"{result['mean_clean_top1_top2_margin']:.8f}"
    )
    print(
        "Mean reference score |delta|: "
        f"{result['mean_reference_score_abs_change']:.8f}"
    )


def main() -> None:
    args = parse_args()

    if args.batch_size <= 0:
        raise ValueError(
            "batch_size must be positive."
        )
    if (
        args.device_variation_sigma is not None
        and args.device_variation_sigma < 0
    ):
        raise ValueError(
            "device_variation_sigma must be non-negative."
        )
    if args.output_tag is not None and not re.fullmatch(
        r"[A-Za-z0-9_-]+",
        args.output_tag,
    ):
        raise ValueError(
            "output_tag may contain only letters, digits, underscores, "
            "and hyphens."
        )

    checkpoint_root = resolve_project_path(args.checkpoint_root)
    checkpoint_paths = checkpoint_paths_for_root(checkpoint_root)

    set_seed(args.seed)

    records = load_test_data()

    if args.max_queries is not None:
        if args.max_queries <= 0:
            raise ValueError(
                "max_queries must be positive."
            )

        records = records[
            :args.max_queries
        ]

    print(
        f"Evaluation queries: {len(records)}"
    )
    print(
        f"Noise seed: {args.seed}"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_results: list[dict[str, Any]] = []
    noise_audits: dict[str, dict[str, Any]] = {}

    # ---------------------------------------------------------
    # 1. Original / untrained model
    # ---------------------------------------------------------
    print()
    print(
        "Loading Original/untrained model..."
    )

    original_model = build_original_model(
        device=args.device,
        seed=42,
        device_variation_sigma_override=args.device_variation_sigma,
    )
    noise_audits["original"] = noise_configuration(
        original_model,
        args.device_variation_sigma,
    )

    print(
        f"Device: {original_model.current_device}"
    )

    # Reset noise RNG so model initialization does not change
    # the device-noise sequence.
    set_seed(args.seed)

    original_result = evaluate_model(
        model_name="Original",
        model=original_model,
        records=records,
        batch_size=args.batch_size,
    )

    print_summary(
        original_result
    )

    all_results.append(
        original_result
    )

    del original_model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---------------------------------------------------------
    # 2. RoCR-CDE
    # ---------------------------------------------------------
    print()
    print(
        "Loading RoCR-CDE checkpoint..."
    )

    cde_model = load_checkpoint_model(
        checkpoint_path=(
            checkpoint_paths["cde"]
        ),
        device=args.device,
        device_variation_sigma_override=args.device_variation_sigma,
    )
    noise_audits["cde"] = noise_configuration(
        cde_model,
        args.device_variation_sigma,
    )

    print(
        f"Device: {cde_model.current_device}"
    )

    set_seed(args.seed)

    cde_result = evaluate_model(
        model_name="RoCR-CDE",
        model=cde_model,
        records=records,
        batch_size=args.batch_size,
    )

    print_summary(
        cde_result
    )

    all_results.append(
        cde_result
    )

    del cde_model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---------------------------------------------------------
    # 3. RoCR-CDI
    # ---------------------------------------------------------
    print()
    print(
        "Loading RoCR-CDI checkpoint..."
    )

    cdi_model = load_checkpoint_model(
        checkpoint_path=(
            checkpoint_paths["cdi"]
        ),
        device=args.device,
        device_variation_sigma_override=args.device_variation_sigma,
    )
    noise_audits["cdi"] = noise_configuration(
        cdi_model,
        args.device_variation_sigma,
    )

    print(
        f"Device: {cdi_model.current_device}"
    )

    set_seed(args.seed)

    cdi_result = evaluate_model(
        model_name="RoCR-CDI",
        model=cdi_model,
        records=records,
        batch_size=args.batch_size,
    )

    print_summary(
        cdi_result
    )

    all_results.append(
        cdi_result
    )

    output_suffix = sigma_output_suffix(args.device_variation_sigma)
    output_suffix += output_tag_suffix(args.output_tag)
    output_path = (
        OUTPUT_DIR
        / f"mips_results_seed{args.seed}{output_suffix}.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(
            {
                "seed": args.seed,
                "device_name": "FeFET2",
                "device_variation_sigma_override": (
                    args.device_variation_sigma
                ),
                "effective_device_variation_sigma": {
                    name: audit["effective_device_variation_sigma"]
                    for name, audit in noise_audits.items()
                },
                "noise_model": {
                    name: audit["noise_model"]
                    for name, audit in noise_audits.items()
                },
                "noise_configuration_by_model": noise_audits,
                "checkpoint_root": display_project_path(checkpoint_root),
                "checkpoints": {
                    name: display_project_path(path)
                    for name, path in checkpoint_paths.items()
                },
                "test_path": str(
                    TEST_PATH
                ),
                "results": all_results,
            },
            stream,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print("=" * 70)
    print("FINAL COMPARISON")
    print("=" * 70)

    for result in all_results:
        print(
            f"{result['model']:<12} "
            f"MIPS Accuracy = "
            f"{result['mips_accuracy']:.6f} "
            f"({result['matched']}/"
            f"{result['queries']})"
        )

    print()
    print(
        f"Detailed results saved to: "
        f"{output_path}"
    )


if __name__ == "__main__":
    main()
