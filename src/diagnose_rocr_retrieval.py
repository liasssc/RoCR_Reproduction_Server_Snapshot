"""Diagnose clean semantic retrieval and FeFET2 noise robustness."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Sequence

import torch

from evaluate_rocr_rag import (
    DEFAULT_MODEL_PATH,
    ROOT,
    RoCRModel,
    batched_embeddings,
    build_rocr_model,
    checkpoint_paths_for_root,
    display_project_path,
    extract_movie_description,
    load_test_data,
    noise_configuration,
    output_tag_suffix,
    resolve_project_path,
    set_seed,
    sigma_output_suffix,
    validate_profile,
)


OUTPUT_DIR = ROOT / "outputs/diagnostics"
BASELINE_INITIALIZATION_SEED = 42
PROGRESS_INTERVAL = 50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare clean and noisy RoCR retrieval without running an LLM."
        )
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--max_queries", type=int, default=None)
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


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be positive.")
    if args.max_queries is not None and args.max_queries <= 0:
        raise ValueError("--max_queries must be positive when provided.")
    if (
        args.device_variation_sigma is not None
        and args.device_variation_sigma < 0
    ):
        raise ValueError("--device_variation_sigma must be non-negative.")
    if args.output_tag is not None and not re.fullmatch(
        r"[A-Za-z0-9_-]+",
        args.output_tag,
    ):
        raise ValueError(
            "--output_tag may contain only letters, digits, underscores, "
            "and hyphens."
        )


def retrieve_condition(
    model: RoCRModel,
    test_records: Sequence[dict[str, Any]],
    *,
    condition_name: str,
    profile_noisy: bool,
    batch_size: int,
) -> list[dict[str, str]]:
    """Run one complete condition with explicit clean/noisy profile choice."""
    results: list[dict[str, str]] = []
    total = len(test_records)
    for index, record in enumerate(test_records, start=1):
        query_id = record["id"]
        checked_profiles = [
            validate_profile(profile, query_id, profile_index)
            for profile_index, profile in enumerate(record["profile"])
        ]
        query_text = extract_movie_description(record["input"])
        descriptions = [profile["description"] for profile in checked_profiles]

        query_embedding = batched_embeddings(
            model,
            [query_text],
            batch_size=1,
            noisy=False,
        )[0]
        profile_embeddings = batched_embeddings(
            model,
            descriptions,
            batch_size=batch_size,
            noisy=profile_noisy,
        )
        # Preserve the formal raw inner-product MIPS definition. No cosine or
        # additional normalization is applied here.
        scores = profile_embeddings @ query_embedding
        top_index = int(torch.argmax(scores).item())
        retrieved = checked_profiles[top_index]
        results.append(
            {
                "query_id": query_id,
                "gold_label": record["gold_label"],
                "retrieved_profile_id": retrieved["id"],
                "retrieved_tag": retrieved["tag"],
            }
        )

        if index % PROGRESS_INTERVAL == 0 or index == total:
            print(f"[{condition_name}] {index}/{total} queries")
    return results


def condition_metrics(
    records: Sequence[dict[str, str]],
) -> dict[str, int | float]:
    queries = len(records)
    correct = sum(
        record["retrieved_tag"].strip().lower()
        == record["gold_label"].strip().lower()
        for record in records
    )
    return {
        "queries": queries,
        "retrieved_tag_equals_gold_count": correct,
        "retrieved_tag_equals_gold_rate": correct / queries if queries else 0.0,
    }


def compare_conditions(
    reference: Sequence[dict[str, str]],
    candidate: Sequence[dict[str, str]],
    *,
    improved_name: str,
    harmed_name: str,
) -> dict[str, int | float]:
    if len(reference) != len(candidate):
        raise ValueError("Cannot compare conditions with different lengths.")

    same_profile = 0
    same_tag = 0
    improved = 0
    harmed = 0
    for reference_item, candidate_item in zip(reference, candidate):
        if reference_item["query_id"] != candidate_item["query_id"]:
            raise ValueError("Condition query ordering is inconsistent.")
        if reference_item["gold_label"] != candidate_item["gold_label"]:
            raise ValueError("Condition gold labels are inconsistent.")

        same_profile += (
            reference_item["retrieved_profile_id"]
            == candidate_item["retrieved_profile_id"]
        )
        same_tag += (
            reference_item["retrieved_tag"].strip().lower()
            == candidate_item["retrieved_tag"].strip().lower()
        )
        reference_correct = (
            reference_item["retrieved_tag"].strip().lower()
            == reference_item["gold_label"].strip().lower()
        )
        candidate_correct = (
            candidate_item["retrieved_tag"].strip().lower()
            == candidate_item["gold_label"].strip().lower()
        )
        improved += candidate_correct and not reference_correct
        harmed += reference_correct and not candidate_correct

    queries = len(reference)
    return {
        "queries": queries,
        "same_retrieved_profile_count": same_profile,
        "same_retrieved_profile_rate": same_profile / queries if queries else 0.0,
        "same_retrieved_tag_count": same_tag,
        "same_retrieved_tag_rate": same_tag / queries if queries else 0.0,
        improved_name: improved,
        harmed_name: harmed,
    }


def evaluate_model_pair(
    model_name: str,
    model: RoCRModel,
    test_records: Sequence[dict[str, Any]],
    *,
    batch_size: int,
    noise_seed: int,
) -> tuple[dict[str, list[dict[str, str]]], dict[str, Any]]:
    clean_name = f"{model_name}_clean"
    noisy_name = f"{model_name}_noisy"
    clean_records = retrieve_condition(
        model,
        test_records,
        condition_name=clean_name,
        profile_noisy=False,
        batch_size=batch_size,
    )

    # Reset immediately before every complete noisy condition. Query forwards
    # remain clean, while profile forwards select embedding_noisy explicitly.
    set_seed(noise_seed)
    noisy_records = retrieve_condition(
        model,
        test_records,
        condition_name=noisy_name,
        profile_noisy=True,
        batch_size=batch_size,
    )
    records = {
        clean_name: clean_records,
        noisy_name: noisy_records,
    }
    comparison = compare_conditions(
        clean_records,
        noisy_records,
        improved_name="noisy_improved_count",
        harmed_name="noisy_harmed_count",
    )
    return records, comparison


def main() -> None:
    args = parse_args()
    validate_args(args)
    device = torch.device(args.device)
    checkpoint_root = resolve_project_path(args.checkpoint_root)
    checkpoint_paths = checkpoint_paths_for_root(checkpoint_root)
    test_records = load_test_data(args.max_queries)

    condition_records: dict[str, list[dict[str, str]]] = {}
    noise_comparisons: dict[str, dict[str, Any]] = {}

    # build_rocr_model fixes both baseline conditions to the same seed-42
    # untrained SentenceTransformer + MLP initialization.
    baseline_model = build_rocr_model(
        "original",
        device,
        device_variation_sigma_override=args.device_variation_sigma,
        checkpoint_root=checkpoint_root,
    )
    noise_audits: dict[str, dict[str, Any]] = {
        "baseline": noise_configuration(
            baseline_model,
            args.device_variation_sigma,
        )
    }
    records, comparison = evaluate_model_pair(
        "baseline",
        baseline_model,
        test_records,
        batch_size=args.batch_size,
        noise_seed=args.seed,
    )
    condition_records.update(records)
    noise_comparisons["baseline_noisy_vs_clean"] = comparison
    del baseline_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for trained_name in ("cde", "cdi"):
        trained_model = build_rocr_model(
            trained_name,
            device,
            device_variation_sigma_override=args.device_variation_sigma,
            checkpoint_root=checkpoint_root,
        )
        noise_audits[trained_name] = noise_configuration(
            trained_model,
            args.device_variation_sigma,
        )
        records, comparison = evaluate_model_pair(
            trained_name,
            trained_model,
            test_records,
            batch_size=args.batch_size,
            noise_seed=args.seed,
        )
        condition_records.update(records)
        noise_comparisons[f"{trained_name}_noisy_vs_clean"] = comparison
        del trained_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    condition_reports = {
        name: {
            "profile_embedding_type": (
                "noisy" if name.endswith("_noisy") else "clean"
            ),
            "metrics": condition_metrics(records),
            "records": records,
        }
        for name, records in condition_records.items()
    }
    trained_clean_comparisons = {
        f"{trained_name}_clean_vs_baseline_clean": compare_conditions(
            condition_records["baseline_clean"],
            condition_records[f"{trained_name}_clean"],
            improved_name="trained_model_improved_count",
            harmed_name="trained_model_harmed_count",
        )
        for trained_name in ("cde", "cdi")
    }

    output = {
        "noise_seed": args.seed,
        "baseline_initialization_seed": BASELINE_INITIALIZATION_SEED,
        "device": str(device),
        "batch_size": args.batch_size,
        "max_queries": args.max_queries,
        "retrieval_query_format": "movie_description_only",
        "retrieval_score": "raw_inner_product",
        "device_name": "FeFET2",
        "device_variation_sigma_override": args.device_variation_sigma,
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
        "sentence_model": str(Path(DEFAULT_MODEL_PATH).relative_to(ROOT)),
        "checkpoints": {
            name: display_project_path(path)
            for name, path in checkpoint_paths.items()
        },
        "conditions": condition_reports,
        "noise_comparisons": noise_comparisons,
        "trained_clean_comparisons": trained_clean_comparisons,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_suffix = sigma_output_suffix(args.device_variation_sigma)
    output_suffix += output_tag_suffix(args.output_tag)
    output_path = (
        OUTPUT_DIR
        / f"rocr_retrieval_seed{args.seed}{output_suffix}.json"
    )
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    printed_summary = {
        "conditions": {
            name: report["metrics"]
            for name, report in condition_reports.items()
        },
        "noise_comparisons": noise_comparisons,
        "trained_clean_comparisons": trained_clean_comparisons,
        "output": str(output_path),
    }
    print(json.dumps(printed_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
