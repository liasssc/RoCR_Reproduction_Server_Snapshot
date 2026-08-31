"""Full-bank DBLP RAG for frozen V5 encoder + PCA64 + L2 normalization.

The script evaluates two retrieval paths with one shared PCA artifact:

* PCA64-L2 clean profiles;
* PCA64-L2 profiles after the existing DeviceVariation implementation.

PCA is never fitted here.  The artifact must have been fitted only on clean
training-profile embeddings by ``evaluate_dblp_cdi_v5_pca_ablation.py``.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from evaluate_dblp_cdi_v5_dual_semantic_fullbank import apply_profile_noise
from evaluate_dblp_joint_cdi_encoder384_rag import (
    EXPECTED_FULL_PROFILE_COUNT,
    aggregate_results,
    build_rag_prompt,
    context_audit,
    display,
    encode_joint_encoder,
    generate_predictions,
    load_joint_model,
    load_llm,
    load_records,
    overlap_count,
    require_context_fits,
    resolve,
    rouge_scorer,
    rouge_triplet,
    select_queries,
    set_seed,
    sha256_file,
    write_exclusive,
)
from models.pca_reshape import PCAReshape


DEFAULT_TRAIN = Path(
    "data/profile_candidate/dblp_cdi_abstract_only_train_eval_unique.json"
)
DEFAULT_TEST = Path(
    "data/profile_candidate/dblp_cdi_abstract_only_test_eval_unique.json"
)
DEFAULT_OUTPUT = Path("outputs/rag")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate clean/noisy PCA64-L2 RAG for CDI V5."
    )
    parser.add_argument("--llm_path", type=Path, required=True)
    parser.add_argument("--train_path", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test_path", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--joint_checkpoint_root", type=Path, required=True)
    parser.add_argument("--checkpoint_epoch", type=int, default=3)
    parser.add_argument("--pca_artifact", type=Path, required=True)
    parser.add_argument("--baseline_encoder384_result", type=Path, required=True)
    parser.add_argument("--manifest_path", type=Path, default=None)
    parser.add_argument("--max_queries", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--retrieval_batch_size", type=int, default=128)
    parser.add_argument("--query_batch_size", type=int, default=128)
    parser.add_argument("--noise_seed", type=int, default=42)
    parser.add_argument("--generation_seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output_tag", default="main")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    for name in (
        "checkpoint_epoch",
        "max_queries",
        "batch_size",
        "retrieval_batch_size",
        "query_batch_size",
        "max_new_tokens",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.output_tag):
        raise ValueError("output_tag contains unsafe characters.")


def scalar_text(value: np.ndarray, name: str) -> str:
    if value.size != 1:
        raise ValueError(f"PCA artifact {name} must contain one value.")
    return str(value.reshape(-1)[0])


def load_pca_artifact(
    path: Path,
    train_sha256: str,
    checkpoint_sha256: str,
) -> tuple[PCAReshape, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"PCA artifact not found: {path}")
    with np.load(path, allow_pickle=False) as payload:
        required = {
            "mean",
            "components",
            "explained_variance_ratio",
            "n_samples_seen",
            "train_sha256",
            "checkpoint_sha256",
        }
        if not required.issubset(payload.files):
            raise ValueError("PCA artifact is missing required fields.")
        mean = np.asarray(payload["mean"])
        components = np.asarray(payload["components"])
        explained = np.asarray(payload["explained_variance_ratio"])
        n_samples = int(np.asarray(payload["n_samples_seen"]).reshape(-1)[0])
        artifact_train_sha = scalar_text(payload["train_sha256"], "train_sha256")
        artifact_checkpoint_sha = scalar_text(
            payload["checkpoint_sha256"], "checkpoint_sha256"
        )

    if mean.shape != (384,) or components.shape != (64, 384):
        raise ValueError("PCA artifact must contain mean(384) and components(64,384).")
    if explained.shape != (64,):
        raise ValueError("PCA explained_variance_ratio must have shape (64,).")
    if n_samples != EXPECTED_FULL_PROFILE_COUNT:
        raise ValueError("PCA was not fitted on the complete training profile bank.")
    if artifact_train_sha != train_sha256:
        raise ValueError("PCA training-data SHA-256 does not match current data.")
    if artifact_checkpoint_sha != checkpoint_sha256:
        raise ValueError("PCA checkpoint SHA-256 does not match current checkpoint.")
    if not np.isfinite(mean).all() or not np.isfinite(components).all():
        raise ValueError("PCA artifact contains non-finite parameters.")

    module = PCAReshape.from_numpy(mean, components)
    module.eval()
    audit = {
        "path": display(path),
        "sha256": sha256_file(path),
        "mean_shape": list(mean.shape),
        "components_shape": list(components.shape),
        "n_samples_seen": n_samples,
        "explained_variance_ratio_sum": float(explained.sum()),
        "whiten": False,
        "fit_split": "clean training profiles only",
    }
    return module, audit


@torch.inference_mode()
def project_l2(module: PCAReshape, value: Tensor, batch_size: int) -> Tensor:
    module.to(value.device)
    chunks: list[Tensor] = []
    for start in range(0, value.shape[0], batch_size):
        projected = module(value[start : start + batch_size])
        projected = F.normalize(projected, p=2, dim=1, eps=1e-12)
        if not bool(torch.isfinite(projected).all()):
            raise RuntimeError("PCA-L2 produced non-finite values.")
        chunks.append(projected.cpu())
    return torch.cat(chunks)


def mips_top1(query: Tensor, profile: Tensor, batch_size: int) -> tuple[list[int], list[float]]:
    if query.ndim != 2 or profile.ndim != 2 or query.shape[1] != profile.shape[1]:
        raise ValueError("MIPS query/profile dimensions are incompatible.")
    if query.shape[1] != 64:
        raise ValueError("PCA RAG requires 64-dimensional embeddings.")
    indices: list[int] = []
    values: list[float] = []
    profile_t = profile.T
    for start in range(0, query.shape[0], batch_size):
        scores = query[start : start + batch_size] @ profile_t
        if not bool(torch.isfinite(scores).all()):
            raise RuntimeError("MIPS scores contain non-finite values.")
        top = torch.topk(scores, k=1, dim=1)
        indices.extend(int(value) for value in top.indices[:, 0])
        values.extend(float(value) for value in top.values[:, 0])
    return indices, values


def build_results(
    queries: Sequence[dict[str, Any]],
    profiles: Sequence[dict[str, Any]],
    indices: Sequence[int],
    scores: Sequence[float],
    prompts: Sequence[str],
    raw_outputs: Sequence[str],
    predictions: Sequence[str],
    scorer: Any,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for query, index, score, prompt, raw_output, prediction in zip(
        queries, indices, scores, prompts, raw_outputs, predictions
    ):
        profile = profiles[index]
        results.append(
            {
                "query_position": query["position"],
                "query_source_index": query["source_index"],
                "query_abstract": query["abstract"],
                "gold_title": query["title"],
                "retrieved_profile_index": index,
                "retrieved_profile_source_index": profile["source_index"],
                "retrieved_abstract": profile["abstract"],
                "retrieved_title": profile["title"],
                "retrieval_score": score,
                "prompt": prompt,
                "raw_output": raw_output,
                "prediction": prediction,
                **rouge_triplet(
                    scorer, prediction, query["title"], profile["title"]
                ),
            }
        )
    if len(results) != len(queries):
        raise RuntimeError("RAG result count does not match query count.")
    return results


def load_encoder384_baseline(
    path: Path,
    train_sha256: str,
    test_sha256: str,
    profile_count: int,
    queries: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Encoder384 baseline not found: {path}")
    with path.open(encoding="utf-8") as stream:
        baseline = json.load(stream)
    if baseline.get("experiment") != "dblp_joint_cdi_trained_encoder384_rag":
        raise ValueError("Baseline is not the V5 trained-encoder384 RAG result.")
    if baseline.get("checkpoint_epoch") != 3:
        raise ValueError("Baseline must use V5 checkpoint epoch 3.")
    if baseline.get("train_sha256") != train_sha256 or baseline.get("test_sha256") != test_sha256:
        raise ValueError("Baseline data SHA-256 differs from current data.")
    if baseline.get("train_profiles") != profile_count or baseline.get("full_profile_bank") is not True:
        raise ValueError("Baseline profile bank is incompatible.")
    rows = baseline.get("results")
    if not isinstance(rows, list) or len(rows) < len(queries):
        raise ValueError("Baseline contains insufficient query results.")
    selected = rows[: len(queries)]
    for query, row in zip(queries, selected):
        if (
            row.get("query_position") != query["position"]
            or row.get("query_source_index") != query["source_index"]
        ):
            raise ValueError("Baseline query identity/order differs.")
    return baseline, selected


def compare_mode(
    baseline_rows: Sequence[dict[str, Any]],
    mode_rows: Sequence[dict[str, Any]],
    baseline_metrics: dict[str, Any],
    mode_metrics: dict[str, Any],
) -> dict[str, Any]:
    same = sum(
        old["retrieved_profile_source_index"]
        == new["retrieved_profile_source_index"]
        for old, new in zip(baseline_rows, mode_rows)
    )
    keys = (
        "prediction_gold_rouge1",
        "prediction_gold_rougeL",
        "retrieved_gold_rouge1",
        "retrieved_gold_rougeL",
    )
    return {
        "encoder384_same_top1_count": same,
        "encoder384_same_top1_rate": same / len(mode_rows),
        "changed_top1_count": len(mode_rows) - same,
        "delta_vs_encoder384": {
            key: mode_metrics[key] - baseline_metrics[key] for key in keys
        },
    }


def mode_payload(
    name: str,
    queries: Sequence[dict[str, Any]],
    profiles: Sequence[dict[str, Any]],
    indices: Sequence[int],
    scores: Sequence[float],
    tokenizer: Any,
    llm: Any,
    scorer: Any,
    args: argparse.Namespace,
    device: torch.device,
    baseline_rows: Sequence[dict[str, Any]],
    baseline_metrics: dict[str, Any],
) -> dict[str, Any]:
    prompts = [
        build_rag_prompt(query["abstract"], profiles[index])
        for query, index in zip(queries, indices)
    ]
    prompt_audit = context_audit(prompts, tokenizer, llm, args.max_new_tokens)
    require_context_fits(prompt_audit)
    set_seed(args.generation_seed)
    raw_outputs, predictions = generate_predictions(
        prompts,
        tokenizer,
        llm,
        args.batch_size,
        args.max_new_tokens,
        device,
    )
    rows = build_results(
        queries,
        profiles,
        indices,
        scores,
        prompts,
        raw_outputs,
        predictions,
        scorer,
    )
    metrics = aggregate_results(rows)
    return {
        "name": name,
        "aggregate_metrics": metrics,
        "prompt_context_audit": prompt_audit,
        "comparison_to_encoder384": compare_mode(
            baseline_rows, rows, baseline_metrics, metrics
        ),
        "results": rows,
    }


def main() -> None:
    args = parse_args()
    validate_args(args)
    if rouge_scorer is None:
        raise RuntimeError("Missing dependency 'rouge_score'.")

    train_path = resolve(args.train_path)
    test_path = resolve(args.test_path)
    checkpoint_root = resolve(args.joint_checkpoint_root)
    pca_path = resolve(args.pca_artifact)
    baseline_path = resolve(args.baseline_encoder384_result)
    llm_path = resolve(args.llm_path)
    manifest_path = resolve(args.manifest_path) if args.manifest_path else None
    output_dir = resolve(args.output_dir)
    if not llm_path.is_dir():
        raise FileNotFoundError(f"Local LLM not found: {llm_path}")

    train = load_records(train_path, "train")
    test = load_records(test_path, "test")
    if len(train) != EXPECTED_FULL_PROFILE_COUNT:
        raise ValueError("PCA RAG requires the complete 35,937-profile bank.")
    if overlap_count(train, test):
        raise RuntimeError("Normalized train/test abstract overlap detected.")
    train_sha = sha256_file(train_path)
    test_sha = sha256_file(test_path)
    queries, manifest = select_queries(
        test, manifest_path, test_sha, args.max_queries
    )
    destination = output_dir / (
        f"dblp_cdi_v5_pca_l2_rag_epoch{args.checkpoint_epoch}_"
        f"q{len(queries)}_noise{args.noise_seed}_{args.output_tag}.json"
    )
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite: {destination}")

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, checkpoint_path, config, encoder_audit = load_joint_model(
        checkpoint_root, args.checkpoint_epoch, device
    )
    checkpoint_sha = sha256_file(checkpoint_path)
    pca, pca_audit = load_pca_artifact(
        pca_path, train_sha, checkpoint_sha
    )

    query384 = encode_joint_encoder(
        model,
        [record["abstract"] for record in queries],
        args.retrieval_batch_size,
        "V5 PCA queries",
    )
    profile384 = encode_joint_encoder(
        model,
        [record["abstract"] for record in train],
        args.retrieval_batch_size,
        "V5 PCA profiles",
    )
    query64 = project_l2(pca, query384, args.retrieval_batch_size)
    profile64_clean = project_l2(pca, profile384, args.retrieval_batch_size)
    profile64_noisy = apply_profile_noise(
        model, profile64_clean, args.retrieval_batch_size, args.noise_seed
    )

    clean_indices, clean_scores = mips_top1(
        query64, profile64_clean, args.query_batch_size
    )
    noisy_indices, noisy_scores = mips_top1(
        query64, profile64_noisy, args.query_batch_size
    )
    clean_noisy_same = sum(
        clean == noisy for clean, noisy in zip(clean_indices, noisy_indices)
    )

    baseline, baseline_rows = load_encoder384_baseline(
        baseline_path, train_sha, test_sha, len(train), queries
    )
    # Re-aggregate the selected prefix so a q20 smoke run is compared with
    # exactly the same 20 baseline queries rather than the baseline's q100
    # aggregate.
    baseline_metrics = aggregate_results(baseline_rows)

    model.to("cpu")
    del model, query384, profile384
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tokenizer, llm = load_llm(llm_path, device)
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rougeL"], use_stemmer=True
    )
    clean = mode_payload(
        "pca64_l2_clean",
        queries,
        train,
        clean_indices,
        clean_scores,
        tokenizer,
        llm,
        scorer,
        args,
        device,
        baseline_rows,
        baseline_metrics,
    )
    noisy = mode_payload(
        f"pca64_l2_noisy_seed{args.noise_seed}",
        queries,
        train,
        noisy_indices,
        noisy_scores,
        tokenizer,
        llm,
        scorer,
        args,
        device,
        baseline_rows,
        baseline_metrics,
    )

    clean_ids = [train[index]["source_index"] for index in clean_indices]
    noisy_ids = [train[index]["source_index"] for index in noisy_indices]
    clean_counter = Counter(clean_ids)
    noisy_counter = Counter(noisy_ids)
    payload = {
        "experiment": "dblp_cdi_v5_pca64_l2_clean_noisy_rag",
        "diagnostic_only": True,
        "training_performed": False,
        "checkpoint_path": display(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_epoch": args.checkpoint_epoch,
        "training_config_audit": config,
        "encoder_sha256_audit": encoder_audit,
        "pca_artifact": pca_audit,
        "train_path": display(train_path),
        "train_sha256": train_sha,
        "test_path": display(test_path),
        "test_sha256": test_sha,
        "manifest_path": display(manifest_path),
        "manifest": manifest,
        "baseline_encoder384_result": display(baseline_path),
        "baseline_encoder384_result_sha256": sha256_file(baseline_path),
        "full_profile_bank": True,
        "train_profiles": len(train),
        "evaluated_queries": len(queries),
        "retrieval_dimension": 64,
        "retrieval_score": "raw_inner_product_after_pca_l2",
        "query_noise": False,
        "profile_noise_seed": args.noise_seed,
        "existing_device_variation_unchanged": True,
        "clean_noisy_same_top1_count": clean_noisy_same,
        "clean_noisy_same_top1_rate": clean_noisy_same / len(queries),
        "unique_clean_top1_profiles": len(clean_counter),
        "unique_noisy_top1_profiles": len(noisy_counter),
        "max_clean_top1_frequency": max(clean_counter.values()),
        "max_noisy_top1_frequency": max(noisy_counter.values()),
        "generation": {
            "llm_path": display(llm_path),
            "seed": args.generation_seed,
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
            "chat_template": True,
        },
        "encoder384_baseline_metrics": baseline_metrics,
        "modes": {
            "pca64_l2_clean": clean,
            "pca64_l2_noisy": noisy,
        },
        "metric_definition": {
            "clean": "V5 encoder -> fitted PCA64 -> L2; no profile noise.",
            "noisy": "Same PCA64-L2 profiles through existing DeviceVariation.",
            "baseline": "Same V5 epoch-3 encoder384 full-bank RAG result.",
        },
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_exclusive(destination, payload)
    del llm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Queries/Profiles: {len(queries)}/{len(train)}")
    print(
        f"PCA-L2 clean/noisy same Top-1: {clean_noisy_same}/{len(queries)}"
    )
    for name, mode in payload["modes"].items():
        metrics = mode["aggregate_metrics"]
        comparison = mode["comparison_to_encoder384"]
        print(
            f"{name}: encoder384 same Top-1="
            f"{comparison['encoder384_same_top1_rate']:.6f}, "
            f"prediction->gold R1/L="
            f"{metrics['prediction_gold_rouge1']:.6f}/"
            f"{metrics['prediction_gold_rougeL']:.6f}, "
            f"retrieved->gold R1/L="
            f"{metrics['retrieved_gold_rouge1']:.6f}/"
            f"{metrics['retrieved_gold_rougeL']:.6f}"
        )
    print(f"Output: {destination}")


if __name__ == "__main__":
    main()
