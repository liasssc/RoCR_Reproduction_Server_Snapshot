"""Controlled full-bank PCA/MLP and L2-normalization ablation for CDI V5.

This diagnostic freezes one V5 checkpoint and compares four 64-dimensional
paths without training:

1. current MLP output;
2. current MLP output followed by L2 normalization;
3. PCA fitted only on clean training-profile 384d embeddings;
4. the same PCA output followed by L2 normalization.

The checkpoint's own clean 384d ranking is the reference.  This isolates the
384d-to-64d projection from drift between the pretrained and V5 encoders.
The existing DeviceVariation implementation is intentionally left unchanged
so the first ablation changes only projection and normalization.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

from evaluate_dblp_cdi_v5_dual_semantic_fullbank import (
    EXPECTED_PROFILES,
    INITIALIZATION_SEED,
    apply_profile_noise,
    compare_rankings,
    cross_seed_ranking_summary,
    cross_seed_summary,
    display,
    distribution,
    effective_rank,
    encode_student_layers,
    evaluate_clean_noisy,
    load_manifest,
    load_records,
    load_v5_model,
    parse_checkpoint_specs,
    require_disjoint,
    resolve,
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
DEFAULT_OUTPUT = Path("outputs/cdi_v5_pca_ablation")
EPSILON = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare MLP/PCA 64d paths with and without L2 normalization."
    )
    parser.add_argument("--train_path", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test_path", type=Path, default=DEFAULT_TEST)
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="One label=checkpoint_root:epoch specification.",
    )
    parser.add_argument("--manifest_path", type=Path, default=None)
    parser.add_argument("--max_queries", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--query_batch_size", type=int, default=128)
    parser.add_argument(
        "--noise_seeds", type=int, nargs="+", default=[40, 41, 42, 43, 44]
    )
    parser.add_argument("--top_ks", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--device", default=None)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output_tag", default="main")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.max_queries <= 0:
        raise ValueError("max_queries must be positive.")
    if args.batch_size <= 0 or args.query_batch_size <= 0:
        raise ValueError("batch sizes must be positive.")
    if not args.noise_seeds or len(set(args.noise_seeds)) != len(args.noise_seeds):
        raise ValueError("noise_seeds must be non-empty and unique.")
    if not args.top_ks or any(k <= 0 for k in args.top_ks):
        raise ValueError("top_ks must contain positive values.")
    if len(set(args.top_ks)) != len(args.top_ks):
        raise ValueError("top_ks must be unique.")
    if not args.output_tag.replace("-", "").replace("_", "").isalnum():
        raise ValueError("output_tag contains unsafe characters.")


def l2_normalize(value: torch.Tensor) -> torch.Tensor:
    return F.normalize(value, p=2, dim=1, eps=EPSILON)


def fit_pca(profile384: torch.Tensor) -> tuple[PCA, PCAReshape]:
    if profile384.ndim != 2 or profile384.shape[1] != 384:
        raise ValueError("PCA fitting input must have shape (profiles, 384).")
    estimator = PCA(n_components=64, whiten=False, svd_solver="full")
    estimator.fit(profile384.numpy())
    module = PCAReshape.from_numpy(estimator.mean_, estimator.components_)
    module.eval()
    return estimator, module


@torch.inference_mode()
def transform_pca(module: PCAReshape, value: torch.Tensor, batch_size: int) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    for start in range(0, value.shape[0], batch_size):
        chunks.append(module(value[start : start + batch_size]).cpu())
    result = torch.cat(chunks)
    if not bool(torch.isfinite(result).all()):
        raise RuntimeError("PCA produced non-finite values.")
    return result


def output_paths(
    args: argparse.Namespace, label: str, epoch: int, query_count: int
) -> tuple[Path, Path]:
    stem = (
        f"dblp_cdi_v5_pca_ablation_{label}_epoch{epoch}_q{query_count}_"
        f"sigma0p1_{args.output_tag}"
    )
    root = resolve(args.output_dir)
    return root / f"{stem}.json", root / f"{stem}_pca64.npz"


def save_pca_artifact(
    path: Path, estimator: PCA, train_sha256: str, checkpoint_sha256: str
) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite PCA artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        mean=estimator.mean_,
        components=estimator.components_,
        explained_variance=estimator.explained_variance_,
        explained_variance_ratio=estimator.explained_variance_ratio_,
        singular_values=estimator.singular_values_,
        n_samples_seen=np.asarray([estimator.n_samples_], dtype=np.int64),
        train_sha256=np.asarray([train_sha256]),
        checkpoint_sha256=np.asarray([checkpoint_sha256]),
    )


def main() -> None:
    args = parse_args()
    validate_args(args)
    train_path = resolve(args.train_path)
    test_path = resolve(args.test_path)
    train = load_records(train_path, "train")
    test = load_records(test_path, "test")
    if len(train) != EXPECTED_PROFILES:
        raise ValueError(
            f"Formal comparison requires exactly {EXPECTED_PROFILES} profiles."
        )
    require_disjoint(train, test)

    test_sha = sha256_file(test_path)
    manifest: dict[str, Any] | None = None
    if args.manifest_path is None:
        positions = list(range(len(test)))
    else:
        positions, manifest = load_manifest(
            resolve(args.manifest_path), test, test_sha
        )
    positions = positions[: args.max_queries]
    if not positions or max(args.top_ks) > len(train):
        raise ValueError("No queries or insufficient profiles.")

    specs = parse_checkpoint_specs([args.checkpoint])
    spec = specs[0]
    label = spec["label"]
    queries = [test[position] for position in positions]
    query_text = [record["abstract"] for record in queries]
    profile_text = [record["abstract"] for record in train]
    query_ids = [record["source_index"] for record in queries]
    profile_ids = [record["source_index"] for record in train]
    output_json, output_pca = output_paths(
        args, label, spec["epoch"], len(queries)
    )
    if output_json.exists():
        raise FileExistsError(f"Refusing to overwrite result: {output_json}")
    if output_pca.exists():
        raise FileExistsError(
            f"Refusing to overwrite PCA artifact: {output_pca}"
        )

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    set_seed(INITIALIZATION_SEED)
    model, config = load_v5_model(spec, device)
    checkpoint_sha = sha256_file(spec["path"])

    print("Encoding the frozen V5 checkpoint's clean 384d and MLP 64d vectors...")
    reference_query384, mlp_query_raw = encode_student_layers(
        model, query_text, args.batch_size
    )
    reference_profile384, mlp_profile_raw = encode_student_layers(
        model, profile_text, args.batch_size
    )

    print("Fitting non-whitened PCA(384 -> 64) on clean training profiles only...")
    estimator, pca_module = fit_pca(reference_profile384)
    pca_query_raw = transform_pca(pca_module, reference_query384, args.batch_size)
    pca_profile_raw = transform_pca(pca_module, reference_profile384, args.batch_size)

    variants = {
        "mlp_raw": (mlp_query_raw, mlp_profile_raw),
        "mlp_l2": (l2_normalize(mlp_query_raw), l2_normalize(mlp_profile_raw)),
        "pca_raw": (pca_query_raw, pca_profile_raw),
        "pca_l2": (l2_normalize(pca_query_raw), l2_normalize(pca_profile_raw)),
    }

    results: dict[str, Any] = {}
    for name, (query64, profile64) in variants.items():
        print(f"Evaluating {name}...")
        clean_ranking = compare_rankings(
            reference_query384,
            reference_profile384,
            query64,
            profile64,
            args.query_batch_size,
            args.top_ks,
            query_ids,
            profile_ids,
        )
        per_seed: dict[str, Any] = {}
        for noise_seed in args.noise_seeds:
            noisy_profile64 = apply_profile_noise(
                model, profile64, args.batch_size, noise_seed
            )
            clean_noisy = evaluate_clean_noisy(
                query64,
                profile64,
                noisy_profile64,
                args.query_batch_size,
                args.top_ks,
                query_ids,
                profile_ids,
            )
            reference_noisy = compare_rankings(
                reference_query384,
                reference_profile384,
                query64,
                noisy_profile64,
                args.query_batch_size,
                args.top_ks,
                query_ids,
                profile_ids,
            )
            per_seed[str(noise_seed)] = {
                "student64_clean_vs_noisy": clean_noisy,
                "encoder384_vs_student64_noisy": reference_noisy,
            }

        clean_noisy_by_seed = {
            seed: value["student64_clean_vs_noisy"]
            for seed, value in per_seed.items()
        }
        reference_noisy_by_seed = {
            seed: value["encoder384_vs_student64_noisy"]
            for seed, value in per_seed.items()
        }
        results[name] = {
            "encoder384_vs_student64_clean": clean_ranking,
            "noise_seed_results": per_seed,
            "clean_noisy_cross_seed_summary": cross_seed_summary(
                clean_noisy_by_seed
            ),
            "encoder384_student64_noisy_cross_seed_summary": (
                cross_seed_ranking_summary(reference_noisy_by_seed)
            ),
            "effective_rank": effective_rank(profile64),
            "query_norm": distribution(torch.linalg.vector_norm(query64, dim=1)),
            "profile_norm": distribution(
                torch.linalg.vector_norm(profile64, dim=1)
            ),
        }

    train_sha = sha256_file(train_path)
    save_pca_artifact(output_pca, estimator, train_sha, checkpoint_sha)
    payload = {
        "evaluation": "dblp_cdi_v5_pca_mlp_l2_ablation",
        "diagnostic_only": True,
        "training_performed": False,
        "controlled_variables": {
            "encoder": "frozen V5 checkpoint sentence encoder",
            "reference_ranking": "same checkpoint clean 384d raw inner product",
            "pca_fit_split": "clean training profiles only",
            "pca_whiten": False,
            "query_noise": "none",
            "profile_noise": "existing DeviceVariation unchanged",
        },
        "arguments": {
            key: display(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "checkpoint": {
            "label": label,
            "path": display(spec["path"]),
            "sha256": checkpoint_sha,
            "epoch": spec["epoch"],
            "config": config,
        },
        "data": {
            "train_path": display(train_path),
            "train_sha256": train_sha,
            "test_path": display(test_path),
            "test_sha256": test_sha,
            "profiles": len(train),
            "queries": len(queries),
            "query_positions": positions,
            "query_source_indices": query_ids,
            "profile_source_indices": profile_ids,
            "manifest": manifest,
        },
        "pca": {
            "artifact": display(output_pca),
            "artifact_sha256": sha256_file(output_pca),
            "n_components": int(estimator.n_components_),
            "whiten": bool(estimator.whiten),
            "svd_solver": estimator.svd_solver,
            "explained_variance_ratio_sum": float(
                estimator.explained_variance_ratio_.sum()
            ),
        },
        "reference384_effective_rank": effective_rank(reference_profile384),
        "variants": results,
    }
    write_exclusive(output_json, payload)
    print(f"Saved PCA artifact: {output_pca}")
    print(f"Saved PCA ablation: {output_json}")
    for name, result in results.items():
        clean = result["encoder384_vs_student64_clean"]
        stable = result["clean_noisy_cross_seed_summary"][
            "student64_clean_noisy_top1_agreement"
        ]["mean"]
        print(
            f"{name}: clean Top-1={clean['top1_agreement']:.6f}, "
            f"Pearson={clean['raw_score_pearson_mean']:.6f}, "
            f"Spearman={clean['raw_score_spearman_mean']:.6f}, "
            f"clean/noisy Top-1={stable:.6f}"
        )

    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
