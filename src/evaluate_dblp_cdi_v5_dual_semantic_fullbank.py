"""Layered full-bank DBLP evaluation for joint CDI V5 dual-semantic models.

This evaluator separates teacher/student semantic agreement from 64d
clean/noisy DeviceVariation stability.  Retrieval is always unnormalized raw
inner-product MIPS over the complete 35,937-document profile bank.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from tqdm import tqdm

from models.rocr_model import DEFAULT_MODEL_PATH, RoCRModel


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN = Path("data/profile_candidate/dblp_cdi_abstract_only_train_eval_unique.json")
DEFAULT_TEST = Path("data/profile_candidate/dblp_cdi_abstract_only_test_eval_unique.json")
DEFAULT_OUTPUT = Path("outputs/cdi_v5_dual_semantic_fullbank")
EXPECTED_PROFILES = 35937
GLOBAL_SIGMA = 0.1
INITIALIZATION_SEED = 42
EPSILON = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CDI V5 dual-semantic checkpoints on full DBLP bank.")
    parser.add_argument("--train_path", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test_path", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--checkpoint", action="append", required=True, help="label=checkpoint_root:epoch")
    parser.add_argument("--manifest_path", type=Path, default=None)
    parser.add_argument("--max_queries", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--query_batch_size", type=int, default=128)
    parser.add_argument("--noise_seeds", type=int, nargs="+", default=[40, 41, 42, 43, 44])
    parser.add_argument("--device", default=None)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output_tag", default="default")
    parser.add_argument("--top_ks", type=int, nargs="+", default=[1, 5, 10])
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0 or args.query_batch_size <= 0:
        raise ValueError("batch sizes must be positive.")
    if args.max_queries is not None and args.max_queries <= 0:
        raise ValueError("max_queries must be positive when supplied.")
    if not args.noise_seeds or len(set(args.noise_seeds)) != len(args.noise_seeds):
        raise ValueError("noise_seeds must be non-empty and unique.")
    if not args.top_ks or any(k <= 0 for k in args.top_ks) or len(set(args.top_ks)) != len(args.top_ks):
        raise ValueError("top_ks must be positive and unique.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.output_tag):
        raise ValueError("output_tag contains unsafe characters.")


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def display(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_records(path: Path, split: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"{split} data not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list) or not records:
        raise TypeError(f"{split} root must be a non-empty JSON array.")
    seen: set[int] = set()
    for position, record in enumerate(records):
        if not isinstance(record, dict) or not {"source_index", "title", "abstract", "content"}.issubset(record):
            raise ValueError(f"Invalid {split} schema at {position}.")
        source_index = record["source_index"]
        if not isinstance(source_index, int) or source_index in seen:
            raise ValueError(f"Invalid/duplicate {split} source_index at {position}.")
        if any(not isinstance(record[key], str) or not record[key].strip() for key in ("title", "abstract", "content")):
            raise ValueError(f"Empty {split} text at {position}.")
        if record["content"] != record["abstract"]:
            raise ValueError(f"{split} content must equal abstract at {position}.")
        seen.add(source_index)
    return records


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def require_disjoint(train: Sequence[dict[str, Any]], test: Sequence[dict[str, Any]]) -> None:
    train_text = {normalized(record["abstract"]) for record in train}
    overlaps = [record["source_index"] for record in test if normalized(record["abstract"]) in train_text]
    if overlaps:
        raise RuntimeError(f"Normalized train/test overlap detected: {overlaps[:10]}")


def load_manifest(path: Path, test: Sequence[dict[str, Any]], test_sha: str) -> tuple[list[int], dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("records"), list):
        raise ValueError("Manifest must contain records.")
    if manifest.get("input_sha256") != test_sha:
        raise ValueError("Manifest SHA does not match test data.")
    positions: list[int] = []
    for item in manifest["records"]:
        if not isinstance(item, dict) or set(item) != {"index", "source_index"}:
            raise ValueError("Invalid manifest record.")
        index = item["index"]
        if not isinstance(index, int) or not 0 <= index < len(test) or test[index]["source_index"] != item["source_index"]:
            raise ValueError("Manifest index/source_index mismatch.")
        positions.append(index)
    if len(set(positions)) != len(positions):
        raise ValueError("Manifest positions must be unique.")
    return positions, manifest


def parse_checkpoint_specs(values: Sequence[str]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for value in values:
        if "=" not in value or ":" not in value:
            raise ValueError("checkpoint must use label=checkpoint_root:epoch.")
        label, location = value.split("=", 1); root_text, epoch_text = location.rsplit(":", 1)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", label):
            raise ValueError(f"Unsafe checkpoint label: {label}")
        epoch = int(epoch_text)
        if epoch <= 0:
            raise ValueError("checkpoint epoch must be positive.")
        root = resolve(Path(root_text))
        specs.append({"label": label, "root": root, "epoch": epoch, "path": root / "cdi" / f"epoch_{epoch}.pt"})
    if len({spec["label"] for spec in specs}) != len(specs):
        raise ValueError("checkpoint labels must be unique.")
    return specs


def audit_v5_config(config: Any, label: str) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise TypeError(f"{label} checkpoint config must be an object.")
    expected = {
        "mode": "cdi", "training_variant": "joint_cdi_dual_semantic_v5",
        "sentence_encoder_frozen": False, "teacher_sentence_encoder_frozen": True,
        "embedding_dim": 64, "precision": "int8", "device_name": "FeFET2",
        "anchor_dropout": 0.0, "positive_dropout": 0.1, "negative_dropout": 0.9,
        "semantic384_distillation": True, "semantic64_distillation": True,
        "retrieval_score": "raw_inner_product", "retrieval_normalization": False,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"{label} config {key} must be {value!r}.")
    sigma = config.get("global_sigma", config.get("device_variation_sigma"))
    if not isinstance(sigma, (int, float)) or float(sigma) != GLOBAL_SIGMA:
        raise ValueError(f"{label} must use global sigma=0.1.")
    for key in ("lambda_sem384", "lambda_sem64"):
        if not isinstance(config.get(key), (int, float)) or config[key] < 0:
            raise ValueError(f"{label} {key} must be non-negative.")
    data_path = config.get("data_path") or config.get("dataset_path")
    if not isinstance(data_path, str) or not data_path.endswith("cdi_dblp_abstract_only_triplets_train.json"):
        raise ValueError(f"{label} training data is not abstract-only CDI.")
    return dict(config)


def load_v5_model(spec: dict[str, Any], device: torch.device) -> tuple[RoCRModel, dict[str, Any]]:
    path = spec["path"]
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or checkpoint.get("epoch") != spec["epoch"]:
        raise ValueError(f"Invalid checkpoint epoch for {spec['label']}.")
    config = audit_v5_config(checkpoint.get("config"), spec["label"])
    set_seed(INITIALIZATION_SEED)
    model = RoCRModel(DEFAULT_MODEL_PATH, 64, "int8", "FeFET2", GLOBAL_SIGMA, device)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise TypeError("Checkpoint has no model_state_dict.")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, config


def check_finite(name: str, tensor: Tensor) -> None:
    if not bool(torch.isfinite(tensor).all()):
        raise RuntimeError(f"Non-finite tensor: {name}.")


@torch.inference_mode()
def encode_teacher(model: RoCRModel, texts: Sequence[str], batch_size: int) -> Tensor:
    chunks: list[Tensor] = []
    for start in tqdm(range(0, len(texts), batch_size), desc="Teacher 384d"):
        value = model.encode_texts(texts[start:start + batch_size], dropout_rate=0.0)
        check_finite("teacher384", value); chunks.append(value.cpu())
    return torch.cat(chunks)


@torch.inference_mode()
def encode_student_layers(model: RoCRModel, texts: Sequence[str], batch_size: int) -> tuple[Tensor, Tensor]:
    x384: list[Tensor] = []; z64: list[Tensor] = []
    for start in tqdm(range(0, len(texts), batch_size), desc="Student 384d/64d"):
        x = model.encode_texts(texts[start:start + batch_size], dropout_rate=0.0)
        z = model.reshape_module(x)
        check_finite("student384", x); check_finite("student64", z)
        x384.append(x.cpu()); z64.append(z.cpu())
    return torch.cat(x384), torch.cat(z64)


@torch.inference_mode()
def apply_profile_noise(model: RoCRModel, clean: Tensor, batch_size: int, seed: int) -> Tensor:
    set_seed(seed); chunks: list[Tensor] = []
    for start in range(0, clean.shape[0], batch_size):
        value = model.device_variation(clean[start:start + batch_size].to(model.current_device))
        check_finite("student64 noisy profile", value); chunks.append(value.cpu())
    return torch.cat(chunks)


def topk_overlap(left: Tensor, right: Tensor, k: int) -> Tensor:
    return (left[:, :k].unsqueeze(2) == right[:, :k].unsqueeze(1)).any(2).sum(1).double() / k


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort"); sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64); start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0; start = end
    return ranks


def pearson(left: np.ndarray, right: np.ndarray) -> float:
    left = left - left.mean(); right = right - right.mean()
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return 0.0 if denominator == 0 else float(np.dot(left, right) / denominator)


def compare_rankings(
    query_a: Tensor, profile_a: Tensor, query_b: Tensor, profile_b: Tensor,
    batch_size: int, top_ks: Sequence[int], query_ids: Sequence[int], profile_ids: Sequence[int],
) -> dict[str, Any]:
    maximum = max(top_ks); overlap_sums = {k: 0.0 for k in top_ks}
    pearsons: list[float] = []; spearmans: list[float] = []; rows: list[dict[str, Any]] = []
    for start in range(0, query_a.shape[0], batch_size):
        scores_a = query_a[start:start + batch_size] @ profile_a.T
        scores_b = query_b[start:start + batch_size] @ profile_b.T
        check_finite("ranking A", scores_a); check_finite("ranking B", scores_b)
        top_a = torch.topk(scores_a, maximum, dim=1).indices
        top_b = torch.topk(scores_b, maximum, dim=1).indices
        for k in top_ks:
            overlap_sums[k] += float(topk_overlap(top_a, top_b, k).sum())
        for offset in range(scores_a.shape[0]):
            left = scores_a[offset].double().numpy(); right = scores_b[offset].double().numpy()
            pearsons.append(pearson(left, right)); spearmans.append(pearson(average_ranks(left), average_ranks(right)))
            rows.append({
                "query_source_index": query_ids[start + offset],
                "reference_top1_profile_source_index": profile_ids[int(top_a[offset, 0])],
                "comparison_top1_profile_source_index": profile_ids[int(top_b[offset, 0])],
            })
    count = query_a.shape[0]
    result: dict[str, Any] = {
        "raw_score_pearson_mean": float(np.mean(pearsons)),
        "raw_score_spearman_mean": float(np.mean(spearmans)), "query_top1_mapping": rows,
    }
    for k in top_ks:
        result["top1_agreement" if k == 1 else f"top{k}_overlap"] = overlap_sums[k] / count
    return result


def distribution(values: Tensor) -> dict[str, float]:
    values = values.detach().double().cpu()
    return {
        "min": float(values.min()), "mean": float(values.mean()), "std": float(values.std(unbiased=False)),
        "p05": float(torch.quantile(values, 0.05)), "median": float(values.median()),
        "p95": float(torch.quantile(values, 0.95)), "max": float(values.max()),
    }


def effective_rank(vectors: Tensor) -> float:
    centered = vectors.double() - vectors.double().mean(0, keepdim=True)
    values = torch.linalg.svdvals(centered).square()
    if float(values.sum()) == 0:
        return 0.0
    probability = values / values.sum(); positive = probability[probability > 0]
    return float(torch.exp(-(positive * torch.log(positive)).sum()))


def evaluate_clean_noisy(
    query: Tensor, clean: Tensor, noisy: Tensor, batch_size: int, top_ks: Sequence[int],
    query_ids: Sequence[int], profile_ids: Sequence[int],
) -> dict[str, Any]:
    maximum = max(top_ks); overlaps = {k: 0.0 for k in top_ks}; matched = 0
    clean_margin = noisy_margin = reference_change = 0.0
    clean_ids: list[int] = []; noisy_ids: list[int] = []; rows: list[dict[str, Any]] = []
    for start in range(0, query.shape[0], batch_size):
        q = query[start:start + batch_size]
        clean_scores = q @ clean.T; noisy_scores = q @ noisy.T
        check_finite("clean raw MIPS", clean_scores); check_finite("noisy raw MIPS", noisy_scores)
        clean_top = torch.topk(clean_scores, maximum, dim=1); noisy_top = torch.topk(noisy_scores, maximum, dim=1)
        clean_top1, noisy_top1 = clean_top.indices[:, 0], noisy_top.indices[:, 0]
        matched += int((clean_top1 == noisy_top1).sum())
        for k in top_ks:
            overlaps[k] += float(topk_overlap(clean_top.indices, noisy_top.indices, k).sum())
        clean_margin += float((clean_top.values[:, 0] - clean_top.values[:, 1]).sum())
        noisy_margin += float((noisy_top.values[:, 0] - noisy_top.values[:, 1]).sum())
        local = torch.arange(q.shape[0]); reference_clean = clean_scores[local, clean_top1]
        reference_noisy = noisy_scores[local, clean_top1]
        reference_change += float(torch.abs(reference_clean - reference_noisy).sum())
        for offset in range(q.shape[0]):
            clean_id = profile_ids[int(clean_top1[offset])]; noisy_id = profile_ids[int(noisy_top1[offset])]
            clean_ids.append(clean_id); noisy_ids.append(noisy_id)
            rows.append({"query_source_index": query_ids[start + offset], "clean_top1_profile_source_index": clean_id,
                         "noisy_top1_profile_source_index": noisy_id, "matched": clean_id == noisy_id})
    count = query.shape[0]; clean_counter = Counter(clean_ids); noisy_counter = Counter(noisy_ids)
    clean_norm = torch.linalg.vector_norm(clean, dim=1); noisy_norm = torch.linalg.vector_norm(noisy, dim=1)
    result: dict[str, Any] = {
        "student64_clean_noisy_top1_agreement": matched / count,
        "clean_mips_top1_top2_margin": clean_margin / count,
        "noisy_mips_top1_top2_margin": noisy_margin / count,
        "mean_reference_score_abs_change": reference_change / count,
        "clean_noisy_cosine": distribution(F.cosine_similarity(clean, noisy, dim=1)),
        "relative_l2": distribution(torch.linalg.vector_norm(noisy - clean, dim=1) / (clean_norm + EPSILON)),
        "clean_profile_norm": distribution(clean_norm), "noisy_profile_norm": distribution(noisy_norm),
        "unique_clean_top1_profiles": len(clean_counter), "unique_noisy_top1_profiles": len(noisy_counter),
        "max_clean_top1_frequency": max(clean_counter.values()), "max_noisy_top1_frequency": max(noisy_counter.values()),
        "max_clean_top1_rate": max(clean_counter.values()) / count,
        "max_noisy_top1_rate": max(noisy_counter.values()) / count, "query_top1_mapping": rows,
    }
    for k in top_ks:
        result[f"student64_clean_noisy_top{k}_overlap"] = overlaps[k] / count
    return result


def cross_seed_summary(per_seed: dict[str, dict[str, Any]]) -> dict[str, Any]:
    paths = [
        "student64_clean_noisy_top1_agreement", "student64_clean_noisy_top5_overlap",
        "student64_clean_noisy_top10_overlap", "clean_mips_top1_top2_margin",
        "noisy_mips_top1_top2_margin", "mean_reference_score_abs_change",
    ]
    result: dict[str, Any] = {}
    for path in paths:
        if all(path in value for value in per_seed.values()):
            values = np.asarray([value[path] for value in per_seed.values()], dtype=float)
            result[path] = {"mean": float(values.mean()), "std": float(values.std()),
                            "min": float(values.min()), "max": float(values.max())}
    for group in ("clean_noisy_cosine", "relative_l2"):
        values = np.asarray([value[group]["mean"] for value in per_seed.values()])
        result[f"{group}_mean"] = {"mean": float(values.mean()), "std": float(values.std()),
                                          "min": float(values.min()), "max": float(values.max())}
    return result


def cross_seed_ranking_summary(per_seed: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Summarize teacher-versus-noisy semantic metrics without mixing stability."""
    names = sorted(
        name
        for name, value in next(iter(per_seed.values())).items()
        if isinstance(value, (int, float))
    )
    result: dict[str, Any] = {}
    for name in names:
        values = np.asarray([item[name] for item in per_seed.values()], dtype=float)
        result[name] = {
            "mean": float(values.mean()), "std": float(values.std()),
            "min": float(values.min()), "max": float(values.max()),
        }
    return result


def output_path(args: argparse.Namespace, query_count: int) -> Path:
    labels = "-".join(value.split("=", 1)[0] for value in args.checkpoint)
    seeds = "-".join(map(str, args.noise_seeds))
    return resolve(args.output_dir) / f"dblp_cdi_v5_fullbank_{labels}_q{query_count}_sigma0p1_seeds{seeds}_{args.output_tag}.json"


def write_exclusive(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write("\n")


def main() -> None:
    args = parse_args(); validate_args(args)
    train_path, test_path = resolve(args.train_path), resolve(args.test_path)
    train, test = load_records(train_path, "train"), load_records(test_path, "test")
    if len(train) != EXPECTED_PROFILES:
        raise ValueError(f"Formal full-bank evaluation requires exactly {EXPECTED_PROFILES} profiles.")
    require_disjoint(train, test)
    test_sha = sha256_file(test_path); manifest: dict[str, Any] | None = None
    if args.manifest_path is None:
        positions = list(range(len(test)))
    else:
        positions, manifest = load_manifest(resolve(args.manifest_path), test, test_sha)
    if args.max_queries is not None:
        positions = positions[:args.max_queries]
    if not positions or max(args.top_ks) > len(train):
        raise ValueError("No queries or insufficient full-bank profiles.")
    queries = [test[position] for position in positions]
    specs = parse_checkpoint_specs(args.checkpoint)
    destination = output_path(args, len(queries))
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite: {destination}")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    query_text = [record["abstract"] for record in queries]; profile_text = [record["abstract"] for record in train]
    query_ids = [record["source_index"] for record in queries]; profile_ids = [record["source_index"] for record in train]

    print("Encoding frozen pretrained Teacher 384d reference...")
    set_seed(INITIALIZATION_SEED)
    teacher_model = RoCRModel(DEFAULT_MODEL_PATH, 64, "int8", "FeFET2", GLOBAL_SIGMA, device)
    teacher_model.eval()
    teacher_query = encode_teacher(teacher_model, query_text, args.batch_size)
    teacher_profile = encode_teacher(teacher_model, profile_text, args.batch_size)
    teacher_model.to("cpu"); del teacher_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    teacher_rank = effective_rank(teacher_profile)
    models: dict[str, Any] = {}

    for spec in specs:
        print(f"Evaluating {spec['label']} over {EXPECTED_PROFILES} profiles...")
        model, config = load_v5_model(spec, device)
        student_query384, student_query64 = encode_student_layers(model, query_text, args.batch_size)
        student_profile384, student_profile64 = encode_student_layers(model, profile_text, args.batch_size)
        layer1 = compare_rankings(teacher_query, teacher_profile, student_query384, student_profile384,
                                  args.query_batch_size, args.top_ks, query_ids, profile_ids)
        layer2 = compare_rankings(teacher_query, teacher_profile, student_query64, student_profile64,
                                  args.query_batch_size, args.top_ks, query_ids, profile_ids)
        per_seed: dict[str, Any] = {}
        for noise_seed in args.noise_seeds:
            noisy_profile64 = apply_profile_noise(model, student_profile64, args.batch_size, noise_seed)
            layer3 = evaluate_clean_noisy(student_query64, student_profile64, noisy_profile64,
                                          args.query_batch_size, args.top_ks, query_ids, profile_ids)
            layer4 = compare_rankings(teacher_query, teacher_profile, student_query64, noisy_profile64,
                                      args.query_batch_size, args.top_ks, query_ids, profile_ids)
            per_seed[str(noise_seed)] = {
                "student64_clean_vs_noisy": layer3,
                "teacher384_vs_student64_noisy": layer4,
            }
        # Cross-seed stability summaries only consume the explicitly separated clean/noisy block.
        clean_noisy_by_seed = {seed: value["student64_clean_vs_noisy"] for seed, value in per_seed.items()}
        teacher_noisy_by_seed = {seed: value["teacher384_vs_student64_noisy"] for seed, value in per_seed.items()}
        models[spec["label"]] = {
            "checkpoint": display(spec["path"]), "checkpoint_sha256": sha256_file(spec["path"]),
            "epoch": spec["epoch"], "checkpoint_config": config,
            "teacher384_vs_student384": layer1,
            "teacher384_vs_student64_clean": layer2,
            "noise_seed_results": per_seed,
            "clean_noisy_cross_seed_summary": cross_seed_summary(clean_noisy_by_seed),
            "teacher384_student64_noisy_cross_seed_summary": cross_seed_ranking_summary(teacher_noisy_by_seed),
            "effective_rank": {"teacher384": teacher_rank, "student384": effective_rank(student_profile384),
                               "student64": effective_rank(student_profile64)},
            "vector_norms": {
                "teacher_query384": distribution(torch.linalg.vector_norm(teacher_query, dim=1)),
                "teacher_profile384": distribution(torch.linalg.vector_norm(teacher_profile, dim=1)),
                "student_query384": distribution(torch.linalg.vector_norm(student_query384, dim=1)),
                "student_profile384": distribution(torch.linalg.vector_norm(student_profile384, dim=1)),
                "student_query64_clean": distribution(torch.linalg.vector_norm(student_query64, dim=1)),
                "student_profile64_clean": distribution(torch.linalg.vector_norm(student_profile64, dim=1)),
            },
        }
        model.to("cpu"); del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {
        "evaluation": "dblp_cdi_v5_dual_semantic_fullbank",
        "arguments": {key: display(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "data": {
            "train_path": display(train_path), "train_sha256": sha256_file(train_path),
            "test_path": display(test_path), "test_sha256": test_sha,
            "profiles": len(train), "queries": len(queries), "full_bank": True,
            "expected_full_profile_count": EXPECTED_PROFILES, "query_positions": positions,
            "query_source_indices": query_ids, "profile_source_indices": profile_ids,
            "manifest": manifest,
        },
        "global_sigma": GLOBAL_SIGMA, "retrieval_score": "raw_inner_product_without_normalization",
        "teacher_effective_rank": teacher_rank, "models": models,
        "metric_separation": {
            "teacher_student_semantic_agreement": "Layer 1/2/4 compare different representations.",
            "clean_noisy_mips_stability": "Layer 3 compares one Student model's clean/noisy 64d profiles.",
            "query_noise": "none", "profile_noise": "DeviceVariation global sigma=0.1 only",
        },
    }
    write_exclusive(destination, payload)
    print(f"Saved V5 full-bank audit: {destination}")


if __name__ == "__main__":
    main()
