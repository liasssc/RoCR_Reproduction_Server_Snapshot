"""Audit Base versus jointly trained CDI Sentence-Encoder triplet geometry.

This diagnostic intentionally stops at ``RoCRModel.encode_texts``.  It never
uses the 64d reshape module, DeviceVariation, Gemma, or a training operation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from models.rocr_model import DEFAULT_MODEL_PATH, RoCRModel


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRIPLETS = Path("data/triplets/cdi_dblp_abstract_only_triplets_train.json")
DEFAULT_TEST = Path("data/profile_candidate/dblp_cdi_abstract_only_test_eval_unique.json")
DEFAULT_CHECKPOINT_ROOT = Path("outputs/checkpoints_cdi_dblp_abstract_only_global_sigma0p1")
DEFAULT_OUTPUT_DIR = Path("outputs/audits")
BASELINE_INITIALIZATION_SEED = 42
EXPECTED_DIMENSION = 384


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit joint CDI encoder 384d triplets.")
    parser.add_argument("--train_triplets_path", type=Path, default=DEFAULT_TRIPLETS)
    parser.add_argument("--test_path", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--joint_checkpoint_root", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument("--checkpoint_epoch", type=int, default=10)
    parser.add_argument("--max_samples", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--dropout_seeds", type=int, nargs="+", default=[7, 21, 42, 84, 2026])
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output_tag", default="joint_encoder384_triplets")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.checkpoint_epoch <= 0:
        raise ValueError("checkpoint_epoch must be positive.")
    if args.max_samples <= 0 or args.batch_size <= 0:
        raise ValueError("max_samples and batch_size must be positive.")
    if args.margin < 0:
        raise ValueError("margin must be non-negative.")
    if not args.dropout_seeds or len(set(args.dropout_seeds)) != len(args.dropout_seeds):
        raise ValueError("dropout_seeds must be non-empty and contain no duplicates.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.output_tag):
        raise ValueError("output_tag contains unsafe characters.")


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def display(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_dict_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def set_torch_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def load_training_triplets(path: Path) -> tuple[list[dict[str, str]], dict[str, Any], set[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Training triplets not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        raw = json.load(stream)
    if not isinstance(raw, list):
        raise TypeError("Training triplet root must be a JSON array.")
    checked: list[dict[str, str]] = []
    previews: list[dict[str, Any]] = []
    equal_ap = equal_an = equal_pn = 0
    for index, record in enumerate(raw):
        if not isinstance(record, dict):
            raise TypeError(f"Triplet {index} must be an object.")
        values: dict[str, str] = {}
        for key in ("anchor", "positive", "negative"):
            value = record.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Triplet {index} has invalid {key}.")
            values[key] = value
        ap = values["anchor"] == values["positive"]
        an = values["anchor"] == values["negative"]
        pn = values["positive"] == values["negative"]
        equal_ap += int(ap); equal_an += int(an); equal_pn += int(pn)
        if not (ap and an and pn) and len(previews) < 3:
            previews.append({"index": index, "lengths": {k: len(v) for k, v in values.items()}})
        checked.append(values)
    count = len(checked)
    stats = {
        "records": count,
        "anchor_equals_positive_count": equal_ap,
        "anchor_equals_negative_count": equal_an,
        "positive_equals_negative_count": equal_pn,
        "all_three_equal_count": sum(r["anchor"] == r["positive"] == r["negative"] for r in checked),
        "all_three_equal_ratio": (sum(r["anchor"] == r["positive"] == r["negative"] for r in checked) / count if count else 0.0),
        "redacted_inconsistency_previews": previews,
    }
    return checked, stats, {normalized(record["anchor"]) for record in checked}


def load_test_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Held-out test file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        raw = json.load(stream)
    if not isinstance(raw, list):
        raise TypeError("Held-out test root must be a JSON array.")
    checked: list[dict[str, Any]] = []
    seen: set[int] = set()
    for position, record in enumerate(raw):
        if not isinstance(record, dict) or not {"source_index", "title", "abstract", "content"}.issubset(record):
            raise ValueError(f"Invalid held-out record at position {position}.")
        source_index = record["source_index"]
        title, abstract, content = record["title"], record["abstract"], record["content"]
        if not isinstance(source_index, int) or source_index in seen:
            raise ValueError(f"Invalid/duplicate source_index at position {position}.")
        if any(not isinstance(x, str) or not x.strip() for x in (title, abstract, content)) or abstract != content:
            raise ValueError(f"Invalid title/abstract/content at position {position}.")
        seen.add(source_index)
        checked.append({"original_position": position, "source_index": source_index, "abstract": abstract})
    return checked


def deterministic_sample(records: Sequence[dict[str, Any]], maximum: int, seed: int) -> list[dict[str, Any]]:
    if maximum > len(records):
        maximum = len(records)
    indices = random.Random(seed).sample(range(len(records)), maximum)
    return [dict(records[index]) for index in indices]


def require_no_overlap(samples: Sequence[dict[str, Any]], training_anchors: set[str]) -> None:
    overlaps = [record["source_index"] for record in samples if normalized(record["abstract"]) in training_anchors]
    if overlaps:
        raise RuntimeError(f"Held-out sample overlaps training anchors; source indices: {overlaps[:10]}")


def audit_checkpoint_config(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise TypeError("Checkpoint config must be an object.")
    expected = {
        "mode": "cdi", "embedding_dim": 64, "precision": "int8",
        "device_name": "FeFET2", "device_variation_sigma": 0.1,
        "anchor_dropout": 0.0, "positive_dropout": 0.1, "negative_dropout": 0.9,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Checkpoint {key} must be {value!r}, got {config.get(key)!r}.")
    data_path = config.get("data_path") or config.get("dataset_path")
    if not isinstance(data_path, str) or not data_path.endswith("cdi_dblp_abstract_only_triplets_train.json"):
        raise ValueError("Checkpoint data path is not abstract-only CDI triplets.")
    return dict(config)


def build_base_model(device: torch.device) -> RoCRModel:
    set_torch_seed(BASELINE_INITIALIZATION_SEED)
    model = RoCRModel(DEFAULT_MODEL_PATH, 64, "int8", "FeFET2", 0.1, device)
    model.eval()
    return model


def load_joint_model(root: Path, epoch: int, device: torch.device) -> tuple[RoCRModel, Path, dict[str, Any], str, str]:
    checkpoint_path = root / "cdi" / f"epoch_{epoch}.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Joint checkpoint not found: {checkpoint_path}")
    model = build_base_model(device)
    base_sha = state_dict_sha256(model.sentence_encoder)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict) or checkpoint.get("epoch") != epoch:
        raise ValueError("Checkpoint object or epoch is invalid.")
    config = audit_checkpoint_config(checkpoint.get("config"))
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise TypeError("Checkpoint has no model_state_dict.")
    model.load_state_dict(state, strict=True)
    trained_sha = state_dict_sha256(model.sentence_encoder)
    if trained_sha == base_sha:
        raise RuntimeError("Joint checkpoint Sentence Encoder SHA equals Base SHA.")
    model.eval()
    return model, checkpoint_path, config, base_sha, trained_sha


def derived_dropout_seeds(seed: int) -> dict[str, int]:
    return {"positive": seed * 2 + 1, "negative": seed * 2 + 2}


def check_embeddings(value: Tensor, expected_rows: int, name: str) -> None:
    if value.shape != (expected_rows, EXPECTED_DIMENSION):
        raise ValueError(f"{name} shape is {tuple(value.shape)}, expected {(expected_rows, EXPECTED_DIMENSION)}.")
    if not value.dtype.is_floating_point or value.requires_grad or not bool(torch.isfinite(value).all()):
        raise RuntimeError(f"{name} must be finite floating inference output without gradients.")


@torch.inference_mode()
def encode_batches(model: RoCRModel, texts: Sequence[str], rate: float, seed: int, batch_size: int, label: str) -> Tensor:
    set_torch_seed(seed)
    chunks: list[Tensor] = []
    for start in range(0, len(texts), batch_size):
        chunk = model.encode_texts(texts[start:start + batch_size], dropout_rate=rate)
        check_embeddings(chunk, min(batch_size, len(texts) - start), label)
        chunks.append(chunk.cpu())
    output = torch.cat(chunks)
    check_embeddings(output, len(texts), label)
    return output


def collect_model_views(model: RoCRModel, texts: Sequence[str], seeds: Sequence[int], batch_size: int, label: str) -> dict[str, Any]:
    clean = {
        branch: encode_batches(model, texts, 0.0, BASELINE_INITIALIZATION_SEED, batch_size, f"{label} clean {branch}")
        for branch in ("anchor", "positive", "negative")
    }
    stochastic: dict[int, dict[str, Tensor]] = {}
    for seed in seeds:
        actual = derived_dropout_seeds(seed)
        stochastic[seed] = {
            "anchor": clean["anchor"],
            "positive": encode_batches(model, texts, 0.1, actual["positive"], batch_size, f"{label} positive seed {seed}"),
            "negative": encode_batches(model, texts, 0.9, actual["negative"], batch_size, f"{label} negative seed {seed}"),
        }
    return {"clean": clean, "stochastic": stochastic}


def summarize(values: Tensor) -> dict[str, float]:
    flat = values.detach().double().flatten()
    if not len(flat) or not bool(torch.isfinite(flat).all()):
        raise RuntimeError("Cannot summarize empty or non-finite values.")
    return {
        "mean": float(flat.mean()), "std": float(flat.std(unbiased=False)),
        "median": float(flat.median()), "p05": float(torch.quantile(flat, 0.05)),
        "p95": float(torch.quantile(flat, 0.95)), "min": float(flat.min()), "max": float(flat.max()),
    }


def triplet_quantities(anchor: Tensor, positive: Tensor, negative: Tensor, margin: float) -> dict[str, Tensor]:
    cos_ap = F.cosine_similarity(anchor, positive, dim=-1)
    cos_an = F.cosine_similarity(anchor, negative, dim=-1)
    l2_ap = torch.linalg.vector_norm(anchor - positive, dim=-1)
    l2_an = torch.linalg.vector_norm(anchor - negative, dim=-1)
    values = {
        "cosine_anchor_positive": cos_ap,
        "cosine_anchor_negative": cos_an,
        "cosine_gap": cos_ap - cos_an,
        "l2_anchor_positive": l2_ap,
        "l2_anchor_negative": l2_an,
        "euclidean_gap": l2_an - l2_ap,
        "inner_product_anchor_positive": (anchor * positive).sum(-1),
        "inner_product_anchor_negative": (anchor * negative).sum(-1),
        "anchor_norm": torch.linalg.vector_norm(anchor, dim=-1),
        "positive_norm": torch.linalg.vector_norm(positive, dim=-1),
        "negative_norm": torch.linalg.vector_norm(negative, dim=-1),
        "cosine_margin_active": (margin - cos_ap + cos_an > 0).float(),
        "cosine_margin_satisfied": (cos_ap >= cos_an + margin).float(),
        "cosine_triplet_loss": F.relu(margin - cos_ap + cos_an),
        "euclidean_margin_active": (l2_ap - l2_an + margin > 0).float(),
        "euclidean_margin_satisfied": (l2_an >= l2_ap + margin).float(),
        "euclidean_triplet_loss": F.relu(l2_ap - l2_an + margin),
    }
    if not all(bool(torch.isfinite(value).all()) for value in values.values()):
        raise RuntimeError("Triplet metrics contain NaN or Inf.")
    return values


def summarize_quantities(values: dict[str, Tensor]) -> dict[str, dict[str, float]]:
    return {name: summarize(value) for name, value in values.items()}


def average_ranks(values: Tensor) -> Tensor:
    data = values.detach().double().tolist()
    order = sorted(range(len(data)), key=data.__getitem__)
    ranks = torch.empty(len(data), dtype=torch.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and data[order[end]] == data[order[start]]:
            end += 1
        rank = (start + end - 1) / 2.0
        for index in order[start:end]:
            ranks[index] = rank
        start = end
    return ranks


def pearson(x: Tensor, y: Tensor) -> float:
    x = x.double().flatten(); y = y.double().flatten()
    x = x - x.mean(); y = y - y.mean()
    denominator = torch.linalg.vector_norm(x) * torch.linalg.vector_norm(y)
    return float((x * y).sum() / denominator) if denominator > 0 else float("nan")


def geometry_preservation(base: Tensor, joint: Tensor) -> dict[str, Any]:
    if base.shape != joint.shape or base.shape[0] < 2:
        raise ValueError("Geometry comparison requires matching embeddings and at least two samples.")
    base_cos = F.normalize(base, dim=-1) @ F.normalize(base, dim=-1).T
    joint_cos = F.normalize(joint, dim=-1) @ F.normalize(joint, dim=-1).T
    mask = ~torch.eye(base.shape[0], dtype=torch.bool)
    base_flat, joint_flat = base_cos[mask], joint_cos[mask]
    retention: dict[str, Any] = {}
    for requested in (1, 5, 10):
        k = min(requested, base.shape[0] - 1)
        base_neighbors = torch.topk(base_cos.masked_fill(~mask, -torch.inf), k=k, dim=1).indices
        joint_neighbors = torch.topk(joint_cos.masked_fill(~mask, -torch.inf), k=k, dim=1).indices
        ratios = []
        for row in range(base.shape[0]):
            ratios.append(len(set(base_neighbors[row].tolist()) & set(joint_neighbors[row].tolist())) / k)
        retention[f"top_{requested}"] = {"effective_k": k, "mean_retention": statistics.fmean(ratios)}
    return {
        "off_diagonal_pearson": pearson(base_flat, joint_flat),
        "off_diagonal_spearman_with_average_ties": pearson(average_ranks(base_flat), average_ranks(joint_flat)),
        "neighbor_retention": retention,
    }


def paired_summary(base: dict[str, Tensor], joint: dict[str, Tensor]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    higher_is_better = {"cosine_gap", "euclidean_gap", "cosine_margin_satisfied", "euclidean_margin_satisfied"}
    lower_is_better = {"cosine_triplet_loss", "euclidean_triplet_loss"}
    for name in base:
        difference = joint[name] - base[name]
        item: dict[str, Any] = {"joint_minus_base": summarize(difference)}
        if name in higher_is_better:
            item["improved_sample_ratio"] = float((difference > 0).float().mean())
        elif name in lower_is_better:
            item["improved_sample_ratio"] = float((difference < 0).float().mean())
        output[name] = item
    return output


def per_sample_rows(samples: Sequence[dict[str, Any]], seed: int, base: dict[str, Tensor], joint: dict[str, Tensor]) -> list[dict[str, Any]]:
    rows = []
    for index, sample in enumerate(samples):
        rows.append({
            "sample_position": index, "source_index": sample["source_index"], "dropout_seed": seed,
            "synthetic_triplet_anchor_equals_positive_equals_negative": True,
            "base": {name: float(value[index]) for name, value in base.items()},
            "joint": {name: float(value[index]) for name, value in joint.items()},
        })
    return rows


def aggregate_across_seeds(seed_summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    metric_names = tuple(seed_summaries[0]["base"])
    higher_is_better = {
        "cosine_anchor_positive", "cosine_gap", "euclidean_gap",
        "cosine_margin_satisfied", "euclidean_margin_satisfied",
    }
    lower_is_better = {
        "cosine_anchor_negative", "l2_anchor_positive", "cosine_margin_active",
        "euclidean_margin_active", "cosine_triplet_loss", "euclidean_triplet_loss",
    }
    result: dict[str, Any] = {}
    for name in metric_names:
        base = torch.tensor([item["base"][name]["mean"] for item in seed_summaries])
        joint = torch.tensor([item["joint"][name]["mean"] for item in seed_summaries])
        difference = joint - base
        higher = name in higher_is_better
        has_direction = higher or name in lower_is_better
        result[name] = {
            "base_across_seed_means": summarize(base), "joint_across_seed_means": summarize(joint),
            "joint_minus_base_across_seeds": summarize(difference),
            "improved_seed_count": (
                int(((difference > 0) if higher else (difference < 0)).sum())
                if has_direction else None
            ),
            "improvement_direction": "higher" if higher else ("lower" if has_direction else "descriptive_only"),
        }
    return result


def write_exclusive(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def release_model(model: RoCRModel) -> None:
    model.to("cpu")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args(); validate_args(args)
    triplet_path, test_path = resolve(args.train_triplets_path), resolve(args.test_path)
    checkpoint_root, output_dir = resolve(args.joint_checkpoint_root), resolve(args.output_dir)
    _triplets, triplet_audit, training_anchors = load_training_triplets(triplet_path)
    tests = load_test_records(test_path)
    samples = deterministic_sample(tests, args.max_samples, args.sample_seed)
    if not samples:
        raise RuntimeError("No held-out samples selected.")
    require_no_overlap(samples, training_anchors)
    texts = [record["abstract"] for record in samples]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    print("[1/6] Data audit")
    print(json.dumps({"training": triplet_audit, "held_out_records": len(tests), "sampled": len(samples)}, indent=2))
    print("[2/6] Base encoder views")
    base_model = build_base_model(device)
    base_sha = state_dict_sha256(base_model.sentence_encoder)
    base_views = collect_model_views(base_model, texts, args.dropout_seeds, args.batch_size, "base")
    release_model(base_model)

    print("[3/6] Joint CDI encoder views")
    joint_model, checkpoint_path, config, initialized_sha, joint_sha = load_joint_model(
        checkpoint_root, args.checkpoint_epoch, device
    )
    if initialized_sha != base_sha:
        raise RuntimeError("Base initial Sentence Encoder SHA is not reproducible.")
    joint_views = collect_model_views(joint_model, texts, args.dropout_seeds, args.batch_size, "joint")
    release_model(joint_model)

    print("[4/6] Clean consistency and semantic geometry")
    clean_audit: dict[str, Any] = {}
    for model_name, views in (("base", base_views), ("joint", joint_views)):
        clean = views["clean"]
        max_ap = float((clean["anchor"] - clean["positive"]).abs().max())
        max_an = float((clean["anchor"] - clean["negative"]).abs().max())
        if not torch.allclose(clean["anchor"], clean["positive"]) or not torch.allclose(clean["anchor"], clean["negative"]):
            raise RuntimeError(f"{model_name} dropout=0 independent encodings are inconsistent.")
        clean_audit[model_name] = {
            "max_abs_anchor_positive": max_ap, "max_abs_anchor_negative": max_an,
            "cosine_anchor_positive_mean": float(F.cosine_similarity(clean["anchor"], clean["positive"]).mean()),
            "cosine_anchor_negative_mean": float(F.cosine_similarity(clean["anchor"], clean["negative"]).mean()),
            "l2_anchor_positive_mean": float(torch.linalg.vector_norm(clean["anchor"] - clean["positive"], dim=-1).mean()),
            "l2_anchor_negative_mean": float(torch.linalg.vector_norm(clean["anchor"] - clean["negative"], dim=-1).mean()),
        }
    drift_cos = F.cosine_similarity(base_views["clean"]["anchor"], joint_views["clean"]["anchor"])
    drift_l2 = torch.linalg.vector_norm(base_views["clean"]["anchor"] - joint_views["clean"]["anchor"], dim=-1)
    encoder_drift = {
        "base_joint_cosine": summarize(drift_cos),
        "base_joint_l2": summarize(drift_l2),
        "per_sample": [
            {
                "sample_position": index,
                "source_index": sample["source_index"],
                "base_joint_cosine": float(drift_cos[index]),
                "base_joint_l2": float(drift_l2[index]),
            }
            for index, sample in enumerate(samples)
        ],
    }
    geometry = geometry_preservation(base_views["clean"]["anchor"], joint_views["clean"]["anchor"])

    print("[5/6] Paired dropout triplet audit")
    seed_summaries: list[dict[str, Any]] = []
    per_sample: list[dict[str, Any]] = []
    for seed in args.dropout_seeds:
        base_q = triplet_quantities(**base_views["stochastic"][seed], margin=args.margin)
        joint_q = triplet_quantities(**joint_views["stochastic"][seed], margin=args.margin)
        seed_summaries.append({
            "dropout_seed": seed, "actual_torch_seeds": derived_dropout_seeds(seed),
            "base": summarize_quantities(base_q), "joint": summarize_quantities(joint_q),
            "paired": paired_summary(base_q, joint_q),
        })
        per_sample.extend(per_sample_rows(samples, seed, base_q, joint_q))

    output_name = (
        f"cdi_joint_encoder384_triplets_epoch{args.checkpoint_epoch}_samples{len(samples)}_"
        f"sampleseed{args.sample_seed}_dropoutseeds{len(args.dropout_seeds)}_{args.output_tag}.json"
    )
    output_path = output_dir / output_name
    payload = {
        "audit": "cdi_joint_encoder384_triplets", "encoder_stage": "sentence_encoder_384_only",
        "explicitly_bypassed": ["RoCRModel.forward", "reshape_module", "device_variation", "Gemma", "training"],
        "configuration": {
            "checkpoint_epoch": args.checkpoint_epoch, "max_samples": args.max_samples,
            "actual_samples": len(samples), "batch_size": args.batch_size, "sample_seed": args.sample_seed,
            "dropout_seeds": args.dropout_seeds, "dropout_seed_derivation": "positive=2*seed+1; negative=2*seed+2",
            "margin": args.margin, "device": str(device),
        },
        "paths": {"train_triplets": display(triplet_path), "test": display(test_path), "checkpoint": display(checkpoint_path)},
        "sha256": {"train_triplets": sha256_file(triplet_path), "test": sha256_file(test_path), "checkpoint": sha256_file(checkpoint_path), "base_encoder": base_sha, "joint_encoder": joint_sha},
        "checkpoint_config": config, "training_triplet_audit": triplet_audit,
        "held_out_audit": {"records": len(tests), "sampled": len(samples), "training_overlap_count": 0,
            "synthetic_triplets": True, "anchor_equals_positive_equals_negative": True,
            "samples": [{"sample_position": i, "source_index": r["source_index"], "original_position": r["original_position"]} for i, r in enumerate(samples)]},
        "clean_consistency": clean_audit, "clean_encoder_drift": encoder_drift,
        "clean_semantic_structure": geometry, "dropout_seed_summaries": seed_summaries,
        "multi_seed_summary": aggregate_across_seeds(seed_summaries), "per_sample": per_sample,
    }
    print("[6/6] Write exclusive audit JSON")
    write_exclusive(output_path, payload)
    print(json.dumps({"output": display(output_path), "base_encoder_sha256": base_sha, "joint_encoder_sha256": joint_sha,
                      "clean_drift": encoder_drift, "semantic_structure": geometry,
                      "multi_seed": payload["multi_seed_summary"]}, indent=2))


if __name__ == "__main__":
    main()
