"""Joint CDI V5 training with dual 384d/64d semantic preservation.

This controlled variant starts a fresh RoCRModel from the local pretrained
Sentence Transformer.  It jointly trains the student Sentence Encoder and
MLPReshape while a frozen deep-copied teacher preserves cross-document ranking
at both representation stages.  It never resumes a drifted CDI checkpoint.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models.rocr_model import DEFAULT_MODEL_PATH, RoCRModel


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "data/triplets/cdi_dblp_abstract_only_triplets_train.json"
DEFAULT_OUTPUT_ROOT = Path("outputs/checkpoints_cdi_v5_dual_semantic_global_sigma0p1")
MODE = "cdi"
TRAINING_VARIANT = "joint_cdi_dual_semantic_v5"
INITIALIZATION_SEED = 42
ANCHOR_DROPOUT = 0.0
POSITIVE_DROPOUT = 0.1
NEGATIVE_DROPOUT = 0.9
GLOBAL_SIGMA = 0.1
MASKED_LOGIT = -10000.0


class TripletTextDataset(Dataset[dict[str, str]]):
    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Triplet input not found: {path}")
        with path.open("r", encoding="utf-8") as stream:
            records = json.load(stream)
        if not isinstance(records, list) or not records:
            raise TypeError("Triplet JSON root must be a non-empty array.")
        equal = 0
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise TypeError(f"Triplet {index} must be an object.")
            for field in ("anchor", "positive", "negative"):
                value = record.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Invalid {field} at triplet {index}.")
            equal += int(record["anchor"] == record["positive"] == record["negative"])
        self.records = records
        self.audit = {
            "records": len(records),
            "anchor_equals_positive_equals_negative_count": equal,
            "anchor_equals_positive_equals_negative_ratio": equal / len(records),
        }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, str]:
        record = self.records[index]
        return {field: record[field] for field in ("anchor", "positive", "negative")}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train joint CDI V5 dual-semantic model.")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--encoder_lr", type=float, default=2e-6)
    parser.add_argument("--reshape_lr", type=float, default=2e-5)
    parser.add_argument("--lambda_sem384", type=float, default=1.0)
    parser.add_argument("--lambda_sem64", type=float, default=1.0)
    parser.add_argument("--semantic_temperature_384", type=float, default=0.5)
    parser.add_argument("--semantic_temperature_64", type=float, default=0.5)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--precision", default="int8")
    parser.add_argument("--device_name", default="FeFET2")
    parser.add_argument("--device_variation_sigma", type=float, default=GLOBAL_SIGMA)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--data_path", type=Path, default=None)
    parser.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--allow_overwrite", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 1:
        raise ValueError("batch_size must exceed one for relation distillation.")
    if args.epochs <= 0 or args.encoder_lr <= 0 or args.reshape_lr <= 0:
        raise ValueError("epochs and learning rates must be positive.")
    if args.margin < 0 or args.lambda_sem384 < 0 or args.lambda_sem64 < 0:
        raise ValueError("margin and semantic weights must be non-negative.")
    if args.semantic_temperature_384 <= 0 or args.semantic_temperature_64 <= 0:
        raise ValueError("semantic temperatures must be positive.")
    if args.embedding_dim != 64 or args.precision != "int8" or args.device_name != "FeFET2":
        raise ValueError("V5 requires embedding_dim=64, int8, and FeFET2.")
    if args.device_variation_sigma != GLOBAL_SIGMA:
        raise ValueError("V5 requires global device variation sigma=0.1.")
    if args.max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive.")


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def display(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def state_dict_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode()); digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode()); digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def prepare_output_directory(root: Path, allow_overwrite: bool) -> Path:
    directory = root / MODE
    existing = sorted(directory.glob("epoch_*.pt"))
    if existing and not allow_overwrite:
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {existing[0]}")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def training_data_path(args: argparse.Namespace) -> Path:
    return DEFAULT_DATA_PATH if args.data_path is None else resolve(args.data_path)


def build_config(args: argparse.Namespace, data_path: Path) -> dict[str, Any]:
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({
        "mode": MODE, "training_variant": TRAINING_VARIANT,
        "sentence_encoder_frozen": False, "teacher_sentence_encoder_frozen": True,
        "anchor_dropout": ANCHOR_DROPOUT, "positive_dropout": POSITIVE_DROPOUT,
        "negative_dropout": NEGATIVE_DROPOUT, "global_sigma": GLOBAL_SIGMA,
        "retrieval_score": "raw_inner_product", "retrieval_normalization": False,
        "semantic384_distillation": True, "semantic64_distillation": True,
        "semantic_teacher": "frozen_pretrained_sentence_encoder_384d",
        "semantic384_student": "trainable_sentence_encoder_384d",
        "semantic64_student": "trainable_mlp_reshape_clean_64d_raw_inner_product",
        "teacher_in_optimizer": False,
        "optimizer_parameter_groups": {"sentence_encoder": args.encoder_lr, "reshape_module": args.reshape_lr},
        "gradient_clipping": {"enabled": True, "max_norm": args.max_grad_norm, "norm_type": 2.0},
        "data_path": str(data_path), "dataset_path": str(data_path),
        "data_path_project_relative": display(data_path), "output_root": str(resolve(args.output_root)),
    })
    return config


def create_student_and_teacher(args: argparse.Namespace) -> tuple[RoCRModel, nn.Module]:
    set_seed(INITIALIZATION_SEED)
    student = RoCRModel(
        DEFAULT_MODEL_PATH, args.embedding_dim, args.precision, args.device_name,
        args.device_variation_sigma, args.device,
    )
    teacher = copy.deepcopy(student.sentence_encoder)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    for parameter in student.sentence_encoder.parameters():
        parameter.requires_grad_(True)
    for parameter in student.reshape_module.parameters():
        parameter.requires_grad_(True)
    if state_dict_sha256(teacher) != state_dict_sha256(student.sentence_encoder):
        raise RuntimeError("Teacher and Student Sentence Encoders did not initialize identically.")
    return student, teacher


def encode_teacher(teacher: nn.Module, texts: Sequence[str], device: torch.device) -> Tensor:
    teacher.eval()
    with torch.no_grad():
        features = teacher.tokenize(list(texts))
        features = {key: value.to(device) if isinstance(value, Tensor) else value for key, value in features.items()}
        output = teacher(features)
        embedding = output.get("sentence_embedding")
    if not isinstance(embedding, Tensor) or embedding.requires_grad or not bool(torch.isfinite(embedding).all()):
        raise RuntimeError("Frozen Teacher returned invalid embeddings.")
    return embedding


def normalized_text(text: str) -> str:
    return " ".join(text.casefold().split())


def semantic_valid_mask(texts: Sequence[str], device: torch.device) -> Tensor:
    normalized = [normalized_text(text) for text in texts]
    mask = torch.ones((len(texts), len(texts)), dtype=torch.bool, device=device)
    mask.fill_diagonal_(False)
    for row, left in enumerate(normalized):
        for column, right in enumerate(normalized):
            if left == right:
                mask[row, column] = False
    if not bool(mask.any(dim=1).all()):
        raise ValueError("Each relation row needs a non-self, non-duplicate candidate.")
    return mask


def row_standardize(scores: Tensor, valid: Tensor) -> Tensor:
    count = valid.sum(1, keepdim=True)
    mean = (scores * valid).sum(1, keepdim=True) / count
    centered = scores - mean
    variance = (centered.square() * valid).sum(1, keepdim=True) / count
    return centered / torch.sqrt(variance + 1e-8)


def relation_kl_loss(
    teacher384: Tensor, student: Tensor, texts: Sequence[str], temperature: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if teacher384.ndim != 2 or student.ndim != 2 or teacher384.shape[0] != student.shape[0]:
        raise ValueError("Teacher and Student relation batches must align.")
    valid = semantic_valid_mask(texts, student.device)
    teacher_scores = teacher384.detach() @ teacher384.detach().T
    student_scores = student @ student.T  # raw inner product; standardization preserves row ordering
    teacher_logits = row_standardize(teacher_scores, valid).masked_fill(~valid, MASKED_LOGIT)
    student_logits = row_standardize(student_scores, valid).masked_fill(~valid, MASKED_LOGIT)
    teacher_probability = F.softmax(teacher_logits / temperature, dim=-1).detach()
    student_log_probability = F.log_softmax(student_logits / temperature, dim=-1)
    loss = F.kl_div(student_log_probability, teacher_probability, reduction="batchmean") * temperature**2
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("Relation KL loss is non-finite.")
    return loss, teacher_scores, student_scores, valid


def cdi_quantities(anchor: Tensor, positive: Tensor, negative: Tensor, margin: float) -> dict[str, Tensor]:
    positive_similarity = F.cosine_similarity(anchor, positive, dim=-1)
    negative_similarity = F.cosine_similarity(anchor, negative, dim=-1)
    hinge = margin - positive_similarity + negative_similarity
    return {
        "positive_similarity": positive_similarity,
        "negative_similarity": negative_similarity,
        "similarity_gap": positive_similarity - negative_similarity,
        "active": hinge > 0, "margin_satisfied": hinge <= 0,
        "per_sample_loss": F.relu(hinge), "loss": F.relu(hinge).mean(),
    }


def average_ranks(values: Tensor) -> Tensor:
    values = values.detach().double().flatten().cpu()
    order = torch.argsort(values, stable=True); sorted_values = values[order]
    ranks = torch.empty_like(values); start = 0
    while start < values.numel():
        end = start + 1
        while end < values.numel() and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0; start = end
    return ranks


def correlation(left: Tensor, right: Tensor, rank: bool = False) -> float:
    left = left.detach().double().flatten().cpu(); right = right.detach().double().flatten().cpu()
    if rank:
        left, right = average_ranks(left), average_ranks(right)
    left -= left.mean(); right -= right.mean()
    denominator = torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right)
    return 0.0 if denominator == 0 else float(torch.dot(left, right) / denominator)


def effective_rank(vectors: Tensor) -> float:
    centered = vectors.detach().double() - vectors.detach().double().mean(0, keepdim=True)
    singular = torch.linalg.svdvals(centered).square()
    if float(singular.sum()) == 0:
        return 0.0
    probability = singular / singular.sum(); positive = probability[probability > 0]
    return float(torch.exp(-(positive * torch.log(positive)).sum()))


def relation_geometry(teacher_scores: Tensor, student_scores: Tensor, valid: Tensor) -> dict[str, float]:
    teacher_values, student_values = teacher_scores[valid], student_scores[valid]
    teacher_masked = teacher_scores.masked_fill(~valid, -torch.inf)
    student_masked = student_scores.masked_fill(~valid, -torch.inf)
    result = {
        "pearson": correlation(teacher_values, student_values),
        "spearman": correlation(teacher_values, student_values, rank=True),
    }
    candidates = int(valid.sum(1).min())
    for requested in (1, 5, 10):
        k = min(requested, candidates)
        teacher_top = torch.topk(teacher_masked, k, dim=1).indices
        student_top = torch.topk(student_masked, k, dim=1).indices
        overlap = (teacher_top.unsqueeze(2) == student_top.unsqueeze(1)).any(2).sum(1).double() / k
        result["top1_agreement" if requested == 1 else f"top{requested}_overlap"] = float(overlap.mean())
    return result


def gradient_norm(parameters: Iterable[nn.Parameter]) -> tuple[float, bool, int]:
    squared = 0.0; nonzero = False; count = 0
    for parameter in parameters:
        if parameter.grad is None:
            continue
        count += 1
        if not bool(torch.isfinite(parameter.grad).all()):
            raise RuntimeError("Non-finite training gradient.")
        value = parameter.grad.detach().double(); squared += float(value.square().sum())
        nonzero = nonzero or bool(torch.count_nonzero(value))
    return squared**0.5, nonzero, count


def objective_has_gradient(loss: Tensor, parameters: Sequence[nn.Parameter]) -> bool:
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    for gradient in gradients:
        if gradient is not None:
            if not bool(torch.isfinite(gradient).all()):
                raise RuntimeError("Semantic objective produced non-finite gradient.")
            if bool(torch.count_nonzero(gradient)):
                return True
    return False


def train_one_epoch(
    student: RoCRModel, teacher: nn.Module, dataloader: DataLoader[Any], optimizer: AdamW,
    args: argparse.Namespace, teacher_sha: str,
) -> dict[str, float | int | str]:
    student.train(); teacher.eval()
    encoder_parameters = list(student.sentence_encoder.parameters())
    reshape_parameters = list(student.reshape_module.parameters())
    names = [
        "total_loss", "cdi_loss", "semantic384_loss", "semantic64_loss",
        "weighted_semantic384_loss", "weighted_semantic64_loss",
        "positive_similarity_mean", "negative_similarity_mean", "similarity_gap_mean",
        "active_triplet_ratio", "margin_satisfied_ratio", "teacher_vs_student384_cosine_mean",
        "teacher_vs_student384_pearson", "teacher_vs_student384_spearman",
        "teacher_vs_student384_top1_agreement", "teacher_vs_student384_top5_overlap",
        "teacher_vs_student384_top10_overlap", "teacher384_vs_student64_raw_pearson",
        "teacher384_vs_student64_raw_spearman", "teacher384_vs_student64_raw_top1_agreement",
        "teacher384_vs_student64_raw_top5_overlap", "teacher384_vs_student64_raw_top10_overlap",
        "teacher_effective_rank", "student384_effective_rank", "student64_effective_rank",
        "anchor_clean_norm_mean", "anchor_noisy_norm_mean", "positive_clean_norm_mean",
        "negative_clean_norm_mean", "encoder_gradient_norm_mean", "reshape_gradient_norm_mean",
        "teacher_gradient_count",
    ]
    totals = {name: 0.0 for name in names}
    samples = batches = encoder_nonzero = reshape_nonzero = sem384_nonzero = sem64_nonzero = 0
    clipped_batch_count = 0
    for batch in tqdm(dataloader, desc="Training CDI V5 dual semantic", leave=False):
        optimizer.zero_grad(set_to_none=True)
        teacher384 = encode_teacher(teacher, batch["anchor"], student.current_device)
        student384 = student.encode_texts(batch["anchor"], dropout_rate=ANCHOR_DROPOUT)
        student64_clean = student.reshape_module(student384)
        anchor_noisy = student.device_variation(student64_clean)
        positive = student(batch["positive"], dropout_rate=POSITIVE_DROPOUT)
        negative = student(batch["negative"], dropout_rate=NEGATIVE_DROPOUT)
        cdi = cdi_quantities(anchor_noisy, positive["embedding_noisy"], negative["embedding_noisy"], args.margin)
        sem384, teacher_scores384, student_scores384, valid384 = relation_kl_loss(
            teacher384, student384, batch["anchor"], args.semantic_temperature_384
        )
        sem64, teacher_scores64, student_scores64, valid64 = relation_kl_loss(
            teacher384, student64_clean, batch["anchor"], args.semantic_temperature_64
        )
        weighted384, weighted64 = args.lambda_sem384 * sem384, args.lambda_sem64 * sem64
        total_loss = cdi["loss"] + weighted384 + weighted64
        if not all(bool(torch.isfinite(value)) for value in (cdi["loss"], sem384, sem64, total_loss)):
            raise RuntimeError("A V5 loss is non-finite.")
        has_sem384_gradient = args.lambda_sem384 > 0 and objective_has_gradient(weighted384, encoder_parameters)
        has_sem64_encoder_gradient = args.lambda_sem64 > 0 and objective_has_gradient(weighted64, encoder_parameters)
        has_sem64_reshape_gradient = args.lambda_sem64 > 0 and objective_has_gradient(weighted64, reshape_parameters)
        has_sem64_gradient = has_sem64_encoder_gradient and has_sem64_reshape_gradient
        if float(sem384.detach()) > 1e-8 and args.lambda_sem384 > 0 and not has_sem384_gradient:
            raise RuntimeError("Material semantic384 error did not reach Student Sentence Encoder.")
        if float(sem64.detach()) > 1e-8 and args.lambda_sem64 > 0 and not has_sem64_gradient:
            raise RuntimeError("Material semantic64 error did not reach both Student Encoder and MLPReshape.")
        total_loss.backward()
        if any(parameter.grad is not None for parameter in teacher.parameters()):
            raise RuntimeError("Frozen Teacher received gradients.")
        encoder_pre, encoder_has_gradient, _ = gradient_norm(encoder_parameters)
        reshape_pre, reshape_has_gradient, _ = gradient_norm(reshape_parameters)
        pre_clip_total = float(torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm))
        encoder_post, _, _ = gradient_norm(encoder_parameters)
        reshape_post, _, _ = gradient_norm(reshape_parameters)
        clipped_batch_count += int(pre_clip_total > args.max_grad_norm)

        batch_size = student384.shape[0]
        geometry384 = relation_geometry(teacher_scores384.detach(), student_scores384.detach(), valid384)
        geometry64 = relation_geometry(teacher_scores64.detach(), student_scores64.detach(), valid64)
        per_sample = {
            "cdi_loss": cdi["per_sample_loss"].detach(),
            "positive_similarity_mean": cdi["positive_similarity"].detach(),
            "negative_similarity_mean": cdi["negative_similarity"].detach(),
            "similarity_gap_mean": cdi["similarity_gap"].detach(),
            "active_triplet_ratio": cdi["active"].detach().float(),
            "margin_satisfied_ratio": cdi["margin_satisfied"].detach().float(),
            "teacher_vs_student384_cosine_mean": F.cosine_similarity(teacher384, student384.detach()),
            "anchor_clean_norm_mean": torch.linalg.vector_norm(student64_clean.detach(), dim=-1),
            "anchor_noisy_norm_mean": torch.linalg.vector_norm(anchor_noisy.detach(), dim=-1),
            "positive_clean_norm_mean": torch.linalg.vector_norm(positive["embedding_clean"].detach(), dim=-1),
            "negative_clean_norm_mean": torch.linalg.vector_norm(negative["embedding_clean"].detach(), dim=-1),
        }
        scalar = {
            "total_loss": float(total_loss.detach()), "semantic384_loss": float(sem384.detach()),
            "semantic64_loss": float(sem64.detach()), "weighted_semantic384_loss": float(weighted384.detach()),
            "weighted_semantic64_loss": float(weighted64.detach()),
            "teacher_vs_student384_pearson": geometry384["pearson"],
            "teacher_vs_student384_spearman": geometry384["spearman"],
            "teacher_vs_student384_top1_agreement": geometry384["top1_agreement"],
            "teacher_vs_student384_top5_overlap": geometry384["top5_overlap"],
            "teacher_vs_student384_top10_overlap": geometry384["top10_overlap"],
            "teacher384_vs_student64_raw_pearson": geometry64["pearson"],
            "teacher384_vs_student64_raw_spearman": geometry64["spearman"],
            "teacher384_vs_student64_raw_top1_agreement": geometry64["top1_agreement"],
            "teacher384_vs_student64_raw_top5_overlap": geometry64["top5_overlap"],
            "teacher384_vs_student64_raw_top10_overlap": geometry64["top10_overlap"],
            "teacher_effective_rank": effective_rank(teacher384),
            "student384_effective_rank": effective_rank(student384),
            "student64_effective_rank": effective_rank(student64_clean),
            "encoder_gradient_norm_mean": encoder_pre,
            "reshape_gradient_norm_mean": reshape_pre,
            "teacher_gradient_count": 0.0,
        }
        for name, values in per_sample.items():
            if not bool(torch.isfinite(values).all()):
                raise RuntimeError(f"Non-finite metric {name}.")
            totals[name] += float(values.double().sum())
        for name, value in scalar.items():
            if not np.isfinite(value):
                raise RuntimeError(f"Non-finite scalar metric {name}.")
            totals[name] += value * batch_size
        samples += batch_size; batches += 1
        encoder_nonzero += int(encoder_has_gradient); reshape_nonzero += int(reshape_has_gradient)
        sem384_nonzero += int(has_sem384_gradient); sem64_nonzero += int(has_sem64_gradient)
        optimizer.step()

    if not samples:
        raise RuntimeError("Training produced no samples.")
    metrics: dict[str, float | int | str] = {name: total / samples for name, total in totals.items()}
    metrics.update({
        "samples": samples, "total_batch_count": batches,
        "encoder_nonzero_gradient_batch_count": encoder_nonzero,
        "reshape_nonzero_gradient_batch_count": reshape_nonzero,
        "semantic384_nonzero_gradient_batch_count": sem384_nonzero,
        "semantic64_nonzero_gradient_batch_count": sem64_nonzero,
        "gradient_clipped_batch_count": clipped_batch_count,
        "encoder_learning_rate": float(optimizer.param_groups[0]["lr"]),
        "reshape_learning_rate": float(optimizer.param_groups[1]["lr"]),
        "teacher_encoder_sha256": state_dict_sha256(teacher),
    })
    if metrics["teacher_encoder_sha256"] != teacher_sha:
        raise RuntimeError("Frozen Teacher SHA changed during epoch.")
    if not np.isclose(metrics["total_loss"], metrics["cdi_loss"] + metrics["weighted_semantic384_loss"] + metrics["weighted_semantic64_loss"]):
        raise RuntimeError("V5 weighted loss accounting is inconsistent.")
    return metrics


def main() -> None:
    args = parse_args(); validate_args(args)
    data_path = training_data_path(args)
    output_dir = prepare_output_directory(resolve(args.output_root), args.allow_overwrite)
    dataset = TripletTextDataset(data_path)
    config = build_config(args, data_path)
    config["triplet_data_audit"] = dataset.audit
    mode = "w" if args.allow_overwrite else "x"
    with (output_dir / "training_config.json").open(mode, encoding="utf-8") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2); stream.write("\n")
    student, teacher = create_student_and_teacher(args)
    teacher_sha = state_dict_sha256(teacher)
    student_sha_before = state_dict_sha256(student.sentence_encoder)
    teacher_ids = {id(parameter) for parameter in teacher.parameters()}
    encoder_parameters = list(student.sentence_encoder.parameters())
    reshape_parameters = list(student.reshape_module.parameters())
    optimizer_parameters = {id(parameter) for parameter in encoder_parameters + reshape_parameters}
    if teacher_ids & optimizer_parameters:
        raise RuntimeError("Teacher parameters entered the optimizer set.")
    optimizer = AdamW([
        {"params": encoder_parameters, "lr": args.encoder_lr, "name": "sentence_encoder"},
        {"params": reshape_parameters, "lr": args.reshape_lr, "name": "reshape_module"},
    ])
    set_seed(args.seed)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    log: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        metrics = train_one_epoch(student, teacher, dataloader, optimizer, args, teacher_sha)
        entry = {"epoch": epoch, **metrics}
        student_sha_after = state_dict_sha256(student.sentence_encoder)
        if state_dict_sha256(teacher) != teacher_sha:
            raise RuntimeError("Teacher SHA changed; checkpoint not written.")
        checkpoint = {
            "epoch": epoch, "model_state_dict": student.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "loss": entry["total_loss"],
            "config": config, "training_metrics": entry,
            "teacher_encoder_sha256": teacher_sha,
            "student_encoder_sha256_before": student_sha_before,
            "student_encoder_sha256_after": student_sha_after,
        }
        torch.save(checkpoint, output_dir / f"epoch_{epoch}.pt")
        log.append(entry); print(json.dumps(entry, ensure_ascii=False))
    final_student_sha = state_dict_sha256(student.sentence_encoder)
    if state_dict_sha256(teacher) != teacher_sha:
        raise RuntimeError("Teacher SHA changed during training.")
    if final_student_sha == student_sha_before:
        raise RuntimeError("Student Sentence Encoder did not change during effective V5 training.")
    payload = {
        "teacher_encoder_sha256": teacher_sha,
        "student_encoder_sha256_before": student_sha_before,
        "student_encoder_sha256_after": final_student_sha,
        "student_encoder_changed": final_student_sha != student_sha_before,
        "triplet_data_audit": dataset.audit, "epochs": log,
    }
    with (output_dir / "training_log.json").open(mode, encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2); stream.write("\n")


if __name__ == "__main__":
    main()
