"""RoCR CDI v3 controlled training with a frozen sentence encoder.

This is the frozen-Sentence-Encoder counterpart of ``train_rocr_v2.py``.
It keeps the original unnormalized cosine triplet objective and trains only
``MLPReshape``; it does not overwrite or alter the original cosine trainer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models.rocr_model import DEFAULT_MODEL_PATH, RoCRModel


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "data/triplets/cdi_dblp_abstract_only_triplets_train.json"
DEFAULT_OUTPUT_ROOT = Path(
    "outputs/checkpoints_cdi_v3_frozen_encoder_global_sigma0p1"
)
MODE = "cdi"
BASELINE_INITIALIZATION_SEED = 42
ANCHOR_DROPOUT = 0.0
POSITIVE_DROPOUT = 0.1
NEGATIVE_DROPOUT = 0.9
GLOBAL_SIGMA = 0.1


class TripletTextDataset(Dataset[dict[str, str]]):
    """Load the existing abstract-only CDI text triplets."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Triplet input not found: {path}")
        with path.open("r", encoding="utf-8") as stream:
            records = json.load(stream)
        if not isinstance(records, list):
            raise TypeError("Triplet JSON root must be an array.")
        required = {"anchor", "positive", "negative"}
        for index, record in enumerate(records):
            if (
                not isinstance(record, dict)
                or not required.issubset(record)
                or any(
                    not isinstance(record[field], str)
                    or not record[field].strip()
                    for field in required
                )
            ):
                raise ValueError(f"Invalid CDI triplet at index {index}.")
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, str]:
        record = self.records[index]
        return {
            "anchor": record["anchor"],
            "positive": record["positive"],
            "negative": record["negative"],
        }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the CDI v3 frozen-Sentence-Encoder controlled variant."
        )
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--precision", default="int8")
    parser.add_argument("--device_name", default="FeFET2")
    parser.add_argument(
        "--device_variation_sigma", type=float, default=GLOBAL_SIGMA
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data_path",
        type=Path,
        default=None,
        help="Optional CDI triplet path; relative paths resolve from project ROOT.",
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Dedicated checkpoint root; relative paths resolve from project ROOT.",
    )
    parser.add_argument(
        "--allow_overwrite",
        action="store_true",
        help="Allow replacing epoch checkpoints in the selected CDI directory.",
    )
    return parser.parse_args()


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if args.lr <= 0:
        raise ValueError("lr must be positive.")
    if args.epochs <= 0:
        raise ValueError("epochs must be positive.")
    if args.margin < 0:
        raise ValueError("margin must be non-negative.")
    if args.embedding_dim <= 0:
        raise ValueError("embedding_dim must be positive.")
    if args.precision != "int8":
        raise ValueError("This controlled experiment requires precision=int8.")
    if args.device_variation_sigma != GLOBAL_SIGMA:
        raise ValueError("This controlled experiment requires global sigma=0.1.")


def training_data_path(args: argparse.Namespace) -> Path:
    if args.data_path is None:
        return DEFAULT_DATA_PATH
    return resolve_project_path(args.data_path)


def dropout_config() -> dict[str, float]:
    return {
        "anchor_dropout": ANCHOR_DROPOUT,
        "positive_dropout": POSITIVE_DROPOUT,
        "negative_dropout": NEGATIVE_DROPOUT,
    }


def json_safe_config(
    args: argparse.Namespace,
    data_path: Path,
) -> dict[str, Any]:
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(dropout_config())
    config.update(
        {
            "mode": MODE,
            "loss_metric": "cosine",
            "training_variant": "cdi_v3_frozen_sentence_encoder",
            "sentence_encoder_frozen": True,
            "optimizer_scope": "reshape_module_only",
            "normalize_before_loss": False,
            "clean_triplet_loss": False,
            "reconstruction_loss": False,
            "zero_gradient_batches_allowed_when_no_active_triplets": True,
            "global_sigma": GLOBAL_SIGMA,
            "output_root": str(resolve_project_path(args.output_root)),
            "data_path": str(data_path),
            "dataset_path": str(data_path),
        }
    )
    return config


def prepare_output_directory(
    output_root: Path,
    *,
    allow_overwrite: bool,
) -> Path:
    mode_dir = output_root / MODE
    existing_checkpoints = sorted(mode_dir.glob("epoch_*.pt"))
    if existing_checkpoints and not allow_overwrite:
        examples = ", ".join(path.name for path in existing_checkpoints[:5])
        raise FileExistsError(
            f"Refusing to overwrite existing checkpoints in {mode_dir}: "
            f"{examples}. Pass --allow_overwrite to proceed."
        )
    mode_dir.mkdir(parents=True, exist_ok=True)
    return mode_dir


def freeze_sentence_encoder(model: RoCRModel) -> None:
    for parameter in model.sentence_encoder.parameters():
        parameter.requires_grad_(False)
    for parameter in model.reshape_module.parameters():
        parameter.requires_grad_(True)


def parameter_count(parameters: Any) -> int:
    return sum(parameter.numel() for parameter in parameters)


def frozen_state_audit(model: RoCRModel) -> dict[str, int]:
    sentence_parameters = list(model.sentence_encoder.parameters())
    reshape_parameters = list(model.reshape_module.parameters())
    return {
        "sentence_encoder_parameter_count": parameter_count(sentence_parameters),
        "frozen_sentence_encoder_parameter_count": parameter_count(
            parameter for parameter in sentence_parameters
            if not parameter.requires_grad
        ),
        "reshape_parameter_count": parameter_count(reshape_parameters),
        "trainable_parameter_count": parameter_count(
            parameter for parameter in model.parameters()
            if parameter.requires_grad
        ),
    }


def state_dict_sha256(module: torch.nn.Module) -> str:
    """Hash names, metadata and deterministic CPU bytes of every state tensor."""

    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def cosine_triplet_quantities(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    margin: float,
) -> dict[str, torch.Tensor]:
    positive_similarity = F.cosine_similarity(anchor, positive, dim=-1)
    negative_similarity = F.cosine_similarity(anchor, negative, dim=-1)
    hinge_argument = margin - positive_similarity + negative_similarity
    per_sample_loss = F.relu(hinge_argument)
    return {
        "positive_similarity": positive_similarity,
        "negative_similarity": negative_similarity,
        "similarity_gap": positive_similarity - negative_similarity,
        "active": hinge_argument > 0,
        "margin_satisfied": negative_similarity <= positive_similarity - margin,
        "per_sample_loss": per_sample_loss,
        "loss": per_sample_loss.mean(),
    }


def verify_gradients(model: RoCRModel) -> tuple[int, float, bool, int]:
    sentence_gradient_count = sum(
        parameter.grad is not None
        for parameter in model.sentence_encoder.parameters()
    )
    if sentence_gradient_count != 0:
        raise RuntimeError("Frozen Sentence Encoder received gradients.")

    squared_norm = 0.0
    finite_nonzero_exists = False
    gradient_count = 0
    for parameter in model.reshape_module.parameters():
        gradient = parameter.grad
        if gradient is None:
            continue
        gradient_count += 1
        if not bool(torch.isfinite(gradient).all().item()):
            raise RuntimeError("MLPReshape produced a non-finite gradient.")
        detached = gradient.detach()
        squared_norm += float(torch.sum(detached.double() ** 2).item())
        finite_nonzero_exists = finite_nonzero_exists or bool(
            torch.count_nonzero(detached).item()
        )
    return (
        sentence_gradient_count,
        squared_norm ** 0.5,
        finite_nonzero_exists,
        gradient_count,
    )


def validate_active_gradient_relationship(
    active_triplet_count: int,
    reshape_has_nonzero_gradient: bool,
) -> None:
    if active_triplet_count > 0 and not reshape_has_nonzero_gradient:
        raise RuntimeError(
            "Active triplets produced no non-zero MLPReshape gradient."
        )


def check_finite_batch(name: str, value: torch.Tensor) -> None:
    if not bool(torch.isfinite(value).all().item()):
        raise RuntimeError(f"Non-finite training diagnostic: {name}.")


def train_one_epoch(
    model: RoCRModel,
    dataloader: DataLoader[Any],
    optimizer: AdamW,
    margin: float,
) -> dict[str, float | int]:
    model.train()
    weighted_sums = {
        "loss": 0.0,
        "positive_similarity_mean": 0.0,
        "negative_similarity_mean": 0.0,
        "similarity_gap_mean": 0.0,
        "active_triplet_ratio": 0.0,
        "margin_satisfied_ratio": 0.0,
        "anchor_clean_norm_mean": 0.0,
        "positive_clean_norm_mean": 0.0,
        "negative_clean_norm_mean": 0.0,
        "anchor_noisy_norm_mean": 0.0,
        "positive_noisy_norm_mean": 0.0,
        "negative_noisy_norm_mean": 0.0,
        "reshape_gradient_norm_mean": 0.0,
        "sentence_encoder_gradient_count": 0.0,
    }
    sample_count = 0
    active_triplet_count_total = 0
    total_batch_count = 0
    nonzero_gradient_batch_count = 0
    zero_gradient_batch_count = 0

    for batch in tqdm(dataloader, desc="Training frozen-encoder CDI", leave=False):
        optimizer.zero_grad(set_to_none=True)
        anchor_output = model(
            batch["anchor"], dropout_rate=ANCHOR_DROPOUT
        )
        positive_output = model(
            batch["positive"], dropout_rate=POSITIVE_DROPOUT
        )
        negative_output = model(
            batch["negative"], dropout_rate=NEGATIVE_DROPOUT
        )
        quantities = cosine_triplet_quantities(
            anchor_output["embedding_noisy"],
            positive_output["embedding_noisy"],
            negative_output["embedding_noisy"],
            margin,
        )
        loss = quantities["loss"]
        check_finite_batch("loss", loss)
        loss.backward()
        (
            sentence_gradient_count,
            reshape_gradient_norm,
            reshape_has_nonzero_gradient,
            _reshape_gradient_tensor_count,
        ) = verify_gradients(model)
        active_triplet_count = int(
            quantities["active"].detach().sum().item()
        )
        validate_active_gradient_relationship(
            active_triplet_count,
            reshape_has_nonzero_gradient,
        )

        batch_size = int(anchor_output["embedding_noisy"].shape[0])
        if batch_size <= 0:
            raise RuntimeError("Encountered an empty training batch.")
        diagnostic_tensors = {
            "loss": quantities["per_sample_loss"],
            "positive_similarity_mean": quantities["positive_similarity"],
            "negative_similarity_mean": quantities["negative_similarity"],
            "similarity_gap_mean": quantities["similarity_gap"],
            "active_triplet_ratio": quantities["active"].float(),
            "margin_satisfied_ratio": quantities["margin_satisfied"].float(),
            "anchor_clean_norm_mean": torch.linalg.vector_norm(
                anchor_output["embedding_clean"], dim=-1
            ),
            "positive_clean_norm_mean": torch.linalg.vector_norm(
                positive_output["embedding_clean"], dim=-1
            ),
            "negative_clean_norm_mean": torch.linalg.vector_norm(
                negative_output["embedding_clean"], dim=-1
            ),
            "anchor_noisy_norm_mean": torch.linalg.vector_norm(
                anchor_output["embedding_noisy"], dim=-1
            ),
            "positive_noisy_norm_mean": torch.linalg.vector_norm(
                positive_output["embedding_noisy"], dim=-1
            ),
            "negative_noisy_norm_mean": torch.linalg.vector_norm(
                negative_output["embedding_noisy"], dim=-1
            ),
        }
        for name, tensor in diagnostic_tensors.items():
            detached = tensor.detach()
            check_finite_batch(name, detached)
            weighted_sums[name] += float(detached.double().sum().item())
        # This is the batch gradient norm, weighted by the current batch size.
        weighted_sums["reshape_gradient_norm_mean"] += (
            reshape_gradient_norm * batch_size
        )
        weighted_sums["sentence_encoder_gradient_count"] += (
            sentence_gradient_count * batch_size
        )
        sample_count += batch_size
        active_triplet_count_total += active_triplet_count
        total_batch_count += 1
        if reshape_has_nonzero_gradient:
            nonzero_gradient_batch_count += 1
        else:
            zero_gradient_batch_count += 1
        optimizer.step()

    if sample_count == 0:
        raise RuntimeError("Training DataLoader produced no samples.")
    metrics = {
        name: value / sample_count
        for name, value in weighted_sums.items()
    }
    if not 0.0 <= metrics["active_triplet_ratio"] <= 1.0:
        raise RuntimeError("active_triplet_ratio is outside [0, 1].")
    if not 0.0 <= metrics["margin_satisfied_ratio"] <= 1.0:
        raise RuntimeError("margin_satisfied_ratio is outside [0, 1].")
    expected_gap = (
        metrics["positive_similarity_mean"]
        - metrics["negative_similarity_mean"]
    )
    if not np.isclose(metrics["similarity_gap_mean"], expected_gap):
        raise RuntimeError("Weighted similarity-gap accounting is inconsistent.")
    if (
        active_triplet_count_total > 0
        and nonzero_gradient_batch_count == 0
    ):
        raise RuntimeError(
            "Active triplets produced no non-zero MLPReshape gradient."
        )
    metrics["samples"] = sample_count
    metrics["total_batch_count"] = total_batch_count
    metrics["nonzero_gradient_batch_count"] = nonzero_gradient_batch_count
    metrics["zero_gradient_batch_count"] = zero_gradient_batch_count
    metrics["nonzero_gradient_batch_ratio"] = (
        nonzero_gradient_batch_count / total_batch_count
    )
    metrics["zero_gradient_batch_ratio"] = (
        zero_gradient_batch_count / total_batch_count
    )
    return metrics


def main() -> None:
    args = parse_args()
    validate_args(args)
    data_path = training_data_path(args)
    output_root = resolve_project_path(args.output_root)
    checkpoint_dir = prepare_output_directory(
        output_root,
        allow_overwrite=args.allow_overwrite,
    )
    saved_config = json_safe_config(args, data_path)
    config_path = checkpoint_dir / "training_config.json"
    with config_path.open("w", encoding="utf-8") as stream:
        json.dump(saved_config, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    dataset = TripletTextDataset(data_path)
    set_seed(BASELINE_INITIALIZATION_SEED)
    model = RoCRModel(
        model_path=DEFAULT_MODEL_PATH,
        embedding_dim=args.embedding_dim,
        precision=args.precision,
        device_name=args.device_name,
        device_variation_sigma=args.device_variation_sigma,
        device=args.device,
    )
    freeze_sentence_encoder(model)
    freeze_audit = frozen_state_audit(model)
    if (
        freeze_audit["sentence_encoder_parameter_count"]
        != freeze_audit["frozen_sentence_encoder_parameter_count"]
    ):
        raise RuntimeError("Sentence Encoder freeze audit failed.")
    if freeze_audit["trainable_parameter_count"] != freeze_audit[
        "reshape_parameter_count"
    ]:
        raise RuntimeError("Only MLPReshape may remain trainable.")
    sentence_encoder_sha256_before = state_dict_sha256(model.sentence_encoder)

    optimizer = AdamW(model.reshape_module.parameters(), lr=args.lr)
    set_seed(args.seed)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )
    training_log: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        epoch_metrics = train_one_epoch(
            model,
            dataloader,
            optimizer,
            args.margin,
        )
        entry: dict[str, float | int] = {
            "epoch": epoch,
            **epoch_metrics,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        current_sentence_encoder_sha256 = state_dict_sha256(
            model.sentence_encoder
        )
        if current_sentence_encoder_sha256 != sentence_encoder_sha256_before:
            raise RuntimeError(
                "Frozen Sentence Encoder state changed during CDI training; "
                "checkpoint will not be written."
            )
        checkpoint_path = checkpoint_dir / f"epoch_{epoch}.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": entry["loss"],
                "config": saved_config,
                "freeze_audit": freeze_audit,
                "sentence_encoder_sha256_before": (
                    sentence_encoder_sha256_before
                ),
                "training_metrics": entry,
            },
            checkpoint_path,
        )
        training_log.append(entry)
        print(json.dumps(entry, ensure_ascii=False))

    sentence_encoder_sha256_after = state_dict_sha256(model.sentence_encoder)
    if sentence_encoder_sha256_after != sentence_encoder_sha256_before:
        raise RuntimeError(
            "Frozen Sentence Encoder state changed during CDI training."
        )

    log_payload = {
        "freeze_audit": freeze_audit,
        "sentence_encoder_sha256_before": sentence_encoder_sha256_before,
        "sentence_encoder_sha256_after": sentence_encoder_sha256_after,
        "sentence_encoder_unchanged": True,
        "epochs": training_log,
    }
    log_path = checkpoint_dir / "training_log.json"
    with log_path.open("w", encoding="utf-8") as stream:
        json.dump(log_payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
