"""Euclidean-loss control version of ``train_rocr_v2.py``.

This independent script uses unnormalized, non-squared Euclidean distances.
It does not overwrite or alter the original cosine-loss training script.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from models.rocr_model import DEFAULT_MODEL_PATH, RoCRModel


ROOT = Path(__file__).resolve().parents[1]
DATA_PATHS = {
    "cde": ROOT / "data/triplets/cde_triplets_train.json",
    "cdi": ROOT / "data/triplets/cdi_triplets_train.json",
}
DEFAULT_OUTPUT_ROOT = Path("outputs/checkpoints")
ANCHOR_DROPOUT = 0.0
POSITIVE_DROPOUT = 0.1
NEGATIVE_DROPOUT_BY_MODE = {
    "cde": 0.0,
    "cdi": 0.9,
}


class TripletTextDataset(Dataset[dict[str, str]]):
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
                raise ValueError(f"Invalid triplet at index {index}.")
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


def euclidean_triplet_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    margin: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return mean loss and per-sample quantities from the same forward pass."""
    positive_distance = torch.linalg.vector_norm(
        anchor - positive,
        ord=2,
        dim=-1,
    )
    negative_distance = torch.linalg.vector_norm(
        anchor - negative,
        ord=2,
        dim=-1,
    )
    margin_expression = positive_distance - negative_distance + margin
    per_sample_loss = F.relu(margin_expression)
    loss = per_sample_loss.mean()
    return loss, {
        "positive_distance": positive_distance,
        "negative_distance": negative_distance,
        "margin_expression": margin_expression,
        "per_sample_loss": per_sample_loss,
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train RoCR v2 Euclidean-loss control experiment."
    )
    parser.add_argument("--mode", choices=("cde", "cdi"), default="cde")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--precision", default="int8")
    parser.add_argument("--device_name", default="FeFET2")
    parser.add_argument("--device_variation_sigma", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data_path",
        type=Path,
        default=None,
        help=(
            "Optional triplet JSON path overriding the mode default; relative "
            "paths are resolved from the project root."
        ),
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=(
            "Checkpoint root. Relative paths are resolved from the project "
            "root."
        ),
    )
    parser.add_argument(
        "--allow_overwrite",
        action="store_true",
        help="Allow replacing epoch checkpoints in the selected mode directory.",
    )
    return parser.parse_args()


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def dropout_config(mode: str) -> dict[str, float]:
    try:
        negative_dropout = NEGATIVE_DROPOUT_BY_MODE[mode]
    except KeyError as error:
        raise ValueError(f"Unsupported training mode: {mode}") from error
    return {
        "anchor_dropout": ANCHOR_DROPOUT,
        "positive_dropout": POSITIVE_DROPOUT,
        "negative_dropout": negative_dropout,
    }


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
    if (
        args.device_variation_sigma is not None
        and args.device_variation_sigma < 0
    ):
        raise ValueError("device_variation_sigma must be non-negative or None.")


def training_data_path(args: argparse.Namespace) -> Path:
    if args.data_path is None:
        return DATA_PATHS[args.mode]
    return resolve_project_path(args.data_path)


def json_safe_config(
    args: argparse.Namespace,
    data_path: Path,
) -> dict[str, Any]:
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(dropout_config(args.mode))
    config["output_root"] = str(resolve_project_path(args.output_root))
    config["data_path"] = str(data_path)
    config["dataset_path"] = str(data_path)
    config.update(
        {
            "loss_metric": "euclidean",
            "loss_formula": "relu(||a-p||_2 - ||a-n||_2 + margin)",
            "squared_euclidean": False,
            "normalize_before_loss": False,
            "reconstruction_loss": False,
        }
    )
    return config


def prepare_output_directory(
    output_root: Path,
    mode: str,
    *,
    allow_overwrite: bool,
) -> Path:
    mode_dir = output_root / mode
    existing_checkpoints = sorted(mode_dir.glob("epoch_*.pt"))
    if existing_checkpoints and not allow_overwrite:
        examples = ", ".join(path.name for path in existing_checkpoints[:5])
        raise FileExistsError(
            f"Refusing to overwrite existing checkpoints in {mode_dir}: "
            f"{examples}. Pass --allow_overwrite to proceed."
        )
    mode_dir.mkdir(parents=True, exist_ok=True)
    return mode_dir


def _require_finite(name: str, tensor: torch.Tensor) -> None:
    if not bool(torch.isfinite(tensor).all().item()):
        raise RuntimeError(f"Non-finite {name} detected during training.")


def train_one_epoch(
    model: RoCRModel,
    dataloader: DataLoader[Any],
    optimizer: AdamW,
    margin: float,
    mode: str,
) -> dict[str, float]:
    dropouts = dropout_config(mode)
    model.train()
    totals = {
        "loss": 0.0,
        "positive_distance": 0.0,
        "negative_distance": 0.0,
        "distance_gap": 0.0,
        "active_triplets": 0.0,
        "margin_satisfied": 0.0,
        "anchor_norm": 0.0,
        "positive_norm": 0.0,
        "negative_norm": 0.0,
    }
    sample_count = 0
    batch_count = 0
    for batch in tqdm(dataloader,desc="Training",leave=False,):
        optimizer.zero_grad(set_to_none=True)
        anchor = model(
            batch["anchor"],
            dropout_rate=dropouts["anchor_dropout"],
        )["embedding_noisy"]
        positive = model(
            batch["positive"],
            dropout_rate=dropouts["positive_dropout"],
        )["embedding_noisy"]
        negative = model(
            batch["negative"],
            dropout_rate=dropouts["negative_dropout"],
        )["embedding_noisy"]
        loss, quantities = euclidean_triplet_loss(
            anchor,
            positive,
            negative,
            margin,
        )
        anchor_norm = torch.linalg.vector_norm(anchor, ord=2, dim=-1)
        positive_norm = torch.linalg.vector_norm(positive, ord=2, dim=-1)
        negative_norm = torch.linalg.vector_norm(negative, ord=2, dim=-1)
        distance_gap = (
            quantities["negative_distance"] - quantities["positive_distance"]
        )
        finite_tensors = {
            "loss": loss,
            **quantities,
            "distance_gap": distance_gap,
            "anchor_norm": anchor_norm,
            "positive_norm": positive_norm,
            "negative_norm": negative_norm,
        }
        for name, tensor in finite_tensors.items():
            _require_finite(name, tensor)

        detached = {
            name: tensor.detach()
            for name, tensor in finite_tensors.items()
        }
        current_batch_size = int(anchor.shape[0])
        totals["loss"] += float(detached["per_sample_loss"].sum().item())
        totals["positive_distance"] += float(
            detached["positive_distance"].sum().item()
        )
        totals["negative_distance"] += float(
            detached["negative_distance"].sum().item()
        )
        totals["distance_gap"] += float(detached["distance_gap"].sum().item())
        totals["active_triplets"] += float(
            (detached["margin_expression"] > 0).sum().item()
        )
        totals["margin_satisfied"] += float(
            (
                detached["negative_distance"]
                >= detached["positive_distance"] + margin
            ).sum().item()
        )
        totals["anchor_norm"] += float(detached["anchor_norm"].sum().item())
        totals["positive_norm"] += float(
            detached["positive_norm"].sum().item()
        )
        totals["negative_norm"] += float(
            detached["negative_norm"].sum().item()
        )

        loss.backward()
        optimizer.step()
        sample_count += current_batch_size
        batch_count += 1

    if batch_count == 0 or sample_count == 0:
        raise RuntimeError("Training DataLoader produced no batches.")
    metrics = {
        "loss": totals["loss"] / sample_count,
        "positive_distance_mean": totals["positive_distance"] / sample_count,
        "negative_distance_mean": totals["negative_distance"] / sample_count,
        "distance_gap_mean": totals["distance_gap"] / sample_count,
        "active_triplet_ratio": totals["active_triplets"] / sample_count,
        "margin_satisfied_ratio": totals["margin_satisfied"] / sample_count,
        "anchor_norm_mean": totals["anchor_norm"] / sample_count,
        "positive_norm_mean": totals["positive_norm"] / sample_count,
        "negative_norm_mean": totals["negative_norm"] / sample_count,
    }
    for name, value in metrics.items():
        if not math.isfinite(value):
            raise RuntimeError(f"Non-finite epoch metric: {name}.")
    for name in ("active_triplet_ratio", "margin_satisfied_ratio"):
        if not 0.0 <= metrics[name] <= 1.0:
            raise RuntimeError(f"Invalid epoch ratio: {name}={metrics[name]}.")
    expected_gap = (
        metrics["negative_distance_mean"] - metrics["positive_distance_mean"]
    )
    if not math.isclose(
        metrics["distance_gap_mean"],
        expected_gap,
        rel_tol=1e-6,
        abs_tol=1e-7,
    ):
        raise RuntimeError("Aggregated distance gap is inconsistent.")
    return metrics


def main() -> None:
    args = parse_args()
    validate_args(args)
    output_root = resolve_project_path(args.output_root)
    data_path = training_data_path(args)
    checkpoint_dir = prepare_output_directory(
        output_root,
        args.mode,
        allow_overwrite=args.allow_overwrite,
    )
    saved_config = json_safe_config(args, data_path)
    config_path = checkpoint_dir / "training_config.json"
    with config_path.open("w", encoding="utf-8") as stream:
        json.dump(saved_config, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    set_seed(args.seed)
    dataset = TripletTextDataset(data_path)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )
    model = RoCRModel(
        model_path=DEFAULT_MODEL_PATH,
        embedding_dim=args.embedding_dim,
        precision=args.precision,
        device_name=args.device_name,
        device_variation_sigma=args.device_variation_sigma,
        device=args.device,
    )
    optimizer = AdamW(model.parameters(), lr=args.lr)
    training_log: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        epoch_metrics = train_one_epoch(
            model,
            dataloader,
            optimizer,
            args.margin,
            args.mode,
        )
        loss = epoch_metrics["loss"]

        checkpoint_path = (
            checkpoint_dir /
            f"epoch_{epoch}.pt"
        )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": loss,
                "config": saved_config,
            },
            checkpoint_path,
        )

        entry = {
            "epoch": epoch,
            **epoch_metrics,
            "learning_rate": args.lr,
        }
        training_log.append(entry)
        print(json.dumps(entry, ensure_ascii=False))

    log_path = checkpoint_dir / "training_log.json"
    with log_path.open("w", encoding="utf-8") as stream:
        json.dump(training_log, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
