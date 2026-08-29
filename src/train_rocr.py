"""Unified RoCR training entry point for CDE and CDI modes."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from cde_dataset import CDEEncoder, CDETextDataset
from cdi_dataset import CDIEncoder, CDITextDataset


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/all-MiniLM-L6-v2"
CDE_DATASET_PATH = ROOT / "data/triplets/content_triplets.json"
CDI_DATASET_PATH = ROOT / "data/triplets/cdi_content_records.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/rocr"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train RoCR with CDE or CDI data."
    )
    parser.add_argument("--mode", choices=("cde", "cdi"), required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs <= 0:
        raise ValueError("--epochs must be greater than zero.")
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be greater than zero.")
    if args.lr <= 0:
        raise ValueError("--lr must be greater than zero.")
    if args.margin < 0:
        raise ValueError("--margin must be non-negative.")


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def build_components(
    mode: str,
    device: torch.device,
) -> tuple[CDETextDataset | CDITextDataset, CDEEncoder | CDIEncoder, Path]:
    if mode == "cde":
        dataset_path = CDE_DATASET_PATH
        dataset = CDETextDataset(dataset_path)
        encoder = CDEEncoder(model_path=MODEL_PATH, device=device)
    elif mode == "cdi":
        dataset_path = CDI_DATASET_PATH
        dataset = CDITextDataset(dataset_path)
        encoder = CDIEncoder(model_path=MODEL_PATH, device=device)
    else:
        raise ValueError(f"Unsupported training mode: {mode}")

    if len(dataset) == 0:
        raise RuntimeError(f"{mode.upper()} dataset is empty: {dataset_path}")
    return dataset, encoder, dataset_path


LossCriterion = nn.TripletMarginLoss | Callable[
    [dict[str, torch.Tensor]], torch.Tensor
]


def _validate_encoder_output(
    output: dict[str, torch.Tensor],
) -> None:
    required = {
        "anchor_embedding",
        "positive_embedding",
        "negative_embedding",
    }
    if set(output) != required:
        raise ValueError(
            "Encoder output must contain exactly anchor, positive, and "
            "negative embeddings."
        )


def compute_cdi_contrastive_loss(
    output: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Pull the positive view close and push negative cosine toward zero."""
    _validate_encoder_output(output)
    anchor = output["anchor_embedding"]
    positive = output["positive_embedding"]
    negative = output["negative_embedding"]
    positive_loss = 1.0 - torch.nn.functional.cosine_similarity(
        anchor,
        positive,
        dim=-1,
    )
    negative_loss = torch.relu(
        torch.nn.functional.cosine_similarity(
            anchor,
            negative,
            dim=-1,
        )
    )
    loss = (positive_loss + negative_loss).mean()
    if not bool(torch.isfinite(loss).item()):
        raise RuntimeError("Encountered a non-finite CDI contrastive loss.")
    return loss


def build_criterion(mode: str, margin: float) -> LossCriterion:
    if mode == "cde":
        return nn.TripletMarginLoss(margin=margin)
    if mode == "cdi":
        return compute_cdi_contrastive_loss
    raise ValueError(f"Unsupported training mode: {mode}")


def compute_loss(
    output: dict[str, torch.Tensor],
    criterion: LossCriterion,
) -> torch.Tensor:
    _validate_encoder_output(output)
    if isinstance(criterion, nn.TripletMarginLoss):
        return criterion(
            output["anchor_embedding"],
            output["positive_embedding"],
            output["negative_embedding"],
        )
    return criterion(output)


def train_one_epoch(
    encoder: CDEEncoder | CDIEncoder,
    dataloader: DataLoader[Any],
    optimizer: AdamW,
    criterion: LossCriterion,
    *,
    max_batches: int | None = None,
) -> tuple[float, int]:
    encoder.train()
    total_loss = 0.0
    batch_count = 0

    for batch in dataloader:
        optimizer.zero_grad(set_to_none=True)
        output = encoder(batch)
        loss = compute_loss(output, criterion)
        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError("Encountered a non-finite training loss.")
        loss.backward()
        optimizer.step()

        total_loss += float(loss.detach().item())
        batch_count += 1
        if max_batches is not None and batch_count >= max_batches:
            break

    if batch_count == 0:
        raise RuntimeError("DataLoader produced no training batches.")
    return total_loss / batch_count, batch_count


def save_training_config(
    output_dir: Path,
    args: argparse.Namespace,
    dataset_path: Path,
    device: torch.device,
    loss_type: str,
) -> Path:
    config = {
        "mode": args.mode,
        "dataset_path": str(dataset_path),
        "model_path": str(MODEL_PATH),
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "margin": args.margin,
        "loss_type": loss_type,
        "epoch": args.epochs,
        "seed": args.seed,
        "device": str(device),
        "dry_run": args.dry_run,
    }
    config_path = output_dir / "training_config.json"
    with config_path.open("w", encoding="utf-8") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2)
    return config_path


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_random_seed(args.seed)
    device = resolve_device(args.device)

    dataset, encoder, dataset_path = build_components(args.mode, device)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )
    criterion = build_criterion(args.mode, args.margin)
    loss_type = (
        "triplet_margin" if args.mode == "cde" else "cosine_contrastive"
    )
    optimizer = AdamW(encoder.parameters(), lr=args.lr)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    save_training_config(output_dir, args, dataset_path, device, loss_type)

    if args.dry_run:
        loss, batch_count = train_one_epoch(
            encoder,
            dataloader,
            optimizer,
            criterion,
            max_batches=1,
        )
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "epoch": 1,
                    "loss": loss,
                    "batch_count": batch_count,
                    "dry_run": True,
                },
                ensure_ascii=False,
            )
        )
        return

    for epoch in range(1, args.epochs + 1):
        loss, batch_count = train_one_epoch(
            encoder,
            dataloader,
            optimizer,
            criterion,
        )
        checkpoint_path = output_dir / f"{args.mode}_epoch_{epoch}.pt"
        torch.save(encoder.state_dict(), checkpoint_path)
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "epoch": epoch,
                    "loss": loss,
                    "batch_count": batch_count,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
