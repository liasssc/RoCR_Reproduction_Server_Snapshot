"""Unified RoCR v2 training entry point for CDE and CDI triplets."""

from __future__ import annotations

import argparse
import json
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


def contrastive_triplet_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    positive_similarity = F.cosine_similarity(anchor, positive, dim=-1)
    negative_similarity = F.cosine_similarity(anchor, negative, dim=-1)
    return F.relu(margin - positive_similarity + negative_similarity).mean()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RoCR v2.")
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


def train_one_epoch(
    model: RoCRModel,
    dataloader: DataLoader[Any],
    optimizer: AdamW,
    margin: float,
    mode: str,
) -> float:
    dropouts = dropout_config(mode)
    model.train()
    total_loss = 0.0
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
        loss = contrastive_triplet_loss(anchor, positive, negative, margin)
        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError("Training loss is not finite.")
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach().item())
        batch_count += 1
    if batch_count == 0:
        raise RuntimeError("Training DataLoader produced no batches.")
    return total_loss / batch_count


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
        loss = train_one_epoch(
            model,
            dataloader,
            optimizer,
            args.margin,
            args.mode,
        )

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
            "loss": loss,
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
