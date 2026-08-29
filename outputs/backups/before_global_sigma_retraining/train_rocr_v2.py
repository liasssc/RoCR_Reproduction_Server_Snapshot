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
LOG_PATH = ROOT / "logs/rocr_training_log.json"
CHECKPOINT_DIR = ROOT / "outputs/checkpoints"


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
    return parser.parse_args()


def train_one_epoch(
    model: RoCRModel,
    dataloader: DataLoader[Any],
    optimizer: AdamW,
    margin: float,
) -> float:
    model.train()
    total_loss = 0.0
    batch_count = 0
    for batch in tqdm(dataloader,desc="Training",leave=False,):
        optimizer.zero_grad(set_to_none=True)
        anchor = model(batch["anchor"], dropout_rate=0.0)["embedding_noisy"]
        positive = model(batch["positive"], dropout_rate=0.1)["embedding_noisy"]
        negative = model(batch["negative"], dropout_rate=0.9)["embedding_noisy"]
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
    set_seed(args.seed)
    dataset = TripletTextDataset(DATA_PATHS[args.mode])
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
        loss = train_one_epoch(model, dataloader, optimizer, args.margin)
        checkpoint_dir = CHECKPOINT_DIR / args.mode
        checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True,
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
                "config": vars(args),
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

    config_path = ROOT / "outputs/training_config.json"

    with config_path.open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(
            vars(args),
            stream,
            ensure_ascii=False,
            indent=2,
        )

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("w", encoding="utf-8") as stream:
        json.dump(training_log, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
