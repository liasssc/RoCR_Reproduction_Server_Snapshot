"""Generate clean/noisy RoCR embeddings for CDE/CDI test sets."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from tqdm import tqdm

from models.rocr_model import DEFAULT_MODEL_PATH, RoCRModel


ROOT = Path(__file__).resolve().parents[1]

CDE_TEST_PATH = (
    ROOT
    / "data/profile_candidate/movielens_cde_label_source_test.json"
)
CDE_PROFILE_PATH = (
    ROOT
    / "data/profile/movielens_cde_profile.json"
)
CDI_TEST_PATH = (
    ROOT
    / "data/profile_candidate/dblp_cdi_sampled_test.json"
)

CHECKPOINT_PATHS = {
    "cde": ROOT / "outputs/checkpoints/cde/epoch_10.pt",
    "cdi": ROOT / "outputs/checkpoints/cdi/epoch_10.pt",
}

OUTPUT_DIR = ROOT / "data/embeddings"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate RoCR clean/noisy evaluation embeddings."
    )
    parser.add_argument(
        "--mode",
        choices=("cde", "cdi"),
        required=True,
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint override.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Example: cuda or cpu. Defaults to CUDA when available.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def load_cde_test_records() -> tuple[list[str], list[str]]:
    test_records = load_json(CDE_TEST_PATH)
    profile_records = load_json(CDE_PROFILE_PATH)

    if not isinstance(test_records, list):
        raise TypeError("CDE test JSON root must be a list.")

    if not isinstance(profile_records, list):
        raise TypeError("CDE profile JSON root must be a list.")

    profile_map: dict[str, str] = {}

    for index, record in enumerate(profile_records):
        if not isinstance(record, dict):
            raise TypeError(
                f"Invalid CDE profile record at index {index}."
            )

        movie_id = record.get("movie_id")
        content = record.get("content")

        if movie_id in (None, ""):
            raise ValueError(
                f"CDE profile record {index} has empty movie_id."
            )

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"CDE profile record {index} has invalid content."
            )

        profile_map[str(movie_id)] = content

    ids: list[str] = []
    texts: list[str] = []
    missing: list[str] = []

    for index, record in enumerate(test_records):
        if not isinstance(record, dict):
            raise TypeError(
                f"Invalid CDE test record at index {index}."
            )

        movie_id = str(record.get("movie_id", "")).strip()

        if not movie_id:
            raise ValueError(
                f"CDE test record {index} has empty movie_id."
            )

        content = profile_map.get(movie_id)

        if content is None:
            missing.append(movie_id)
            continue

        ids.append(movie_id)
        texts.append(content)

    if missing:
        raise RuntimeError(
            "CDE test/profile matching failed. "
            f"Missing {len(missing)} movie IDs. "
            f"First missing IDs: {missing[:20]}"
        )

    if len(ids) != len(test_records):
        raise RuntimeError(
            "CDE evaluation record count changed unexpectedly."
        )

    return ids, texts


def load_cdi_test_records() -> tuple[list[str], list[str]]:
    records = load_json(CDI_TEST_PATH)

    if not isinstance(records, list):
        raise TypeError("CDI test JSON root must be a list.")

    ids: list[str] = []
    texts: list[str] = []

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(
                f"Invalid CDI test record at index {index}."
            )

        content = record.get("content")

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"CDI test record {index} has invalid content."
            )

        # The sampled CDI test data has no explicit ID, so preserve
        # its stable JSON-array position as the evaluation record ID.
        ids.append(str(index))
        texts.append(content)

    return ids, texts


def load_rocr_model(
    checkpoint_path: Path,
    device: str | None,
) -> tuple[RoCRModel, dict]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint root must be a dictionary.")

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain model_state_dict."
        )

    config = checkpoint.get("config", {})

    embedding_dim = int(
        config.get("embedding_dim", 64)
    )
    precision = str(
        config.get("precision", "int8")
    )
    device_name = str(
        config.get("device_name", "FeFET2")
    )
    device_variation_sigma = config.get(
        "device_variation_sigma",
        None,
    )

    model = RoCRModel(
        model_path=DEFAULT_MODEL_PATH,
        embedding_dim=embedding_dim,
        precision=precision,
        device_name=device_name,
        device_variation_sigma=device_variation_sigma,
        device=device,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    return model, config


@torch.inference_mode()
def generate_embeddings(
    model: RoCRModel,
    texts: Sequence[str],
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    clean_batches: list[torch.Tensor] = []
    noisy_batches: list[torch.Tensor] = []

    for start in tqdm(
        range(0, len(texts), batch_size),
        desc="Generating embeddings",
    ):
        batch_texts = texts[start:start + batch_size]

        # Evaluation uses dropout=0.0.
        # Device variation remains active inside RoCRModel.forward().
        output = model(
            batch_texts,
            dropout_rate=0.0,
        )

        clean = output["embedding_clean"]
        noisy = output["embedding_noisy"]

        if clean.ndim != 2 or noisy.ndim != 2:
            raise RuntimeError(
                "Generated embeddings must be rank-2 tensors."
            )

        if clean.shape != noisy.shape:
            raise RuntimeError(
                "Clean/noisy embedding shapes do not match."
            )

        if not torch.isfinite(clean).all():
            raise RuntimeError(
                "Clean embeddings contain non-finite values."
            )

        if not torch.isfinite(noisy).all():
            raise RuntimeError(
                "Noisy embeddings contain non-finite values."
            )

        clean_batches.append(
            clean.detach().cpu()
        )
        noisy_batches.append(
            noisy.detach().cpu()
        )

    if not clean_batches:
        raise RuntimeError(
            "No embeddings were generated."
        )

    return (
        torch.cat(clean_batches, dim=0),
        torch.cat(noisy_batches, dim=0),
    )


def save_embedding_file(
    path: Path,
    embeddings: torch.Tensor,
    ids: list[str],
    mode: str,
    embedding_type: str,
    seed: int,
    checkpoint_path: Path,
    config: dict,
) -> None:
    torch.save(
        {
            "embeddings": embeddings,
            "ids": ids,
            "metadata": {
                "mode": mode,
                "split": "test",
                "embedding_type": embedding_type,
                "seed": seed,
                "checkpoint": str(checkpoint_path),
                "record_count": len(ids),
                "embedding_shape": list(embeddings.shape),
                "embedding_dim": embeddings.shape[-1],
                "device_name": config.get(
                    "device_name",
                    "FeFET2",
                ),
                "precision": config.get(
                    "precision",
                    "int8",
                ),
                "device_variation_sigma": config.get(
                    "device_variation_sigma",
                    None,
                ),
                "dropout_rate": 0.0,
            },
        },
        path,
    )


def main() -> None:
    args = parse_args()

    set_seed(args.seed)

    if args.mode == "cde":
        ids, texts = load_cde_test_records()
    else:
        ids, texts = load_cdi_test_records()

    checkpoint_path = (
        Path(args.checkpoint).expanduser().resolve()
        if args.checkpoint is not None
        else CHECKPOINT_PATHS[args.mode]
    )

    print(f"Mode: {args.mode}")
    print(f"Test records: {len(texts)}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Random seed: {args.seed}")

    model, config = load_rocr_model(
        checkpoint_path=checkpoint_path,
        device=args.device,
    )

    print(f"Model device: {model.current_device}")

    clean_embeddings, noisy_embeddings = generate_embeddings(
        model=model,
        texts=texts,
        batch_size=args.batch_size,
    )

    if clean_embeddings.shape[0] != len(ids):
        raise RuntimeError(
            "Clean embedding count does not match test records."
        )

    if noisy_embeddings.shape[0] != len(ids):
        raise RuntimeError(
            "Noisy embedding count does not match test records."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    clean_path = (
        OUTPUT_DIR
        / f"{args.mode}_test_clean.pt"
    )

    noisy_path = (
        OUTPUT_DIR
        / f"{args.mode}_test_noisy_seed{args.seed}.pt"
    )

    save_embedding_file(
        path=clean_path,
        embeddings=clean_embeddings,
        ids=ids,
        mode=args.mode,
        embedding_type="clean",
        seed=args.seed,
        checkpoint_path=checkpoint_path,
        config=config,
    )

    save_embedding_file(
        path=noisy_path,
        embeddings=noisy_embeddings,
        ids=ids,
        mode=args.mode,
        embedding_type="noisy",
        seed=args.seed,
        checkpoint_path=checkpoint_path,
        config=config,
    )

    print()
    print("Embedding generation complete.")
    print(
        "Clean shape:",
        tuple(clean_embeddings.shape),
    )
    print(
        "Noisy shape:",
        tuple(noisy_embeddings.shape),
    )
    print("Clean output:", clean_path)
    print("Noisy output:", noisy_path)


if __name__ == "__main__":
    main()
