import os
import sys
import json
from pathlib import Path

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(
            os.path.dirname(
                os.path.abspath(__file__)
            )
        )
    )
)

import torch
import torch.nn.functional as F

from transformers import AutoTokenizer
from src.strict.rocr_model import RoCREndToEndModel


# =====================================
# Config
# =====================================

TRIPLET_PATH = Path(
    "data/movie/triplets/movie_cde_triplets_clean_k5.json"
)

BASE_MODEL_NAME = "pretrained_models/all-MiniLM-L6-v2"

DEVICE = "cuda" if torch.cuda.is_available() else (
    "mps" if torch.backends.mps.is_available() else "cpu"
)

INPUT_DIM = 384
TARGET_DIM = 64
PRECISION = "int8"

MAX_LENGTH = 128
NUM_TEXTS = 20
NUM_REPEAT = 5


# =====================================
# Tokenization
# =====================================

def tokenize(tokenizer, texts):
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    return {
        key: value.to(DEVICE)
        for key, value in encoded.items()
    }


# =====================================
# Cosine Matrix
# =====================================

def pairwise_cosine(embeddings):
    embeddings = F.normalize(
        embeddings,
        p=2,
        dim=1
    )

    sim = torch.matmul(
        embeddings,
        embeddings.T
    )

    return sim


# =====================================
# Main
# =====================================

def main():
    print(f"Device: {DEVICE}")

    with open(
        TRIPLET_PATH,
        "r",
        encoding="utf-8"
    ) as f:
        triplets = json.load(f)

    texts = []

    seen = set()

    for item in triplets:
        text = item["anchor"]

        if text not in seen:
            texts.append(text)
            seen.add(text)

        if len(texts) >= NUM_TEXTS:
            break

    print(f"Texts used: {len(texts)}")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_NAME
    )

    model = RoCREndToEndModel(
        base_model_name=BASE_MODEL_NAME,
        input_dim=INPUT_DIM,
        target_dim=TARGET_DIM,
        precision=PRECISION
    )

    model.to(DEVICE)

    encoded = tokenize(
        tokenizer,
        texts
    )

    # =====================================
    # Case 1: dropout = 0.0, eval mode
    # Expected: embeddings identical
    # =====================================

    print()
    print("=" * 80)
    print("Case 1: dropout=0.0, model.eval()")
    print("=" * 80)

    model.eval()

    emb_list = []

    with torch.no_grad():
        for _ in range(NUM_REPEAT):
            emb = model.encode_texts(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                dropout_rate=0.0
            )

            emb_list.append(
                emb.detach().cpu()
            )

    stacked = torch.stack(
        emb_list,
        dim=0
    )

    diff = (
        stacked[0] - stacked[1]
    ).abs().max().item()

    print(f"Max absolute difference between run 1 and 2: {diff:.10f}")

    # =====================================
    # Case 2: dropout = 0.1, eval mode
    # Expected: still identical, because eval disables dropout
    # =====================================

    print()
    print("=" * 80)
    print("Case 2: dropout=0.1, model.eval()")
    print("=" * 80)

    model.eval()

    emb_list = []

    with torch.no_grad():
        for _ in range(NUM_REPEAT):
            emb = model.encode_texts(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                dropout_rate=0.1
            )

            emb_list.append(
                emb.detach().cpu()
            )

    stacked = torch.stack(
        emb_list,
        dim=0
    )

    diff = (
        stacked[0] - stacked[1]
    ).abs().max().item()

    print(f"Max absolute difference between run 1 and 2: {diff:.10f}")

    # =====================================
    # Case 3: dropout = 0.1, model.train()
    # Expected: embeddings different
    # =====================================

    print()
    print("=" * 80)
    print("Case 3: dropout=0.1, model.train()")
    print("=" * 80)

    model.train()

    emb_list = []

    with torch.no_grad():
        for _ in range(NUM_REPEAT):
            emb = model.encode_texts(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                dropout_rate=0.1
            )

            emb_list.append(
                emb.detach().cpu()
            )

    stacked = torch.stack(
        emb_list,
        dim=0
    )

    diff = (
        stacked[0] - stacked[1]
    ).abs().max().item()

    print(f"Max absolute difference between run 1 and 2: {diff:.10f}")

    per_text_sims = []

    for text_idx in range(len(texts)):
        reps = stacked[:, text_idx, :]

        sim = pairwise_cosine(
            reps
        )

        values = []

        for i in range(NUM_REPEAT):
            for j in range(i + 1, NUM_REPEAT):
                values.append(
                    sim[i, j].item()
                )

        per_text_sims.append(values)

    all_values = [
        v
        for values in per_text_sims
        for v in values
    ]

    print()
    print("Dropout=0.1 train-mode repeated forward cosine:")
    print(f"Mean cosine: {sum(all_values) / len(all_values):.6f}")
    print(f"Min cosine : {min(all_values):.6f}")
    print(f"Max cosine : {max(all_values):.6f}")

    print()
    print("Example text:")
    print(texts[0])

    print()
    print("Interpretation:")
    print("- If Case 3 max diff > 0, dropout is active.")
    print("- If Case 3 mean cosine is close to but below 1.0, SimCSE-style variation exists.")
    print("- If Case 3 mean cosine is exactly 1.0, dropout is not working.")


if __name__ == "__main__":
    main()
