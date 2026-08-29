import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel


INPUT_PATH = Path("data/movie/triplets/movie_cde_triplets_k5.json")
OUTPUT_PATH = Path("data/movie/embeddings/movie_cde_embedding_triplets_k5.pt")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

BATCH_SIZE = 32
MAX_LENGTH = 128

POSITIVE_DROPOUT = 0.1
NEGATIVE_DROPOUT = 0.9


def set_dropout_rate(model, dropout_rate):
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = dropout_rate


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * mask, dim=1) / torch.clamp(
        mask.sum(dim=1),
        min=1e-9
    )


@torch.no_grad()
def encode_texts(model, tokenizer, texts, dropout_rate):
    set_dropout_rate(model, dropout_rate)
    model.train()

    all_embeddings = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[start:start + BATCH_SIZE]

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        encoded = {k: v.to(DEVICE) for k, v in encoded.items()}

        outputs = model(**encoded)

        embeddings = mean_pooling(outputs, encoded["attention_mask"])
        embeddings = F.normalize(embeddings, p=2, dim=1)

        all_embeddings.append(embeddings.cpu())

    return torch.cat(all_embeddings, dim=0)


def main():
    print("Loading CDE triplets...")

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        triplets = json.load(f)

    print(f"Loaded triplets: {len(triplets)}")

    anchor_texts = [x["anchor"] for x in triplets]
    positive_texts = [x["positive"] for x in triplets]
    negative_texts = [x["negative"] for x in triplets]

    print("Loading sentence embedding model...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.to(DEVICE)

    print(f"Model loaded on: {DEVICE}")

    print("Generating anchor embeddings, dropout=0...")
    anchor_embeddings = encode_texts(
        model,
        tokenizer,
        anchor_texts,
        dropout_rate=0.0
    )

    print("Generating positive embeddings, dropout=0.1...")
    positive_embeddings = encode_texts(
        model,
        tokenizer,
        positive_texts,
        dropout_rate=POSITIVE_DROPOUT
    )

    print("Generating negative embeddings, dropout=0.9...")
    negative_embeddings = encode_texts(
        model,
        tokenizer,
        negative_texts,
        dropout_rate=NEGATIVE_DROPOUT
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "anchor": anchor_embeddings,
            "positive": positive_embeddings,
            "negative": negative_embeddings,
            "metadata": {
                "source": "Movie-CDE",
                "k": 5,
                "model": MODEL_NAME,
                "positive_dropout": POSITIVE_DROPOUT,
                "negative_dropout": NEGATIVE_DROPOUT,
                "embedding_dim": anchor_embeddings.shape[1]
            }
        },
        OUTPUT_PATH
    )

    print()
    print("Saved embedding triplets:")
    print(OUTPUT_PATH)
    print()
    print("Anchor shape:", anchor_embeddings.shape)
    print("Positive shape:", positive_embeddings.shape)
    print("Negative shape:", negative_embeddings.shape)


if __name__ == "__main__":
    main()