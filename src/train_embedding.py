import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn import TripletMarginLoss
from transformers import AutoTokenizer, AutoModel


# =====================================
# Config
# =====================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# CDI_PATH = "data/triplets/cdi_triplets.json"
# CDE_PATH = "data/triplets/cde_triplets.json"

MIPS_PATH = "data/triplets/mips_triplets.json"


# OUTPUT_DIR = "models/rocr_embedding_v1"
# 将训练数据规模扩大后的训练结果另存
# OUTPUT_DIR = "models/rocr_embedding_cde20000_v1"
# 更改为MIPS的对应的question的训练数据的存储位置，不覆盖原来的训练数据
OUTPUT_DIR = "models/rocr_embedding_mips_v1"

MAX_MIPS_SAMPLES = 5000   # 与构造时的 NUM_SAMPLES 一致即可

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

BATCH_SIZE = 4
EPOCHS = 1
LEARNING_RATE = 2e-5

POSITIVE_DROPOUT = 0.1
CDI_NEGATIVE_DROPOUT = 0.9
CDE_NEGATIVE_DROPOUT = 0.0

# MAX_CDI_SAMPLES = 1000
# MAX_CDE_SAMPLES = 5000
# 扩大训练数据规模至20000
# MAX_CDE_SAMPLES = 20000

MAX_LENGTH = 128

RANDOM_SEED = 42

PRINT_EVERY = 20

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# =====================================
# Helper: Set Dropout Rate
# =====================================

def set_dropout_rate(model, dropout_rate):
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = dropout_rate


# =====================================
# Mean Pooling
# =====================================

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state

    input_mask_expanded = (
        attention_mask
        .unsqueeze(-1)
        .expand(token_embeddings.size())
        .float()
    )

    summed = torch.sum(
        token_embeddings * input_mask_expanded,
        dim=1
    )

    counts = torch.clamp(
        input_mask_expanded.sum(dim=1),
        min=1e-9
    )

    return summed / counts


# =====================================
# Encode Texts With Specific Dropout
# =====================================

def encode_with_dropout(
    model,
    tokenizer,
    texts,
    dropout_rate,
    device
):
    set_dropout_rate(
        model,
        dropout_rate
    )

    model.train()

    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    encoded = {
        key: value.to(device)
        for key, value in encoded.items()
    }

    outputs = model(**encoded)

    embeddings = mean_pooling(
        outputs,
        encoded["attention_mask"]
    )

    embeddings = torch.nn.functional.normalize(
        embeddings,
        p=2,
        dim=1
    )

    return embeddings


# =====================================
# Encode Negative Batch by Source
# =====================================

def encode_negative_batch(
    model,
    tokenizer,
    negative_texts,
    sources,
    device
):
    batch_size = len(negative_texts)

    negative_embeddings = [None] * batch_size

    cdi_indices = []
    cdi_texts = []

    cde_indices = []
    cde_texts = []

    for idx, (text, source) in enumerate(
        zip(negative_texts, sources)
    ):
        if source == "CDI":
            cdi_indices.append(idx)
            cdi_texts.append(text)
        else:
            cde_indices.append(idx)
            cde_texts.append(text)

    if len(cdi_texts) > 0:
        cdi_embeddings = encode_with_dropout(
            model=model,
            tokenizer=tokenizer,
            texts=cdi_texts,
            dropout_rate=CDI_NEGATIVE_DROPOUT,
            device=device
        )

        for local_idx, original_idx in enumerate(cdi_indices):
            negative_embeddings[original_idx] = cdi_embeddings[local_idx]

    if len(cde_texts) > 0:
        cde_embeddings = encode_with_dropout(
            model=model,
            tokenizer=tokenizer,
            texts=cde_texts,
            dropout_rate=CDE_NEGATIVE_DROPOUT,
            device=device
        )

        for local_idx, original_idx in enumerate(cde_indices):
            negative_embeddings[original_idx] = cde_embeddings[local_idx]

    negative_embeddings = torch.stack(
        negative_embeddings,
        dim=0
    )

    return negative_embeddings


# =====================================
# Load Triplets
# =====================================

# print("Loading triplets...")
#
# with open(CDI_PATH, "r", encoding="utf-8") as f:
#     cdi_data = json.load(f)
#
# with open(CDE_PATH, "r", encoding="utf-8") as f:
#     cde_data = json.load(f)
#
# cdi_data = cdi_data[:MAX_CDI_SAMPLES]
# cde_data = cde_data[:MAX_CDE_SAMPLES]
#
# for item in cdi_data:
#     item["source"] = "CDI"
#
# for item in cde_data:
#     item["source"] = "CDE"
#
# triplets = cdi_data + cde_data
#
# random.shuffle(triplets)
#
# print(f"CDI samples: {len(cdi_data)}")
# print(f"CDE samples: {len(cde_data)}")
# print(f"Total samples: {len(triplets)}")

# 契合MIPS训练的数据集
# start
print("Loading MIPS-aligned triplets...")

with open(MIPS_PATH, "r", encoding="utf-8") as f:
    triplets = json.load(f)

triplets = triplets[:MAX_MIPS_SAMPLES]

for item in triplets:
    item["source"] = "MIPS"

random.shuffle(triplets)

print(f"MIPS samples: {len(triplets)}")
# end

# =====================================
# Dataset
# =====================================

class TripletDataset(Dataset):

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]

        return {
            "anchor": sample["anchor"],
            "positive": sample["positive"],
            "negative": sample["negative"],
            "source": sample["source"]
        }


def collate_fn(batch):
    return {
        "anchor": [item["anchor"] for item in batch],
        "positive": [item["positive"] for item in batch],
        "negative": [item["negative"] for item in batch],
        "source": [item["source"] for item in batch]
    }


dataset = TripletDataset(triplets)

dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)


# =====================================
# Load Model
# =====================================

print("Loading embedding model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModel.from_pretrained(MODEL_NAME)

model.to(DEVICE)

print(f"Model loaded on device: {DEVICE}")


# =====================================
# Loss and Optimizer
# =====================================

loss_fn = TripletMarginLoss(
    margin=1.0,
    p=2
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# =====================================
# Training Loop
# =====================================

print("Start training...")

global_step = 0

for epoch in range(EPOCHS):

    total_loss = 0.0

    for step, batch in enumerate(dataloader):

        optimizer.zero_grad(
            set_to_none=True
        )

        anchor_texts = batch["anchor"]
        positive_texts = batch["positive"]
        negative_texts = batch["negative"]
        sources = batch["source"]

        anchor_embeddings = encode_with_dropout(
            model=model,
            tokenizer=tokenizer,
            texts=anchor_texts,
            dropout_rate=0.0,
            device=DEVICE
        )

        positive_embeddings = encode_with_dropout(
            model=model,
            tokenizer=tokenizer,
            texts=positive_texts,
            dropout_rate=POSITIVE_DROPOUT,
            device=DEVICE
        )

        negative_embeddings = encode_negative_batch(
            model=model,
            tokenizer=tokenizer,
            negative_texts=negative_texts,
            sources=sources,
            device=DEVICE
        )

        loss = loss_fn(
            anchor_embeddings,
            positive_embeddings,
            negative_embeddings
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        global_step += 1

        if step % PRINT_EVERY == 0:
            print(
                f"Epoch {epoch + 1} | "
                f"Step {step} | "
                f"Loss {loss.item():.4f}"
            )

        del anchor_embeddings
        del positive_embeddings
        del negative_embeddings
        del loss

        if DEVICE == "mps":
            torch.mps.empty_cache()

    avg_loss = total_loss / len(dataloader)

    print()
    print(f"Epoch {epoch + 1} finished")
    print(f"Average loss: {avg_loss:.4f}")
    print()


# =====================================
# Save Model
# =====================================

Path(OUTPUT_DIR).mkdir(
    parents=True,
    exist_ok=True
)

model.save_pretrained(OUTPUT_DIR)

tokenizer.save_pretrained(OUTPUT_DIR)

print("Training finished")
print(f"Model saved to: {OUTPUT_DIR}")