import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from torch.nn import TripletMarginLoss
from transformers import AutoTokenizer, AutoModel


# =====================================
# Config
# =====================================

# BASE_MODEL_DIR = "models/rocr_embedding_v1"
# 用扩大训练规模后的训练数据来训练抗噪
# BASE_MODEL_DIR = "models/rocr_embedding_cde20000_v1"
# 基于MIPS的模型存储地方
BASE_MODEL_DIR = "models/rocr_embedding_mips_v1"

# 改为基于MIPS模型的抗噪训练，再是不用读区CDE和CDI数据
# CDI_PATH = "data/triplets/cdi_triplets.json"
# CDE_PATH = "data/triplets/cde_triplets.json"

# MIPS的三元组数据
MIPS_PATH = "data/triplets/mips_triplets.json"


# OUTPUT_DIR = "models/rocr_embedding_noise_aware_v1"
#修改后：noise-aware training 的压缩维度从 64 改到 128
# OUTPUT_DIR = "models/rocr_embedding_noise_aware_dim128_v1"
# 压缩维度不变，采用扩大规模后的数据进行训练
# OUTPUT_DIR = "models/rocr_embedding_noise_aware_dim128_cde20000_v1"
# 基于MIPS的抗噪训练结果输出地方
OUTPUT_DIR = "models/rocr_embedding_noise_aware_mips_dim128_v1"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

BATCH_SIZE = 4
EPOCHS = 1
LEARNING_RATE = 2e-5

# MAX_CDI_SAMPLES = 1000
# MAX_CDE_SAMPLES = 5000
# 扩大规模后CDE的数据量翻倍
# MAX_CDE_SAMPLES = 20000

MAX_MIPS_SAMPLES = 5000

MAX_LENGTH = 128

POSITIVE_DROPOUT = 0.1
CDI_NEGATIVE_DROPOUT = 0.9
CDE_NEGATIVE_DROPOUT = 0.0

ORIGINAL_DIM = 384
# CIM_DIM = 64
# 修改后：增大压缩维度从64->128
CIM_DIM = 128

RECON_LOSS_WEIGHT = 0.1

PRINT_EVERY = 20

RANDOM_SEED = 42

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# =====================================
# Device Variation Config
# =====================================
# Table 2 style simulation.
# Start with FeFET2 because it has 4 levels.

DEVICE_VARIATION = {
    "name": "FeFET2",
    "variance": [
        0.0067,
        0.0135,
        0.0135,
        0.0067
    ]
}


# =====================================
# Helper: Set Dropout
# =====================================

def set_dropout_rate(model, dropout_rate):
    for module in model.modules():
        if isinstance(module, nn.Dropout):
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
# Quantization with STE
# =====================================
# Forward: int8-like quantization
# Backward: gradient passes through directly

def quantize_int8_ste(x):
    max_abs = x.detach().abs().amax(
        dim=1,
        keepdim=True
    ).clamp(min=1e-6)

    x_scaled = x / max_abs

    x_quant = torch.round(
        x_scaled * 127
    ) / 127

    x_quant = x_quant * max_abs

    return x + (x_quant - x).detach()


# =====================================
# Device Variation Injection
# =====================================

def inject_device_variation(x, variance_list):
    """
    Simulate 4-level NVM device variation.

    x: [batch, dim]
    variance_list: [var_l0, var_l1, var_l2, var_l3]
    """

    with torch.no_grad():

        x_min = x.min(dim=1, keepdim=True).values
        x_max = x.max(dim=1, keepdim=True).values

        x_norm = (x - x_min) / (
            x_max - x_min + 1e-6
        )

        level = torch.clamp(
            (x_norm * 4).long(),
            min=0,
            max=3
        )

        variance_tensor = torch.tensor(
            variance_list,
            device=x.device,
            dtype=x.dtype
        )

        selected_variance = variance_tensor[level]

        std = torch.sqrt(
            selected_variance
        )

    noise = torch.randn_like(x) * std

    return x + noise


# =====================================
# Reshape Module
# =====================================

class ReshapeAutoEncoder(nn.Module):

    def __init__(self, input_dim=384, cim_dim=64):
        super().__init__()

        self.encoder = nn.Linear(
            input_dim,
            cim_dim
        )

        self.decoder = nn.Linear(
            cim_dim,
            input_dim
        )

    def forward(self, embedding):
        z = self.encoder(embedding)

        z = F.normalize(
            z,
            p=2,
            dim=1
        )

        z_quant = quantize_int8_ste(z)

        z_noisy = inject_device_variation(
            z_quant,
            DEVICE_VARIATION["variance"]
        )

        z_noisy = F.normalize(
            z_noisy,
            p=2,
            dim=1
        )

        reconstructed = self.decoder(z_noisy)

        reconstructed = F.normalize(
            reconstructed,
            p=2,
            dim=1
        )

        return z_noisy, reconstructed


# =====================================
# Encode Texts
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

    embeddings = F.normalize(
        embeddings,
        p=2,
        dim=1
    )

    return embeddings


# =====================================
# Encode Negative by Source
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

# 基于MIPS模型的数据训练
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

print("Loading RoCR embedding model...")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL_DIR
)

model = AutoModel.from_pretrained(
    BASE_MODEL_DIR
)

model.to(DEVICE)

reshape_module = ReshapeAutoEncoder(
    input_dim=ORIGINAL_DIM,
    cim_dim=CIM_DIM
)

reshape_module.to(DEVICE)

print(f"Model loaded on device: {DEVICE}")
print(f"Using device variation: {DEVICE_VARIATION['name']}")


# =====================================
# Loss and Optimizer
# =====================================

triplet_loss_fn = TripletMarginLoss(
    margin=1.0,
    p=2
)

optimizer = torch.optim.AdamW(
    list(model.parameters()) +
    list(reshape_module.parameters()),
    lr=LEARNING_RATE
)


# =====================================
# Training Loop
# =====================================

print("Start noise-aware training...")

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

        # -----------------------------
        # 1. Generate embeddings
        # -----------------------------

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

        # negative_embeddings = encode_negative_batch(
        #     model=model,
        #     tokenizer=tokenizer,
        #     negative_texts=negative_texts,
        #     sources=sources,
        #     device=DEVICE
        # )

        # 基于MIPS的负例构造，不用丢弃率进行区分
        negative_embeddings = encode_with_dropout(
            model=model,
            tokenizer=tokenizer,
            texts=negative_texts,
            dropout_rate=0.0,
            device=DEVICE
        )


        # -----------------------------
        # 2. Reshape + quantize + noise
        # -----------------------------

        anchor_cim, anchor_recon = reshape_module(
            anchor_embeddings
        )

        positive_cim, positive_recon = reshape_module(
            positive_embeddings
        )

        negative_cim, negative_recon = reshape_module(
            negative_embeddings
        )

        # -----------------------------
        # 3. Loss
        # -----------------------------

        triplet_loss = triplet_loss_fn(
            anchor_cim,
            positive_cim,
            negative_cim
        )

        recon_loss = (
            F.mse_loss(anchor_recon, anchor_embeddings.detach()) +
            F.mse_loss(positive_recon, positive_embeddings.detach()) +
            F.mse_loss(negative_recon, negative_embeddings.detach())
        ) / 3.0

        loss = triplet_loss + RECON_LOSS_WEIGHT * recon_loss

        # -----------------------------
        # 4. Backprop
        # -----------------------------

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        if step % PRINT_EVERY == 0:
            print(
                f"Epoch {epoch + 1} | "
                f"Step {step} | "
                f"Loss {loss.item():.4f} | "
                f"Triplet {triplet_loss.item():.4f} | "
                f"Recon {recon_loss.item():.4f}"
            )

        del anchor_embeddings
        del positive_embeddings
        del negative_embeddings
        del anchor_cim
        del positive_cim
        del negative_cim
        del anchor_recon
        del positive_recon
        del negative_recon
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

torch.save(
    reshape_module.state_dict(),
    f"{OUTPUT_DIR}/reshape_module.pt"
)

config = {
    "base_model": BASE_MODEL_DIR,
    "original_dim": ORIGINAL_DIM,
    "cim_dim": CIM_DIM,
    "device_variation": DEVICE_VARIATION,
    "positive_dropout": POSITIVE_DROPOUT,
    "cdi_negative_dropout": CDI_NEGATIVE_DROPOUT,
    "cde_negative_dropout": CDE_NEGATIVE_DROPOUT,
    "recon_loss_weight": RECON_LOSS_WEIGHT
}

with open(
    f"{OUTPUT_DIR}/noise_aware_config.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        config,
        f,
        indent=2
    )

print("Noise-aware training finished")
print(f"Model saved to: {OUTPUT_DIR}")