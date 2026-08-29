import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModel
from torch.utils.data import Dataset, DataLoader


# =====================================
# Config
# =====================================

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

ROCR_MODEL = "models/rocr_embedding_v1"

NOISE_AWARE_MODEL = "models/rocr_embedding_noise_aware_v1"

RESHAPE_PATH = "models/rocr_embedding_noise_aware_v1/reshape_module.pt"

CDI_PATH = "data/triplets/cdi_triplets.json"
CDE_PATH = "data/triplets/cde_triplets.json"

RESULT_PATH = "results/noise_robustness_eval.json"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

MAX_CDI_SAMPLES = 300
MAX_CDE_SAMPLES = 700

BATCH_SIZE = 16
MAX_LENGTH = 128

ORIGINAL_DIM = 384
CIM_DIM = 64

# RANDOM_SEED = 42
# 多次验证
NOISE_SEEDS = [0, 1, 2, 3, 4]

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# =====================================
# Device Variation
# =====================================

# DEVICE_VARIATION = {
#     "name": "FeFET2",
#     "variance": [
#         0.0067,
#         0.0135,
#         0.0135,
#         0.0067
#     ]
# }
# 扩展噪声参数
DEVICE_VARIATIONS = [
    {
        "name": "RRAM1",
        "variance": [0.0100, 0.0100, 0.0100, 0.0100]
    },
    {
        "name": "FeFET2",
        "variance": [0.0067, 0.0135, 0.0135, 0.0067]
    },
    {
        "name": "RRAM4",
        "variance": [0.0038, 0.0151, 0.0151, 0.0038]
    },
    {
        "name": "FeFET6",
        "variance": [0.0026, 0.0155, 0.0155, 0.0026]
    }
]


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
# Quantization
# =====================================

def quantize_int8(x):
    max_abs = x.abs().amax(
        dim=1,
        keepdim=True
    ).clamp(min=1e-6)

    x_scaled = x / max_abs

    x_quant = torch.round(
        x_scaled * 127
    ) / 127

    x_quant = x_quant * max_abs

    return x_quant


# =====================================
# Device Noise Injection
# =====================================

def inject_device_variation(x, variance_list):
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

    def encode_clean(self, embedding):
        z = self.encoder(embedding)

        z = F.normalize(
            z,
            p=2,
            dim=1
        )

        z_quant = quantize_int8(z)

        z_quant = F.normalize(
            z_quant,
            p=2,
            dim=1
        )

        return z_quant

    def encode_noisy(self, embedding):
        z = self.encoder(embedding)

        z = F.normalize(
            z,
            p=2,
            dim=1
        )

        z_quant = quantize_int8(z)

        z_noisy = inject_device_variation(
            z_quant,
            DEVICE_VARIATION["variance"]
        )

        z_noisy = F.normalize(
            z_noisy,
            p=2,
            dim=1
        )

        return z_noisy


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


# =====================================
# Load Triplets
# =====================================

def load_triplets():
    with open(CDI_PATH, "r", encoding="utf-8") as f:
        cdi_data = json.load(f)

    with open(CDE_PATH, "r", encoding="utf-8") as f:
        cde_data = json.load(f)

    cdi_data = cdi_data[:MAX_CDI_SAMPLES]
    cde_data = cde_data[:MAX_CDE_SAMPLES]

    for item in cdi_data:
        item["source"] = "CDI"

    for item in cde_data:
        item["source"] = "CDE"

    triplets = cdi_data + cde_data

    random.shuffle(triplets)

    print(f"CDI eval samples: {len(cdi_data)}")
    print(f"CDE eval samples: {len(cde_data)}")
    print(f"Total eval samples: {len(triplets)}")

    return triplets


# =====================================
# Encode Texts
# =====================================

@torch.no_grad()
def encode_texts(
    model,
    tokenizer,
    texts
):
    model.eval()

    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    encoded = {
        key: value.to(DEVICE)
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
# Evaluation for Normal Embedding Model
# =====================================

@torch.no_grad()
def evaluate_normal_model(
    model_name_or_path,
    model_label,
    dataloader
):
    print()
    print("=" * 80)
    print(f"Evaluating: {model_label}")
    print("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path
    )

    model = AutoModel.from_pretrained(
        model_name_or_path
    )

    model.to(DEVICE)
    model.eval()

    total = 0

    clean_correct = 0
    noisy_correct = 0
    consistency_correct = 0

    avg_clean_margin = 0.0
    avg_noisy_margin = 0.0

    for batch in dataloader:
        anchor = encode_texts(
            model,
            tokenizer,
            batch["anchor"]
        )

        positive = encode_texts(
            model,
            tokenizer,
            batch["positive"]
        )

        negative = encode_texts(
            model,
            tokenizer,
            batch["negative"]
        )

        # Clean embeddings
        positive_clean = quantize_int8(
            positive
        )

        negative_clean = quantize_int8(
            negative
        )

        positive_clean = F.normalize(
            positive_clean,
            p=2,
            dim=1
        )

        negative_clean = F.normalize(
            negative_clean,
            p=2,
            dim=1
        )

        # Noisy document embeddings
        positive_noisy = inject_device_variation(
            positive_clean,
            DEVICE_VARIATION["variance"]
        )

        negative_noisy = inject_device_variation(
            negative_clean,
            DEVICE_VARIATION["variance"]
        )

        positive_noisy = F.normalize(
            positive_noisy,
            p=2,
            dim=1
        )

        negative_noisy = F.normalize(
            negative_noisy,
            p=2,
            dim=1
        )

        sim_pos_clean = F.cosine_similarity(
            anchor,
            positive_clean
        )

        sim_neg_clean = F.cosine_similarity(
            anchor,
            negative_clean
        )

        sim_pos_noisy = F.cosine_similarity(
            anchor,
            positive_noisy
        )

        sim_neg_noisy = F.cosine_similarity(
            anchor,
            negative_noisy
        )

        clean_pred = sim_pos_clean > sim_neg_clean
        noisy_pred = sim_pos_noisy > sim_neg_noisy

        clean_correct += clean_pred.sum().item()
        noisy_correct += noisy_pred.sum().item()

        consistency_correct += (
            clean_pred == noisy_pred
        ).sum().item()

        avg_clean_margin += (
            sim_pos_clean - sim_neg_clean
        ).sum().item()

        avg_noisy_margin += (
            sim_pos_noisy - sim_neg_noisy
        ).sum().item()

        total += len(batch["anchor"])

        del anchor
        del positive
        del negative

        if DEVICE == "mps":
            torch.mps.empty_cache()

    result = {
        "model": model_label,
        "device_variation": DEVICE_VARIATION["name"],
        "total_samples": total,
        "clean_triplet_accuracy": clean_correct / total,
        "noisy_triplet_accuracy": noisy_correct / total,
        "prediction_consistency": consistency_correct / total,
        "avg_clean_margin": avg_clean_margin / total,
        "avg_noisy_margin": avg_noisy_margin / total
    }

    print(json.dumps(result, indent=2))

    return result


# =====================================
# Evaluation for Noise-aware Model
# =====================================

@torch.no_grad()
def evaluate_noise_aware_model(
    model_name_or_path,
    model_label,
    dataloader
):
    print()
    print("=" * 80)
    print(f"Evaluating: {model_label}")
    print("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path
    )

    model = AutoModel.from_pretrained(
        model_name_or_path
    )

    model.to(DEVICE)
    model.eval()

    reshape_module = ReshapeAutoEncoder(
        input_dim=ORIGINAL_DIM,
        cim_dim=CIM_DIM
    )

    reshape_module.load_state_dict(
        torch.load(
            RESHAPE_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    reshape_module.to(DEVICE)
    reshape_module.eval()

    total = 0

    clean_correct = 0
    noisy_correct = 0
    consistency_correct = 0

    avg_clean_margin = 0.0
    avg_noisy_margin = 0.0

    for batch in dataloader:
        anchor_raw = encode_texts(
            model,
            tokenizer,
            batch["anchor"]
        )

        positive_raw = encode_texts(
            model,
            tokenizer,
            batch["positive"]
        )

        negative_raw = encode_texts(
            model,
            tokenizer,
            batch["negative"]
        )

        # Query embedding uses clean CiM representation
        anchor_clean = reshape_module.encode_clean(
            anchor_raw
        )

        positive_clean = reshape_module.encode_clean(
            positive_raw
        )

        negative_clean = reshape_module.encode_clean(
            negative_raw
        )

        positive_noisy = reshape_module.encode_noisy(
            positive_raw
        )

        negative_noisy = reshape_module.encode_noisy(
            negative_raw
        )

        sim_pos_clean = F.cosine_similarity(
            anchor_clean,
            positive_clean
        )

        sim_neg_clean = F.cosine_similarity(
            anchor_clean,
            negative_clean
        )

        sim_pos_noisy = F.cosine_similarity(
            anchor_clean,
            positive_noisy
        )

        sim_neg_noisy = F.cosine_similarity(
            anchor_clean,
            negative_noisy
        )

        clean_pred = sim_pos_clean > sim_neg_clean
        noisy_pred = sim_pos_noisy > sim_neg_noisy

        clean_correct += clean_pred.sum().item()
        noisy_correct += noisy_pred.sum().item()

        consistency_correct += (
            clean_pred == noisy_pred
        ).sum().item()

        avg_clean_margin += (
            sim_pos_clean - sim_neg_clean
        ).sum().item()

        avg_noisy_margin += (
            sim_pos_noisy - sim_neg_noisy
        ).sum().item()

        total += len(batch["anchor"])

        del anchor_raw
        del positive_raw
        del negative_raw

        if DEVICE == "mps":
            torch.mps.empty_cache()

    result = {
        "model": model_label,
        "device_variation": DEVICE_VARIATION["name"],
        "total_samples": total,
        "clean_triplet_accuracy": clean_correct / total,
        "noisy_triplet_accuracy": noisy_correct / total,
        "prediction_consistency": consistency_correct / total,
        "avg_clean_margin": avg_clean_margin / total,
        "avg_noisy_margin": avg_noisy_margin / total
    }

    print(json.dumps(result, indent=2))

    return result


# =====================================
# Main
# =====================================

def main():
    Path("results").mkdir(
        parents=True,
        exist_ok=True
    )

    triplets = load_triplets()

    dataset = TripletDataset(
        triplets
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn
    )

    results = []

    results.append(
        evaluate_normal_model(
            BASE_MODEL,
            "all-MiniLM-L6-v2",
            dataloader
        )
    )

    results.append(
        evaluate_normal_model(
            ROCR_MODEL,
            "rocr_embedding_v1",
            dataloader
        )
    )

    results.append(
        evaluate_noise_aware_model(
            NOISE_AWARE_MODEL,
            "rocr_embedding_noise_aware_v1",
            dataloader
        )
    )

    with open(
        RESULT_PATH,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=2
        )

    print()
    print("=" * 80)
    print(f"Saved evaluation results to: {RESULT_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    main()