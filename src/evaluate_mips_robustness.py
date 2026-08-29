import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel


# =====================================
# Config
# =====================================

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ROCR_MODEL = "models/rocr_embedding_v1"
# 扩大训练数据规模之后训练得到的模型
# ROCR_MODEL = "models/rocr_embedding_cde20000_v1"
# 基于MIPS模型
ROCR_MODEL = "models/rocr_embedding_mips_v1"

# NOISE_AWARE_MODEL = "models/rocr_embedding_noise_aware_v1"
# 修改了压缩维度之后的验证结果存放处
# NOISE_AWARE_MODEL = "models/rocr_embedding_noise_aware_dim128_v1"
# 保持压缩维度128，扩大了训练数据规模之后抗噪模型
# NOISE_AWARE_MODEL = "models/rocr_embedding_noise_aware_dim128_cde20000_v1"
# 基于MIPS模型的抗噪训练之后的模型
NOISE_AWARE_MODEL = "models/rocr_embedding_noise_aware_mips_dim128_v1"


# RESHAPE_PATH = "models/rocr_embedding_noise_aware_v1/reshape_module.pt"
# 修改了压缩维度之后的重塑模块的数据存放处
# RESHAPE_PATH = "models/rocr_embedding_noise_aware_dim128_v1/reshape_module.pt"
# 保持修改后的压缩维度128，扩大了训练数据规模
# RESHAPE_PATH = "models/rocr_embedding_noise_aware_dim128_cde20000_v1/reshape_module.pt"
# 基于MIPS的数据
RESHAPE_PATH = "models/rocr_embedding_noise_aware_mips_dim128_v1/reshape_module.pt"


# RESULT_PATH = "results/mips_robustness_eval_with_recall.json"
# 新设保存结果路径，不覆盖原来的64维的验证结果
# RESULT_PATH = "results/mips_robustness_eval_dim128_with_recall.json"
# 再设新的结果保存路径，在维度128基础上扩大了训练数据规模，训练之后的结果
# RESULT_PATH = "results/mips_robustness_eval_dim128_cde20000_with_recall.json"
# 保存将实验数据更改为“Lifestyle_and_Personal_Development”数据集之后的测评结果
# RESULT_PATH = "results/mips_robustness_eval_dim128_cde20000_Lifestyle.json"
# 基于MIPS模型
RESULT_PATH = "results/mips_robustness_eval_mips_aligned_dim128.json"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

MAX_SAMPLES = 100
MAX_PROFILE_DOCS_PER_SAMPLE = 50

MAX_LENGTH = 128
BATCH_SIZE = 16

ORIGINAL_DIM = 384
# CIM_DIM = 64
# 压缩维度扩大到128
CIM_DIM = 128

TOP_K = 5

RANDOM_SEED = 42

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# =====================================
# Device Variation
# =====================================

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
    x_min = x.min(
        dim=1,
        keepdim=True
    ).values

    x_max = x.max(
        dim=1,
        keepdim=True
    ).values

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
# Encode Texts
# =====================================

@torch.no_grad()
def encode_texts(
    model,
    tokenizer,
    texts
):
    model.eval()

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

        all_embeddings.append(
            embeddings
        )

    return torch.cat(
        all_embeddings,
        dim=0
    )


# =====================================
# MIPS Search
# =====================================

def mips_topk(
    query_embedding,
    document_embeddings,
    top_k
):
    scores = torch.matmul(
        document_embeddings,
        query_embedding.unsqueeze(1)
    ).squeeze(1)

    k = min(
        top_k,
        document_embeddings.shape[0]
    )

    top_scores, top_indices = torch.topk(
        scores,
        k=k,
        largest=True
    )

    return top_indices.cpu().tolist(), top_scores.cpu().tolist()


# =====================================
# Category Recall
# =====================================

def category_recall_at_k(
    top_indices,
    docs,
    target_category,
    k
):
    selected_indices = top_indices[:k]

    for idx in selected_indices:
        if docs[idx]["category"] == target_category:
            return 1.0

    return 0.0


# =====================================
# Load LaMP Evaluation Data
# =====================================

def load_lamp_samples():
    print("Loading LaMP samples...")
    EVAL_CONFIG = "Society_and_Culture"

    dataset = load_dataset(
        "alireza7/LaMP-QA",
        # "Art_and_Entertainment",
        EVAL_CONFIG,
        split=f"validation[:{MAX_SAMPLES}]"
    )

    samples = []

    for item in dataset:

        question = item["question"]

        target_category = item["category"].strip()

        profile = item["profile"][:MAX_PROFILE_DOCS_PER_SAMPLE]

        docs = []

        for p in profile:

            text = p["text"].strip()

            category = p["category"].strip()

            doc_text = (
                f"{text}\n\n"
                f"[LABEL] {category}"
            )

            docs.append(
                {
                    "id": p["id"],
                    "text": doc_text,
                    "category": category
                }
            )

        if len(docs) < 2:
            continue

        samples.append(
            {
                "id": item["id"],
                "query": question,
                "target_category": target_category,
                "docs": docs
            }
        )

    print(f"Loaded MIPS eval samples: {len(samples)}")

    return samples


# =====================================
# Shared Metric Computation
# =====================================

def compute_mips_metrics(
    query_embedding,
    clean_docs,
    noisy_docs,
    sample
):
    clean_topk, clean_scores = mips_topk(
        query_embedding,
        clean_docs,
        TOP_K
    )

    noisy_topk, noisy_scores = mips_topk(
        query_embedding,
        noisy_docs,
        TOP_K
    )

    target_category = sample["target_category"]

    docs = sample["docs"]

    top1_same = 1.0 if clean_topk[0] == noisy_topk[0] else 0.0

    clean_set = set(clean_topk)
    noisy_set = set(noisy_topk)

    top5_overlap = len(
        clean_set.intersection(noisy_set)
    ) / len(clean_set)

    top1_score_gap = abs(
        clean_scores[0] - noisy_scores[0]
    )

    clean_recall_at_1 = category_recall_at_k(
        clean_topk,
        docs,
        target_category,
        k=1
    )

    clean_recall_at_5 = category_recall_at_k(
        clean_topk,
        docs,
        target_category,
        k=5
    )

    noisy_recall_at_1 = category_recall_at_k(
        noisy_topk,
        docs,
        target_category,
        k=1
    )

    noisy_recall_at_5 = category_recall_at_k(
        noisy_topk,
        docs,
        target_category,
        k=5
    )

    return {
        "top1_same": top1_same,
        "top5_overlap": top5_overlap,
        "top1_score_gap": top1_score_gap,
        "clean_recall_at_1": clean_recall_at_1,
        "clean_recall_at_5": clean_recall_at_5,
        "noisy_recall_at_1": noisy_recall_at_1,
        "noisy_recall_at_5": noisy_recall_at_5
    }


# =====================================
# Evaluate Normal Model
# =====================================

@torch.no_grad()
def evaluate_normal_model(
    model_name_or_path,
    model_label,
    samples
):
    print()
    print("=" * 80)
    print(f"Evaluating MIPS: {model_label}")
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

    top1_same_sum = 0.0
    top5_overlap_sum = 0.0
    top1_score_gap_sum = 0.0

    clean_recall_at_1_sum = 0.0
    clean_recall_at_5_sum = 0.0
    noisy_recall_at_1_sum = 0.0
    noisy_recall_at_5_sum = 0.0

    for sample in samples:

        query_text = sample["query"]

        doc_texts = [
            doc["text"]
            for doc in sample["docs"]
        ]

        query_embedding = encode_texts(
            model,
            tokenizer,
            [query_text]
        )[0]

        doc_embeddings = encode_texts(
            model,
            tokenizer,
            doc_texts
        )

        clean_docs = quantize_int8(
            doc_embeddings
        )

        clean_docs = F.normalize(
            clean_docs,
            p=2,
            dim=1
        )

        noisy_docs = inject_device_variation(
            clean_docs,
            DEVICE_VARIATION["variance"]
        )

        noisy_docs = F.normalize(
            noisy_docs,
            p=2,
            dim=1
        )

        metrics = compute_mips_metrics(
            query_embedding,
            clean_docs,
            noisy_docs,
            sample
        )

        top1_same_sum += metrics["top1_same"]
        top5_overlap_sum += metrics["top5_overlap"]
        top1_score_gap_sum += metrics["top1_score_gap"]

        clean_recall_at_1_sum += metrics["clean_recall_at_1"]
        clean_recall_at_5_sum += metrics["clean_recall_at_5"]
        noisy_recall_at_1_sum += metrics["noisy_recall_at_1"]
        noisy_recall_at_5_sum += metrics["noisy_recall_at_5"]

        total += 1

        del query_embedding
        del doc_embeddings
        del clean_docs
        del noisy_docs

        if DEVICE == "mps":
            torch.mps.empty_cache()

    result = {
        "model": model_label,
        "device_variation": DEVICE_VARIATION["name"],
        "total_queries": total,
        "top1_consistency": top1_same_sum / total,
        "top5_overlap": top5_overlap_sum / total,
        "avg_top1_score_gap": top1_score_gap_sum / total,
        "clean_recall_at_1": clean_recall_at_1_sum / total,
        "clean_recall_at_5": clean_recall_at_5_sum / total,
        "noisy_recall_at_1": noisy_recall_at_1_sum / total,
        "noisy_recall_at_5": noisy_recall_at_5_sum / total
    }

    print(json.dumps(result, indent=2))

    return result


# =====================================
# Evaluate Noise-aware Model
# =====================================

@torch.no_grad()
def evaluate_noise_aware_model(
    model_name_or_path,
    model_label,
    samples
):
    print()
    print("=" * 80)
    print(f"Evaluating MIPS: {model_label}")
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

    top1_same_sum = 0.0
    top5_overlap_sum = 0.0
    top1_score_gap_sum = 0.0

    clean_recall_at_1_sum = 0.0
    clean_recall_at_5_sum = 0.0
    noisy_recall_at_1_sum = 0.0
    noisy_recall_at_5_sum = 0.0

    for sample in samples:

        query_text = sample["query"]

        doc_texts = [
            doc["text"]
            for doc in sample["docs"]
        ]

        query_raw = encode_texts(
            model,
            tokenizer,
            [query_text]
        )

        doc_raw = encode_texts(
            model,
            tokenizer,
            doc_texts
        )

        query_clean = reshape_module.encode_clean(
            query_raw
        )[0]

        clean_docs = reshape_module.encode_clean(
            doc_raw
        )

        noisy_docs = reshape_module.encode_noisy(
            doc_raw
        )

        metrics = compute_mips_metrics(
            query_clean,
            clean_docs,
            noisy_docs,
            sample
        )

        top1_same_sum += metrics["top1_same"]
        top5_overlap_sum += metrics["top5_overlap"]
        top1_score_gap_sum += metrics["top1_score_gap"]

        clean_recall_at_1_sum += metrics["clean_recall_at_1"]
        clean_recall_at_5_sum += metrics["clean_recall_at_5"]
        noisy_recall_at_1_sum += metrics["noisy_recall_at_1"]
        noisy_recall_at_5_sum += metrics["noisy_recall_at_5"]

        total += 1

        del query_raw
        del doc_raw
        del query_clean
        del clean_docs
        del noisy_docs

        if DEVICE == "mps":
            torch.mps.empty_cache()

    result = {
        "model": model_label,
        "device_variation": DEVICE_VARIATION["name"],
        "total_queries": total,
        # 在有噪声和无噪声两种环境下，MIPS 返回的 Top-1 文档完全一致的比例
        "top1_consistency": top1_same_sum / total,
        # 有噪声和无噪声环境下，返回的 Top-5 文档集合的重叠比例（Jaccard 相似度）
        "top5_overlap": top5_overlap_sum / total,
        # 在有噪声环境下，Top-1 和 Top-2 文档的内积得分差距的平均值。
        "avg_top1_score_gap": top1_score_gap_sum / total,
        # 无噪声环境下，Top-1 检索准确率，即 100 个查询中，有多少查询的正确结果排在了第一位。
        "clean_recall_at_1": clean_recall_at_1_sum / total,
        # 无噪声环境下，Top-5 检索准确率，即正确结果出现在 Top-5 中的比例。
        "clean_recall_at_5": clean_recall_at_5_sum / total,
        # 有噪声环境下，Top-1 检索准确率。
        "noisy_recall_at_1": noisy_recall_at_1_sum / total,
        # 有噪声环境下，Top-5 检索准确率。
        "noisy_recall_at_5": noisy_recall_at_5_sum / total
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

    samples = load_lamp_samples()

    results = []

    results.append(
        evaluate_normal_model(
            BASE_MODEL,
            "all-MiniLM-L6-v2",
            samples
        )
    )

    results.append(
        evaluate_normal_model(
            ROCR_MODEL,
            "rocr_embedding_v1",
            samples
        )
    )

    results.append(
        evaluate_noise_aware_model(
            NOISE_AWARE_MODEL,
            "rocr_embedding_noise_aware_v1",
            samples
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
    print(f"Saved MIPS evaluation results to: {RESULT_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    main()