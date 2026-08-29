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

from transformers import AutoTokenizer, AutoModel
from src.strict.rocr_model import RoCREndToEndModel
from src.strict.device_variation import apply_cim_constraint


# =====================================
# Config
# =====================================

MOVIE_PATH = Path("data/movie/processed/movie_processed_clean.json")

ROCR_MODEL_DIR = Path("models/strict_movie_cde_k5_e2e_dim64")
ROCR_ENCODER_DIR = ROCR_MODEL_DIR / "encoder"
RESHAPE_PATH = ROCR_MODEL_DIR / "reshape_module.pt"
CIM_CONFIG_PATH = ROCR_MODEL_DIR / "cim_config.json"

RESULT_PATH = Path("results/strict_movie_cde_clean_k5_e2e_mips_eval.json")

BASE_MODEL_NAME = "pretrained_models/all-MiniLM-L6-v2"

DEVICE = "cuda" if torch.cuda.is_available() else (
    "mps" if torch.backends.mps.is_available() else "cpu"
)

MAX_QUERIES = 200
BATCH_SIZE = 32
MAX_LENGTH = 128
TOP_K = 5

INPUT_DIM = 384


# =====================================
# Utilities
# =====================================

def format_doc(content, label):
    return (
        f"{content}\n\n"
        f"[LABEL] {label}"
    )


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state

    mask = (
        attention_mask
        .unsqueeze(-1)
        .expand(token_embeddings.size())
        .float()
    )

    summed = torch.sum(
        token_embeddings * mask,
        dim=1
    )

    counts = torch.clamp(
        mask.sum(dim=1),
        min=1e-9
    )

    return summed / counts


@torch.no_grad()
def encode_baseline(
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
            embeddings.cpu()
        )

    return torch.cat(
        all_embeddings,
        dim=0
    )


@torch.no_grad()
def encode_rocr(
    model,
    tokenizer,
    texts,
    cim_config,
    add_noise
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

        out = model.forward_branch(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            dropout_rate=0.0,
            sigma=cim_config["sigma"],
            add_noise=add_noise
        )

        if add_noise:
            embeddings = out["noisy_z"]
        else:
            embeddings = out["clean_z"]

        embeddings = F.normalize(
            embeddings,
            p=2,
            dim=1
        )

        all_embeddings.append(
            embeddings.cpu()
        )

    return torch.cat(
        all_embeddings,
        dim=0
    )


def mips_topk(
    query_embedding,
    doc_embeddings,
    top_k
):
    scores = torch.matmul(
        doc_embeddings,
        query_embedding.unsqueeze(1)
    ).squeeze(1)

    k = min(
        top_k,
        doc_embeddings.shape[0]
    )

    top_scores, top_indices = torch.topk(
        scores,
        k=k,
        largest=True
    )

    return (
        top_indices.tolist(),
        top_scores.tolist()
    )


def compute_metrics(
    query_embeddings,
    clean_doc_embeddings,
    noisy_doc_embeddings,
    samples
):
    total = len(samples)

    clean_exact_at_1 = 0
    clean_exact_at_5 = 0
    noisy_exact_at_1 = 0
    noisy_exact_at_5 = 0

    clean_label_at_1 = 0
    clean_label_at_5 = 0
    noisy_label_at_1 = 0
    noisy_label_at_5 = 0

    top1_consistency = 0
    top5_overlap_sum = 0.0
    score_gap_sum = 0.0

    for i, sample in enumerate(samples):
        query = query_embeddings[i]

        clean_topk, clean_scores = mips_topk(
            query,
            clean_doc_embeddings,
            TOP_K
        )

        noisy_topk, noisy_scores = mips_topk(
            query,
            noisy_doc_embeddings,
            TOP_K
        )

        target_id = sample["id"]
        target_label = sample["label"]

        clean_top1 = clean_topk[0]
        noisy_top1 = noisy_topk[0]

        if clean_top1 == target_id:
            clean_exact_at_1 += 1

        if target_id in clean_topk:
            clean_exact_at_5 += 1

        if noisy_top1 == target_id:
            noisy_exact_at_1 += 1

        if target_id in noisy_topk:
            noisy_exact_at_5 += 1

        if samples[clean_top1]["label"] == target_label:
            clean_label_at_1 += 1

        if any(samples[idx]["label"] == target_label for idx in clean_topk):
            clean_label_at_5 += 1

        if samples[noisy_top1]["label"] == target_label:
            noisy_label_at_1 += 1

        if any(samples[idx]["label"] == target_label for idx in noisy_topk):
            noisy_label_at_5 += 1

        if clean_top1 == noisy_top1:
            top1_consistency += 1

        clean_set = set(clean_topk)
        noisy_set = set(noisy_topk)

        top5_overlap_sum += len(
            clean_set.intersection(noisy_set)
        ) / len(clean_set)

        score_gap_sum += abs(
            clean_scores[0] - noisy_scores[0]
        )

    result = {
        "total_queries": total,

        "clean_exact_recall_at_1": clean_exact_at_1 / total,
        "clean_exact_recall_at_5": clean_exact_at_5 / total,
        "noisy_exact_recall_at_1": noisy_exact_at_1 / total,
        "noisy_exact_recall_at_5": noisy_exact_at_5 / total,

        "clean_label_recall_at_1": clean_label_at_1 / total,
        "clean_label_recall_at_5": clean_label_at_5 / total,
        "noisy_label_recall_at_1": noisy_label_at_1 / total,
        "noisy_label_recall_at_5": noisy_label_at_5 / total,

        "top1_consistency": top1_consistency / total,
        "top5_overlap": top5_overlap_sum / total,
        "avg_top1_score_gap": score_gap_sum / total,
    }

    result["exact_retention_at_1"] = (
        result["noisy_exact_recall_at_1"]
        / result["clean_exact_recall_at_1"]
        if result["clean_exact_recall_at_1"] > 0 else 0
    )

    result["exact_retention_at_5"] = (
        result["noisy_exact_recall_at_5"]
        / result["clean_exact_recall_at_5"]
        if result["clean_exact_recall_at_5"] > 0 else 0
    )

    result["label_retention_at_1"] = (
        result["noisy_label_recall_at_1"]
        / result["clean_label_recall_at_1"]
        if result["clean_label_recall_at_1"] > 0 else 0
    )

    result["label_retention_at_5"] = (
        result["noisy_label_recall_at_5"]
        / result["clean_label_recall_at_5"]
        if result["clean_label_recall_at_5"] > 0 else 0
    )

    return result


# =====================================
# Main
# =====================================

def main():
    print(f"Device: {DEVICE}")

    print("Loading movie data...")

    with open(
        MOVIE_PATH,
        "r",
        encoding="utf-8"
    ) as f:
        movie_data = json.load(f)

    if MAX_QUERIES is not None:
        movie_data = movie_data[:MAX_QUERIES]

    samples = []

    for idx, item in enumerate(movie_data):
        samples.append(
            {
                "id": idx,
                "content": item["content"],
                "label": item["label"],
                "query": item["content"],
                "doc": format_doc(
                    item["content"],
                    item["label"]
                )
            }
        )

    queries = [
        item["query"]
        for item in samples
    ]

    docs = [
        item["doc"]
        for item in samples
    ]

    print(f"Evaluation samples: {len(samples)}")

    results = []

    # =====================================
    # Baseline MiniLM
    # =====================================

    print()
    print("=" * 80)
    print("Evaluating baseline all-MiniLM-L6-v2")
    print("=" * 80)

    base_tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_NAME
    )

    base_model = AutoModel.from_pretrained(
        BASE_MODEL_NAME
    ).to(DEVICE)

    base_query_embeddings = encode_baseline(
        base_model,
        base_tokenizer,
        queries
    )

    base_doc_embeddings_clean = encode_baseline(
        base_model,
        base_tokenizer,
        docs
    )

    base_doc_embeddings_noisy = apply_cim_constraint(
        base_doc_embeddings_clean.to(DEVICE),
        precision="int8",
        sigma=0.1,
        add_noise=True
    )

    base_doc_embeddings_noisy = F.normalize(
        base_doc_embeddings_noisy,
        p=2,
        dim=1
    ).cpu()

    base_result = compute_metrics(
        base_query_embeddings,
        base_doc_embeddings_clean,
        base_doc_embeddings_noisy,
        samples
    )

    base_result["model"] = "all-MiniLM-L6-v2"
    base_result["embedding_dim"] = 384

    print(json.dumps(base_result, indent=2))

    results.append(base_result)

    del base_model

    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE == "mps":
        torch.mps.empty_cache()

    # =====================================
    # RoCR End-to-End 64-dim
    # =====================================

    print()
    print("=" * 80)
    print("Evaluating strict RoCR end-to-end 64-dim")
    print("=" * 80)

    with open(
        CIM_CONFIG_PATH,
        "r",
        encoding="utf-8"
    ) as f:
        cim_config = json.load(f)

    rocr_tokenizer = AutoTokenizer.from_pretrained(
        ROCR_ENCODER_DIR
    )

    rocr_model = RoCREndToEndModel(
        base_model_name=str(ROCR_ENCODER_DIR),
        input_dim=INPUT_DIM,
        target_dim=cim_config["target_dim"],
        precision=cim_config["precision"]
    )

    rocr_model.reshape.load_state_dict(
        torch.load(
            RESHAPE_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    rocr_model.to(DEVICE)
    rocr_model.eval()

    rocr_query_embeddings = encode_rocr(
        rocr_model,
        rocr_tokenizer,
        queries,
        cim_config,
        add_noise=False
    )

    rocr_doc_embeddings_clean = encode_rocr(
        rocr_model,
        rocr_tokenizer,
        docs,
        cim_config,
        add_noise=False
    )

    rocr_doc_embeddings_noisy = encode_rocr(
        rocr_model,
        rocr_tokenizer,
        docs,
        cim_config,
        add_noise=True
    )

    rocr_result = compute_metrics(
        rocr_query_embeddings,
        rocr_doc_embeddings_clean,
        rocr_doc_embeddings_noisy,
        samples
    )

    rocr_result["model"] = "strict_movie_cde_k5_e2e_dim64"
    rocr_result["embedding_dim"] = cim_config["target_dim"]
    rocr_result["cim_config"] = cim_config

    print(json.dumps(rocr_result, indent=2))

    results.append(rocr_result)

    RESULT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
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
    print(f"Saved results to: {RESULT_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    main()