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
from src.strict.device_variation import fake_quantize_int8_ste, inject_gaussian_noise


# =========================
# Config
# =========================

MOVIE_PATH = Path("data/movie/processed/movie_processed.json")

MODEL_DIR = Path("models/strict_movie_cde_k5_e2e_dim64")
ENCODER_DIR = MODEL_DIR / "encoder"
RESHAPE_PATH = MODEL_DIR / "reshape_module.pt"
CIM_CONFIG_PATH = MODEL_DIR / "cim_config.json"

RESULT_PATH = Path("results/strict_ablation_embedding_pipeline.json")

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DEVICE = "cuda" if torch.cuda.is_available() else (
    "mps" if torch.backends.mps.is_available() else "cpu"
)

MAX_SAMPLES = 200
BATCH_SIZE = 32
MAX_LENGTH = 128
TOP_K = 5
INPUT_DIM = 384


# =========================
# Helpers
# =========================

def format_doc(content, label):
    return f"{content}\n\n[LABEL] {label}"


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state

    mask = (
        attention_mask
        .unsqueeze(-1)
        .expand(token_embeddings.size())
        .float()
    )

    return torch.sum(token_embeddings * mask, dim=1) / torch.clamp(
        mask.sum(dim=1),
        min=1e-9
    )


@torch.no_grad()
def encode_384(model, tokenizer, texts):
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
            k: v.to(DEVICE)
            for k, v in encoded.items()
        }

        outputs = model(**encoded)

        emb = mean_pooling(
            outputs,
            encoded["attention_mask"]
        )

        emb = F.normalize(
            emb,
            p=2,
            dim=1
        )

        all_embeddings.append(
            emb.cpu()
        )

    return torch.cat(all_embeddings, dim=0)


@torch.no_grad()
def encode_rocr_384(rocr_model, tokenizer, texts):
    rocr_model.eval()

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
            k: v.to(DEVICE)
            for k, v in encoded.items()
        }

        emb = rocr_model.encode_texts(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            dropout_rate=0.0
        )

        emb = F.normalize(
            emb,
            p=2,
            dim=1
        )

        all_embeddings.append(
            emb.cpu()
        )

    return torch.cat(all_embeddings, dim=0)


@torch.no_grad()
def apply_reshape_clean(rocr_model, emb_384):
    all_z = []

    for start in range(0, emb_384.shape[0], BATCH_SIZE):
        batch = emb_384[start:start + BATCH_SIZE].to(DEVICE)

        clean_z, _, _ = rocr_model.reshape(
            embedding=batch,
            sigma=0.0,
            add_noise=False
        )

        clean_z = F.normalize(
            clean_z,
            p=2,
            dim=1
        )

        all_z.append(clean_z.cpu())

    return torch.cat(all_z, dim=0)


@torch.no_grad()
def apply_quant(z):
    z = z.to(DEVICE)

    q = fake_quantize_int8_ste(z)

    q = F.normalize(
        q,
        p=2,
        dim=1
    )

    return q.cpu()


@torch.no_grad()
def apply_noise(z, sigma):
    z = z.to(DEVICE)

    noisy = inject_gaussian_noise(
        z,
        sigma=sigma
    )

    noisy = F.normalize(
        noisy,
        p=2,
        dim=1
    )

    return noisy.cpu()


def mips_topk(query, docs):
    scores = torch.matmul(
        docs,
        query.unsqueeze(1)
    ).squeeze(1)

    top_scores, top_indices = torch.topk(
        scores,
        k=min(TOP_K, docs.shape[0]),
        largest=True
    )

    return top_indices.tolist(), top_scores.tolist()


def compute_metrics(query_emb, doc_emb, samples):
    total = len(samples)

    exact_at_1 = 0
    exact_at_5 = 0
    label_at_1 = 0
    label_at_5 = 0

    for i, sample in enumerate(samples):
        topk, _ = mips_topk(
            query_emb[i],
            doc_emb
        )

        target_id = sample["id"]
        target_label = sample["label"]

        if topk[0] == target_id:
            exact_at_1 += 1

        if target_id in topk:
            exact_at_5 += 1

        if samples[topk[0]]["label"] == target_label:
            label_at_1 += 1

        if any(samples[idx]["label"] == target_label for idx in topk):
            label_at_5 += 1

    return {
        "exact_recall_at_1": exact_at_1 / total,
        "exact_recall_at_5": exact_at_5 / total,
        "label_recall_at_1": label_at_1 / total,
        "label_recall_at_5": label_at_5 / total,
    }


def compare_clean_noisy(clean_query, clean_docs, test_docs, samples):
    total = len(samples)

    top1_same = 0
    top5_overlap_sum = 0.0

    for i in range(total):
        clean_topk, _ = mips_topk(
            clean_query[i],
            clean_docs
        )

        test_topk, _ = mips_topk(
            clean_query[i],
            test_docs
        )

        if clean_topk[0] == test_topk[0]:
            top1_same += 1

        top5_overlap_sum += len(
            set(clean_topk).intersection(set(test_topk))
        ) / len(clean_topk)

    return {
        "top1_consistency_vs_clean": top1_same / total,
        "top5_overlap_vs_clean": top5_overlap_sum / total,
    }


# =========================
# Main
# =========================

def main():
    print(f"Device: {DEVICE}")

    with open(MOVIE_PATH, "r", encoding="utf-8") as f:
        movie_data = json.load(f)

    movie_data = movie_data[:MAX_SAMPLES]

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

    queries = [x["query"] for x in samples]
    docs = [x["doc"] for x in samples]

    with open(CIM_CONFIG_PATH, "r", encoding="utf-8") as f:
        cim_config = json.load(f)

    sigma = cim_config["sigma"]

    results = []

    # =========================
    # Baseline 384
    # =========================

    print("\nLoading baseline MiniLM...")
    base_tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_model = AutoModel.from_pretrained(BASE_MODEL).to(DEVICE)

    base_query_384 = encode_384(
        base_model,
        base_tokenizer,
        queries
    )

    base_doc_384 = encode_384(
        base_model,
        base_tokenizer,
        docs
    )

    result = compute_metrics(
        base_query_384,
        base_doc_384,
        samples
    )

    result["stage"] = "A_baseline_384_clean"
    result["embedding_dim"] = 384

    results.append(result)

    print(json.dumps(result, indent=2))

    del base_model

    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE == "mps":
        torch.mps.empty_cache()

    # =========================
    # Load RoCR
    # =========================

    print("\nLoading strict RoCR model...")

    rocr_tokenizer = AutoTokenizer.from_pretrained(ENCODER_DIR)

    rocr_model = RoCREndToEndModel(
        base_model_name=str(ENCODER_DIR),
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

    rocr_query_384 = encode_rocr_384(
        rocr_model,
        rocr_tokenizer,
        queries
    )

    rocr_doc_384 = encode_rocr_384(
        rocr_model,
        rocr_tokenizer,
        docs
    )

    # =========================
    # B: encoder 384 clean
    # =========================

    result = compute_metrics(
        rocr_query_384,
        rocr_doc_384,
        samples
    )

    result["stage"] = "B_rocr_encoder_384_clean"
    result["embedding_dim"] = 384

    results.append(result)

    print(json.dumps(result, indent=2))

    # =========================
    # C: reshape 64 clean
    # =========================

    rocr_query_64_clean = apply_reshape_clean(
        rocr_model,
        rocr_query_384
    )

    rocr_doc_64_clean = apply_reshape_clean(
        rocr_model,
        rocr_doc_384
    )

    result = compute_metrics(
        rocr_query_64_clean,
        rocr_doc_64_clean,
        samples
    )

    result.update(
        compare_clean_noisy(
            rocr_query_64_clean,
            rocr_doc_64_clean,
            rocr_doc_64_clean,
            samples
        )
    )

    result["stage"] = "C_reshape_64_clean"
    result["embedding_dim"] = 64

    results.append(result)

    print(json.dumps(result, indent=2))

    # =========================
    # D: reshape + quant
    # =========================

    rocr_doc_64_quant = apply_quant(
        rocr_doc_64_clean
    )

    result = compute_metrics(
        rocr_query_64_clean,
        rocr_doc_64_quant,
        samples
    )

    result.update(
        compare_clean_noisy(
            rocr_query_64_clean,
            rocr_doc_64_clean,
            rocr_doc_64_quant,
            samples
        )
    )

    result["stage"] = "D_reshape_64_quant"
    result["embedding_dim"] = 64

    results.append(result)

    print(json.dumps(result, indent=2))

    # =========================
    # E: reshape + quant + noise
    # =========================

    rocr_doc_64_noisy = apply_noise(
        rocr_doc_64_quant,
        sigma=sigma
    )

    result = compute_metrics(
        rocr_query_64_clean,
        rocr_doc_64_noisy,
        samples
    )

    result.update(
        compare_clean_noisy(
            rocr_query_64_clean,
            rocr_doc_64_clean,
            rocr_doc_64_noisy,
            samples
        )
    )

    result["stage"] = "E_reshape_64_quant_noise"
    result["embedding_dim"] = 64
    result["sigma"] = sigma

    results.append(result)

    print(json.dumps(result, indent=2))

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

    print(f"\nSaved results to: {RESULT_PATH}")


if __name__ == "__main__":
    main()