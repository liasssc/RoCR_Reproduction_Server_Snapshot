"""Evaluate DBLP abstract-only RoCR-CDI retrieval-augmented title generation."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from rouge_score import rouge_scorer
except ImportError:  # Reported explicitly at runtime; never auto-installed.
    rouge_scorer = None

from models.rocr_model import DEFAULT_MODEL_PATH, RoCRModel


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_PATH = Path(
    "data/profile_candidate/dblp_cdi_abstract_only_train.json"
)
DEFAULT_TEST_PATH = Path(
    "data/profile_candidate/dblp_cdi_abstract_only_test.json"
)
DEFAULT_CHECKPOINT_ROOT = Path("outputs/checkpoints_global_sigma0p1")
OUTPUT_DIR = ROOT / "outputs/rag"
BASELINE_INITIALIZATION_SEED = 42
EXPECTED_CDI_DATA_NAME = "cdi_dblp_abstract_only_triplets_train.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate DBLP abstract-only RoCR CDI RAG title generation."
    )
    parser.add_argument(
        "--mode", choices=("ideal", "original", "cdi"), required=True
    )
    parser.add_argument("--llm_path", type=Path, required=True)
    parser.add_argument("--train_path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--test_path", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument(
        "--checkpoint_root", type=Path, default=DEFAULT_CHECKPOINT_ROOT
    )
    parser.add_argument("--checkpoint_epoch", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--retrieval_batch_size", type=int, default=128)
    parser.add_argument("--max_queries", type=int, default=None)
    parser.add_argument("--max_profiles", type=int, default=None)
    parser.add_argument("--candidate_pool_size", type=int, default=None)
    parser.add_argument("--candidate_pool_seed", type=int, default=42)
    parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--device_variation_sigma", type=float, default=None)
    parser.add_argument("--output_tag", default=None)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if args.retrieval_batch_size <= 0:
        raise ValueError("retrieval_batch_size must be positive.")
    if args.max_queries is not None and args.max_queries <= 0:
        raise ValueError("max_queries must be positive when provided.")
    if args.max_profiles is not None and args.max_profiles <= 0:
        raise ValueError("max_profiles must be positive when provided.")
    if args.candidate_pool_size is not None and args.candidate_pool_size < 2:
        raise ValueError("candidate_pool_size must be at least 2.")
    if args.top_k <= 0:
        raise ValueError("top_k must be positive.")
    if not 1 <= args.checkpoint_epoch <= 10:
        raise ValueError("checkpoint_epoch must be between 1 and 10.")
    if args.max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive.")
    if (
        args.device_variation_sigma is not None
        and args.device_variation_sigma < 0
    ):
        raise ValueError("device_variation_sigma must be non-negative.")
    if args.output_tag is not None and not re.fullmatch(
        r"[A-Za-z0-9_-]+", args.output_tag
    ):
        raise ValueError(
            "output_tag may contain only letters, digits, underscores, "
            "and hyphens."
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def display_project_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_abstract_records(path: Path, split_name: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"DBLP {split_name} file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        raw_records = json.load(stream)
    if not isinstance(raw_records, list):
        raise TypeError(f"DBLP {split_name} JSON root must be a list.")

    records: list[dict[str, Any]] = []
    seen_source_indices: set[int] = set()
    required = {"source_index", "title", "abstract", "content"}
    for index, record in enumerate(raw_records):
        if not isinstance(record, dict) or not required.issubset(record):
            raise ValueError(f"Invalid DBLP {split_name} record at index {index}.")
        source_index = record["source_index"]
        title = record["title"]
        abstract = record["abstract"]
        content = record["content"]
        if not isinstance(source_index, int) or source_index < 0:
            raise ValueError(f"Invalid source_index in {split_name} record {index}.")
        if source_index in seen_source_indices:
            raise ValueError(
                f"Duplicate source_index in {split_name}: {source_index}."
            )
        if (
            not isinstance(title, str)
            or not title.strip()
            or not isinstance(abstract, str)
            or not abstract.strip()
            or not isinstance(content, str)
            or content != abstract
        ):
            raise ValueError(
                f"Invalid title/abstract/content in {split_name} record {index}."
            )
        seen_source_indices.add(source_index)
        records.append(
            {
                "source_index": source_index,
                "title": title,
                "abstract": abstract,
                "content": content,
            }
        )
    return records


def normalize_abstract(text: str) -> str:
    return " ".join(text.casefold().split())


def count_abstract_overlap(
    train_records: Sequence[dict[str, Any]],
    test_records: Sequence[dict[str, Any]],
) -> int:
    normalized_train = {
        normalize_abstract(record["abstract"]) for record in train_records
    }
    return sum(
        normalize_abstract(record["abstract"]) in normalized_train
        for record in test_records
    )


def build_candidate_pools(
    query_count: int,
    profile_count: int,
    candidate_pool_size: int | None,
    candidate_pool_seed: int,
) -> Tensor | None:
    if candidate_pool_size is None:
        return None
    if candidate_pool_size < 2 or candidate_pool_size > profile_count:
        raise ValueError(
            "candidate_pool_size must be between 2 and the profile count."
        )
    pools = [
        random.Random(candidate_pool_seed + query_index).sample(
            range(profile_count), candidate_pool_size
        )
        for query_index in range(query_count)
    ]
    return torch.tensor(pools, dtype=torch.long, device="cpu")


def audit_cdi_checkpoint_config(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise TypeError("CDI checkpoint config must be an object.")
    if config.get("mode") != "cdi":
        raise ValueError("CDI checkpoint config mode must equal 'cdi'.")
    configured_path = config.get("data_path") or config.get("dataset_path")
    if (
        not isinstance(configured_path, str)
        or not configured_path.endswith(EXPECTED_CDI_DATA_NAME)
    ):
        raise ValueError(
            "CDI checkpoint was not trained on the abstract-only triplets: "
            f"expected path ending in {EXPECTED_CDI_DATA_NAME}."
        )
    expected_dropouts = {
        "anchor_dropout": 0.0,
        "positive_dropout": 0.1,
        "negative_dropout": 0.9,
    }
    for key, expected in expected_dropouts.items():
        value = config.get(key)
        if not isinstance(value, (int, float)) or float(value) != expected:
            raise ValueError(
                f"CDI checkpoint {key} must be {expected}, got {value!r}."
            )
    return dict(config)


def build_baseline_model(
    device: str | torch.device | None,
    sigma_override: float | None,
) -> RoCRModel:
    set_seed(BASELINE_INITIALIZATION_SEED)
    model = RoCRModel(
        model_path=DEFAULT_MODEL_PATH,
        embedding_dim=64,
        precision="int8",
        device_name="FeFET2",
        device_variation_sigma=sigma_override,
        device=device,
    )
    model.eval()
    return model


def load_cdi_model(
    checkpoint_path: Path,
    device: str | torch.device | None,
    sigma_override: float | None,
) -> tuple[RoCRModel, dict[str, Any]]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"CDI checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid CDI checkpoint: {checkpoint_path}")
    config = audit_cdi_checkpoint_config(checkpoint.get("config"))
    checkpoint_sigma = config.get("device_variation_sigma")
    effective_sigma = (
        sigma_override if sigma_override is not None else checkpoint_sigma
    )
    model = RoCRModel(
        model_path=DEFAULT_MODEL_PATH,
        embedding_dim=int(config.get("embedding_dim", 64)),
        precision=str(config.get("precision", "int8")),
        device_name=str(config.get("device_name", "FeFET2")),
        device_variation_sigma=effective_sigma,
        device=device,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, config


def noise_configuration(
    model: RoCRModel,
    sigma_override: float | None,
) -> dict[str, Any]:
    effective_sigma = model.device_variation.global_sigma
    return {
        "device_name": model.device_variation.device_name,
        "device_variation_sigma_override": sigma_override,
        "effective_device_variation_sigma": effective_sigma,
        "noise_model": (
            "global_uniform_sigma"
            if effective_sigma is not None
            else "device2_level_dependent_sigma"
        ),
    }


def check_finite(tensor: Tensor, description: str) -> None:
    if not bool(torch.isfinite(tensor).all().item()):
        raise RuntimeError(f"Non-finite tensor: {description}.")


@torch.inference_mode()
def encode_queries(
    model: RoCRModel,
    abstracts: Sequence[str],
    batch_size: int,
) -> Tensor:
    batches: list[Tensor] = []
    for start in tqdm(
        range(0, len(abstracts), batch_size), desc="Encode query abstracts"
    ):
        output = model(abstracts[start:start + batch_size], dropout_rate=0.0)
        embedding = output["embedding_clean"]
        check_finite(embedding, "clean query embeddings")
        batches.append(embedding)
    return torch.cat(batches, dim=0)


@torch.inference_mode()
def encode_profiles(
    model: RoCRModel,
    abstracts: Sequence[str],
    batch_size: int,
) -> tuple[Tensor, Tensor]:
    clean_batches: list[Tensor] = []
    noisy_batches: list[Tensor] = []
    for start in tqdm(
        range(0, len(abstracts), batch_size), desc="Encode profile abstracts"
    ):
        output = model(abstracts[start:start + batch_size], dropout_rate=0.0)
        clean = output["embedding_clean"]
        noisy = output["embedding_noisy"]
        check_finite(clean, "clean profile embeddings")
        check_finite(noisy, "noisy profile embeddings")
        clean_batches.append(clean)
        noisy_batches.append(noisy)
    return torch.cat(clean_batches, dim=0), torch.cat(noisy_batches, dim=0)


@torch.inference_mode()
def retrieve_top_k(
    query_embeddings: Tensor,
    profile_embeddings: Tensor,
    candidate_pools: Tensor | None,
    top_k: int,
    batch_size: int,
) -> list[list[int]]:
    retrieved: list[list[int]] = []
    for start in tqdm(
        range(0, query_embeddings.shape[0], batch_size), desc="Raw MIPS retrieval"
    ):
        query_batch = query_embeddings[start:start + batch_size]
        if candidate_pools is None:
            scores = query_batch @ profile_embeddings.T
            check_finite(scores, "global raw-inner-product scores")
            global_indices = torch.topk(scores, k=top_k, dim=1).indices
        else:
            pool_indices = candidate_pools[
                start:start + query_batch.shape[0]
            ].to(query_batch.device)
            candidates = profile_embeddings[pool_indices]
            scores = torch.bmm(candidates, query_batch.unsqueeze(2)).squeeze(2)
            check_finite(scores, "candidate-pool raw-inner-product scores")
            local_indices = torch.topk(scores, k=top_k, dim=1).indices
            global_indices = torch.gather(pool_indices, 1, local_indices)
        retrieved.extend(
            [[int(index) for index in row] for row in global_indices.cpu().tolist()]
        )
    return retrieved


def build_rag_prompt(
    query_abstract: str,
    retrieved_records: Sequence[dict[str, Any]],
) -> str:
    examples = []
    for rank, record in enumerate(retrieved_records, start=1):
        examples.append(
            f"Example {rank}:\n"
            f"Abstract: {record['abstract']}\n"
            f"Title: {record['title']}"
        )
    return (
        "Predict the paper title from its abstract.\n\n"
        "Retrieved examples, ordered from highest to lowest retrieval score:\n"
        + "\n\n".join(examples)
        + "\n\nQuery abstract:\n"
        + query_abstract
        + "\n\nOnly output the predicted title and no explanation."
    )


def clean_prediction(text: str) -> str:
    prediction = text.strip()
    return re.sub(r"^Title\s*:\s*", "", prediction, count=1, flags=re.IGNORECASE).strip()


def load_llm(llm_path: Path, device: torch.device) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(
        str(llm_path), local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("LLM tokenizer has neither pad nor EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        str(llm_path), local_files_only=True, torch_dtype="auto"
    )
    model.to(device)
    model.eval()
    return tokenizer, model


def generate_predictions(
    prompts: Sequence[str],
    tokenizer: Any,
    llm: Any,
    batch_size: int,
    max_new_tokens: int,
    device: torch.device,
) -> list[str]:
    if not tokenizer.chat_template:
        raise RuntimeError("The local instruction tokenizer has no chat template.")
    outputs: list[str] = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(prompts), batch_size), desc="Gemma generation"):
            rendered = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for prompt in prompts[start:start + batch_size]
            ]
            tokens = tokenizer(
                rendered,
                padding=True,
                truncation=True,
                add_special_tokens=False,
                return_tensors="pt",
            )
            tokens = {key: value.to(device) for key, value in tokens.items()}
            generated = llm.generate(
                **tokens,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            prompt_length = tokens["input_ids"].shape[1]
            outputs.extend(
                tokenizer.batch_decode(
                    generated[:, prompt_length:], skip_special_tokens=True
                )
            )
    if len(outputs) != len(prompts):
        raise RuntimeError("LLM output count does not match prompt count.")
    return outputs


def sigma_suffix(sigma: float | None) -> str:
    if sigma is None:
        return "_sigma_device2"
    value = format(sigma, ".12g").replace("-", "m").replace("+", "")
    return "_global_sigma" + value.replace(".", "p")


def pool_suffix(pool_size: int | None, pool_seed: int) -> str:
    if pool_size is None:
        return f"_poolglobal_poolseed{pool_seed}"
    return f"_pool{pool_size}_poolseed{pool_seed}"


def output_path_for(args: argparse.Namespace) -> Path:
    suffix = sigma_suffix(args.device_variation_sigma)
    suffix += pool_suffix(args.candidate_pool_size, args.candidate_pool_seed)
    suffix += f"_topk{args.top_k}_epoch{args.checkpoint_epoch}"
    if args.output_tag is not None:
        suffix += f"_{args.output_tag}"
    return OUTPUT_DIR / f"dblp_cdi_rag_{args.mode}_seed{args.seed}{suffix}.json"


def main() -> None:
    args = parse_args()
    validate_args(args)
    if rouge_scorer is None:
        raise RuntimeError(
            "Missing dependency 'rouge_score'. Install it in the evaluation "
            "environment; this script will not install packages automatically."
        )

    train_path = resolve_project_path(args.train_path)
    test_path = resolve_project_path(args.test_path)
    checkpoint_root = resolve_project_path(args.checkpoint_root)
    llm_path = resolve_project_path(args.llm_path)
    if not llm_path.is_dir():
        raise FileNotFoundError(f"Local LLM path not found: {llm_path}")

    train_records = load_abstract_records(train_path, "train")
    test_records = load_abstract_records(test_path, "test")
    overlap_count = count_abstract_overlap(train_records, test_records)
    if overlap_count:
        raise RuntimeError(
            f"Normalized train/test abstract overlap detected: {overlap_count}."
        )
    if args.max_profiles is not None:
        train_records = train_records[:args.max_profiles]
    if args.max_queries is not None:
        test_records = test_records[:args.max_queries]
    if len(train_records) < 2 or not test_records:
        raise ValueError("Evaluation requires at least two profiles and one query.")

    candidates_per_query = (
        len(train_records)
        if args.candidate_pool_size is None
        else args.candidate_pool_size
    )
    if candidates_per_query > len(train_records):
        raise ValueError("candidate_pool_size exceeds the profile count.")
    if args.top_k > candidates_per_query:
        raise ValueError("top_k exceeds the number of candidates per query.")
    candidate_pools = build_candidate_pools(
        len(test_records),
        len(train_records),
        args.candidate_pool_size,
        args.candidate_pool_seed,
    )

    output_path = output_path_for(args)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite output: {output_path}")

    selected_device = torch.device(
        args.device
        if args.device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint_path: Path | None = None
    checkpoint_config: dict[str, Any] | None = None
    if args.mode in {"ideal", "original"}:
        model = build_baseline_model(selected_device, args.device_variation_sigma)
    else:
        checkpoint_path = (
            checkpoint_root / "cdi" / f"epoch_{args.checkpoint_epoch}.pt"
        )
        model, checkpoint_config = load_cdi_model(
            checkpoint_path, selected_device, args.device_variation_sigma
        )
    noise_audit = noise_configuration(model, args.device_variation_sigma)

    # Only abstracts enter retrieval. Query forward computes unused noise, so
    # reset the device-noise seed immediately before profile encoding.
    query_embeddings = encode_queries(
        model,
        [record["abstract"] for record in test_records],
        args.retrieval_batch_size,
    )
    set_seed(args.seed)
    clean_profiles, noisy_profiles = encode_profiles(
        model,
        [record["abstract"] for record in train_records],
        args.retrieval_batch_size,
    )
    profile_embeddings = (
        clean_profiles if args.mode == "ideal" else noisy_profiles
    )
    retrieved_indices = retrieve_top_k(
        query_embeddings,
        profile_embeddings,
        candidate_pools,
        args.top_k,
        args.retrieval_batch_size,
    )
    del model, query_embeddings, clean_profiles, noisy_profiles, profile_embeddings
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    prompts: list[str] = []
    retrieval_rows: list[dict[str, Any]] = []
    for query_record, indices in zip(test_records, retrieved_indices):
        examples = [train_records[index] for index in indices]
        prompts.append(build_rag_prompt(query_record["abstract"], examples))
        first = examples[0]
        retrieval_rows.append(
            {
                "query_id": str(query_record["source_index"]),
                "gold_title": query_record["title"],
                "retrieved_profile_id": str(first["source_index"]),
                "retrieved_title": first["title"],
                "retrieved_abstract": first["abstract"],
                "retrieved_profiles": [
                    {
                        "profile_id": str(record["source_index"]),
                        "title": record["title"],
                        "abstract": record["abstract"],
                    }
                    for record in examples
                ],
            }
        )

    set_seed(args.seed)
    tokenizer, llm = load_llm(llm_path, selected_device)
    raw_outputs = generate_predictions(
        prompts,
        tokenizer,
        llm,
        args.batch_size,
        args.max_new_tokens,
        selected_device,
    )
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rougeL"], use_stemmer=True
    )
    results: list[dict[str, Any]] = []
    for row, raw_output in zip(retrieval_rows, raw_outputs):
        prediction = clean_prediction(raw_output)
        scores = scorer.score(row["gold_title"], prediction)
        results.append(
            {
                **row,
                "raw_output": raw_output,
                "prediction": prediction,
                "rouge1_fmeasure": float(scores["rouge1"].fmeasure),
                "rougeL_fmeasure": float(scores["rougeL"].fmeasure),
            }
        )
    queries = len(results)
    mean_rouge1 = sum(row["rouge1_fmeasure"] for row in results) / queries
    mean_rouge_l = sum(row["rougeL_fmeasure"] for row in results) / queries

    payload = {
        "mode": args.mode,
        "seed": args.seed,
        "baseline_initialization_seed": BASELINE_INITIALIZATION_SEED,
        "train_path": display_project_path(train_path),
        "test_path": display_project_path(test_path),
        "train_profiles": len(train_records),
        "test_queries": len(test_records),
        "train_test_abstract_overlap_count": overlap_count,
        "checkpoint_root": display_project_path(checkpoint_root),
        "checkpoint_epoch": args.checkpoint_epoch,
        "checkpoint": (
            display_project_path(checkpoint_path)
            if checkpoint_path is not None
            else None
        ),
        "checkpoint_config": checkpoint_config,
        **noise_audit,
        "retrieval_score": "raw_inner_product",
        "profile_embedding_type": (
            "clean" if args.mode == "ideal" else "noisy"
        ),
        "candidate_pool_size": args.candidate_pool_size,
        "candidate_pool_seed": args.candidate_pool_seed,
        "candidate_pool_strategy": (
            "global_profile_bank"
            if candidate_pools is None
            else "per_query_deterministic_uniform_without_replacement"
        ),
        "candidates_per_query": candidates_per_query,
        "top_k": args.top_k,
        "queries": queries,
        "rouge1_fmeasure": mean_rouge1,
        "rougeL_fmeasure": mean_rouge_l,
        "generation_config": {
            "llm_path": display_project_path(llm_path),
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
            "chat_template": True,
        },
        "results": results,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    print(
        json.dumps(
            {
                "mode": args.mode,
                "queries": queries,
                "rouge1_fmeasure": mean_rouge1,
                "rougeL_fmeasure": mean_rouge_l,
                "output": str(output_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
