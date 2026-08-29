"""Diagnose DBLP RAG retrieval directly in frozen 384d teacher space.

This is not an official RoCR mode.  A single run compares unnormalized raw
inner-product retrieval with cosine retrieval using the same frozen Sentence
Transformer embeddings and the same deterministic local Gemma generator.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from rouge_score import rouge_scorer
except ImportError:  # Reported at runtime; never installed automatically.
    rouge_scorer = None

from models.rocr_model import DEFAULT_MODEL_PATH, RoCRModel


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_PATH = Path(
    "data/profile_candidate/dblp_cdi_abstract_only_train_eval_unique.json"
)
DEFAULT_TEST_PATH = Path(
    "data/profile_candidate/dblp_cdi_abstract_only_test_eval_unique.json"
)
DEFAULT_REFERENCE_ROOT = Path(
    "outputs/checkpoints_cdi_v3_frozen_encoder_global_sigma0p1"
)
DEFAULT_OUTPUT_DIR = Path("outputs/rag")
EXPECTED_FULL_PROFILE_COUNT = 35937
BASELINE_INITIALIZATION_SEED = 42
MODE_RAW = "teacher384_raw_mips"
MODE_COSINE = "teacher384_cosine"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen 384d teacher retrieval with DBLP RAG."
    )
    parser.add_argument("--llm_path", type=Path, required=True)
    parser.add_argument("--train_path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--test_path", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument(
        "--reference_checkpoint_root", type=Path, default=DEFAULT_REFERENCE_ROOT
    )
    parser.add_argument("--checkpoint_epoch", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--retrieval_batch_size", type=int, default=128)
    parser.add_argument("--query_batch_size", type=int, default=128)
    parser.add_argument("--max_queries", type=int, default=100)
    parser.add_argument("--max_profiles", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--manifest_path", type=Path, default=None)
    parser.add_argument("--output_tag", default="diagnostic")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.checkpoint_epoch <= 0:
        raise ValueError("checkpoint_epoch must be positive.")
    if args.batch_size <= 0 or args.retrieval_batch_size <= 0 or args.query_batch_size <= 0:
        raise ValueError("All batch sizes must be positive.")
    if args.max_queries <= 0:
        raise ValueError("max_queries must be positive.")
    if args.max_profiles is not None and args.max_profiles <= 1:
        raise ValueError("max_profiles must exceed one when supplied.")
    if args.max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive.")
    if args.top_k != 1:
        raise ValueError("This diagnostic requires top_k=1.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.output_tag):
        raise ValueError("output_tag may contain only letters, digits, '_' and '-'.")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def display(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_dict_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def validate_encoder_sha256(before: str, after: str) -> None:
    if before != after:
        raise RuntimeError(
            "Reference checkpoint changed the frozen Sentence Transformer."
        )


def load_records(path: Path, split: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"DBLP {split} file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list):
        raise TypeError(f"DBLP {split} JSON root must be a list.")
    required = {"source_index", "title", "abstract", "content"}
    seen: set[int] = set()
    checked: list[dict[str, Any]] = []
    for position, record in enumerate(records):
        if not isinstance(record, dict) or not required.issubset(record):
            raise ValueError(f"Invalid {split} record at position {position}.")
        source_index = record["source_index"]
        if not isinstance(source_index, int) or source_index < 0 or source_index in seen:
            raise ValueError(f"Invalid or duplicate {split} source_index at {position}.")
        title, abstract, content = record["title"], record["abstract"], record["content"]
        if (
            not isinstance(title, str) or not title.strip()
            or not isinstance(abstract, str) or not abstract.strip()
            or not isinstance(content, str) or not content.strip()
            or content != abstract
        ):
            raise ValueError(f"Invalid {split} title/abstract/content at {position}.")
        seen.add(source_index)
        checked.append(
            {
                "position": position,
                "source_index": source_index,
                "title": title,
                "abstract": abstract,
                "content": content,
            }
        )
    return checked


def normalize_abstract(text: str) -> str:
    return " ".join(text.casefold().split())


def train_test_overlap(train: Sequence[dict[str, Any]], test: Sequence[dict[str, Any]]) -> int:
    train_values = {normalize_abstract(record["abstract"]) for record in train}
    return sum(normalize_abstract(record["abstract"]) in train_values for record in test)


def select_queries(
    test: Sequence[dict[str, Any]],
    manifest_path: Path | None,
    test_sha256: str,
    max_queries: int,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    if manifest_path is None:
        return list(test[:max_queries]), None
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("records"), list):
        raise ValueError("Manifest must contain a records array.")
    if manifest.get("input_sha256") != test_sha256:
        raise ValueError("Manifest input SHA-256 does not match the test file.")
    selected: list[dict[str, Any]] = []
    seen: set[int] = set()
    for item in manifest["records"]:
        if not isinstance(item, dict) or set(item) != {"index", "source_index"}:
            raise ValueError("Invalid manifest record.")
        position, source_index = item["index"], item["source_index"]
        if not isinstance(position, int) or not 0 <= position < len(test):
            raise ValueError("Manifest index is out of range.")
        if position in seen or test[position]["source_index"] != source_index:
            raise ValueError("Manifest index/source_index mismatch or duplicate.")
        seen.add(position)
        selected.append(test[position])
        if len(selected) == max_queries:
            break
    if not selected:
        raise ValueError("Manifest selected no queries.")
    return selected, manifest


def audit_checkpoint_config(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise TypeError("Reference checkpoint config must be an object.")
    expected = {
        "mode": "cdi",
        "embedding_dim": 64,
        "precision": "int8",
        "device_name": "FeFET2",
        "sentence_encoder_frozen": True,
        "anchor_dropout": 0.0,
        "positive_dropout": 0.1,
        "negative_dropout": 0.9,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Reference checkpoint {key} must be {value!r}.")
    return dict(config)


def load_reference_model(
    checkpoint_root: Path,
    epoch: int,
    device: torch.device,
) -> tuple[RoCRModel, Path, dict[str, Any], dict[str, Any]]:
    checkpoint_path = checkpoint_root / "cdi" / f"epoch_{epoch}.pt"
    config_path = checkpoint_root / "cdi" / "training_config.json"
    if not checkpoint_path.is_file() or not config_path.is_file():
        raise FileNotFoundError("Reference checkpoint or training_config.json is missing.")
    with config_path.open("r", encoding="utf-8") as stream:
        disk_config = audit_checkpoint_config(json.load(stream))
    set_seed(BASELINE_INITIALIZATION_SEED)
    model = RoCRModel(
        model_path=DEFAULT_MODEL_PATH,
        embedding_dim=64,
        precision="int8",
        device_name="FeFET2",
        device_variation_sigma=0.1,
        device=device,
    )
    encoder_sha_before = state_dict_sha256(model.sentence_encoder)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict) or checkpoint.get("epoch") != epoch:
        raise ValueError("Reference checkpoint epoch is invalid.")
    checkpoint_config = audit_checkpoint_config(checkpoint.get("config"))
    if checkpoint_config != disk_config:
        raise ValueError("Checkpoint config differs from training_config.json.")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    encoder_sha_after = state_dict_sha256(model.sentence_encoder)
    validate_encoder_sha256(encoder_sha_before, encoder_sha_after)
    for parameter in model.sentence_encoder.parameters():
        parameter.requires_grad_(False)
    model.eval()
    sha_audit = {
        "base_sentence_encoder_sha256": encoder_sha_before,
        "checkpoint_sentence_encoder_sha256": encoder_sha_after,
        "sentence_encoder_identical": True,
    }
    return model, checkpoint_path, checkpoint_config, sha_audit


def check_teacher_embeddings(embeddings: Tensor, name: str) -> None:
    if embeddings.ndim != 2 or embeddings.shape[1] != 384:
        raise ValueError(f"{name} must have shape (batch, 384), got {tuple(embeddings.shape)}.")
    if not bool(torch.isfinite(embeddings).all()):
        raise RuntimeError(f"{name} contains NaN or Inf.")


@torch.inference_mode()
def encode_teacher(model: RoCRModel, texts: Sequence[str], batch_size: int, label: str) -> Tensor:
    batches: list[Tensor] = []
    for start in tqdm(range(0, len(texts), batch_size), desc=f"Encode {label}"):
        embeddings = model.encode_texts(texts[start:start + batch_size], dropout_rate=0.0)
        check_teacher_embeddings(embeddings, label)
        batches.append(embeddings.cpu())
    return torch.cat(batches)


def retrieve_top1(
    query_embeddings: Tensor,
    profile_embeddings: Tensor,
    batch_size: int,
    *,
    cosine: bool,
) -> tuple[list[int], list[float]]:
    check_teacher_embeddings(query_embeddings, "query embeddings")
    check_teacher_embeddings(profile_embeddings, "profile embeddings")
    queries = F.normalize(query_embeddings, dim=-1) if cosine else query_embeddings
    profiles = F.normalize(profile_embeddings, dim=-1) if cosine else profile_embeddings
    indices: list[int] = []
    values: list[float] = []
    for start in range(0, queries.shape[0], batch_size):
        scores = queries[start:start + batch_size] @ profiles.T
        if not bool(torch.isfinite(scores).all()):
            raise RuntimeError("Retrieval scores contain NaN or Inf.")
        top = torch.topk(scores, k=1, dim=1)
        indices.extend(int(index) for index in top.indices[:, 0])
        values.extend(float(value) for value in top.values[:, 0])
    return indices, values


def build_rag_prompt(query_abstract: str, retrieved_record: dict[str, Any]) -> str:
    """Keep the existing DBLP title-prediction prompt protocol verbatim."""
    example = (
        "Example 1:\n"
        f"Abstract: {retrieved_record['abstract']}\n"
        f"Title: {retrieved_record['title']}"
    )
    return (
        "Predict the paper title from its abstract.\n\n"
        "Retrieved examples, ordered from highest to lowest retrieval score:\n"
        + example
        + "\n\nQuery abstract:\n"
        + query_abstract
        + "\n\nOnly output the predicted title and no explanation."
    )


def clean_prediction(text: str) -> str:
    prediction = text.strip()
    return re.sub(r"^Title\s*:\s*", "", prediction, count=1, flags=re.IGNORECASE).strip()


def load_llm(path: Path, device: torch.device) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    if not tokenizer.chat_template:
        raise RuntimeError("The local instruction tokenizer has no chat template.")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("LLM tokenizer has neither pad nor EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        str(path), local_files_only=True, torch_dtype="auto"
    )
    model.to(device)
    model.eval()
    return tokenizer, model


def render_chat_prompts(prompts: Sequence[str], tokenizer: Any) -> list[str]:
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]


def slice_generated_tokens(generated: Tensor, prompt_token_length: int) -> Tensor:
    if generated.ndim != 2 or not 0 <= prompt_token_length <= generated.shape[1]:
        raise ValueError("Invalid generated tensor or prompt token length.")
    return generated[:, prompt_token_length:]


def generate_predictions(
    prompts: Sequence[str],
    tokenizer: Any,
    llm: Any,
    batch_size: int,
    max_new_tokens: int,
    device: torch.device,
) -> tuple[list[str], list[str]]:
    outputs: list[str] = []
    raw_outputs: list[str] = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(prompts), batch_size), desc="Gemma generation"):
            rendered = render_chat_prompts(prompts[start:start + batch_size], tokenizer)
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
            new_tokens = slice_generated_tokens(generated, tokens["input_ids"].shape[1])
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            raw_outputs.extend(decoded)
            outputs.extend(clean_prediction(text) for text in decoded)
    if len(outputs) != len(prompts):
        raise RuntimeError("Generation output count does not match prompt count.")
    return raw_outputs, outputs


def context_audit(
    prompts: Sequence[str],
    tokenizer: Any,
    llm: Any,
    max_new_tokens: int,
) -> dict[str, Any]:
    rendered = render_chat_prompts(prompts, tokenizer)
    counts = [
        len(tokenizer(text, truncation=False, add_special_tokens=False)["input_ids"])
        for text in rendered
    ]
    tokenizer_limit = int(tokenizer.model_max_length)
    model_limit = int(getattr(llm.config, "max_position_embeddings", tokenizer_limit))
    effective_limit = min(tokenizer_limit, model_limit)
    return {
        "prompt_token_count_min": min(counts),
        "prompt_token_count_median": float(np.median(counts)),
        "prompt_token_count_p95": float(np.percentile(counts, 95)),
        "prompt_token_count_max": max(counts),
        "tokenizer_truncation_side": tokenizer.truncation_side,
        "tokenizer_model_max_length": tokenizer_limit,
        "model_max_position_embeddings": model_limit,
        "effective_context_limit": effective_limit,
        "exceeding_context_limit_count": sum(
            count + max_new_tokens > effective_limit for count in counts
        ),
    }


def rouge_triplet(
    scorer: Any,
    prediction: str,
    gold: str,
    retrieved: str,
) -> dict[str, float]:
    prediction_gold = scorer.score(gold, prediction)
    retrieved_gold = scorer.score(gold, retrieved)
    prediction_retrieved = scorer.score(retrieved, prediction)
    return {
        "prediction_gold_rouge1": prediction_gold["rouge1"].fmeasure,
        "prediction_gold_rougeL": prediction_gold["rougeL"].fmeasure,
        "retrieved_gold_rouge1": retrieved_gold["rouge1"].fmeasure,
        "retrieved_gold_rougeL": retrieved_gold["rougeL"].fmeasure,
        "prediction_retrieved_rouge1": prediction_retrieved["rouge1"].fmeasure,
        "prediction_retrieved_rougeL": prediction_retrieved["rougeL"].fmeasure,
    }


def aggregate_results(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    metric_names = (
        "prediction_gold_rouge1", "prediction_gold_rougeL",
        "retrieved_gold_rouge1", "retrieved_gold_rougeL",
        "prediction_retrieved_rouge1", "prediction_retrieved_rougeL",
    )
    count = len(results)
    if not count:
        raise ValueError("Cannot aggregate empty results.")
    retrieved_counts = Counter(result["retrieved_profile_source_index"] for result in results)
    return {
        **{name: sum(float(result[name]) for result in results) / count for name in metric_names},
        "prediction_exact_match_gold_count": sum(
            result["prediction"] == result["gold_title"] for result in results
        ),
        "prediction_exact_match_retrieved_title_count": sum(
            result["prediction"] == result["retrieved_title"] for result in results
        ),
        "unique_retrieved_profiles": len(retrieved_counts),
        "max_retrieved_profile_frequency": max(retrieved_counts.values()),
        "max_retrieved_profile_rate": max(retrieved_counts.values()) / count,
    }


def build_mode_results(
    mode: str,
    query_records: Sequence[dict[str, Any]],
    profile_records: Sequence[dict[str, Any]],
    profile_indices: Sequence[int],
    scores: Sequence[float],
    tokenizer: Any,
    llm: Any,
    scorer: Any,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    prompts = [
        build_rag_prompt(query["abstract"], profile_records[index])
        for query, index in zip(query_records, profile_indices)
    ]
    # Gold title is deliberately absent from build_rag_prompt's signature.
    for prompt, query, index in zip(prompts, query_records, profile_indices):
        expected = build_rag_prompt(query["abstract"], profile_records[index])
        if prompt != expected:
            raise RuntimeError("Prompt construction audit failed.")
    set_seed(args.seed)
    raw_outputs, predictions = generate_predictions(
        prompts, tokenizer, llm, args.batch_size, args.max_new_tokens, device
    )
    results: list[dict[str, Any]] = []
    for query, index, score, prompt, raw_output, prediction in zip(
        query_records, profile_indices, scores, prompts, raw_outputs, predictions
    ):
        profile = profile_records[index]
        metrics = rouge_triplet(scorer, prediction, query["title"], profile["title"])
        results.append(
            {
                "query_position": query["position"],
                "query_source_index": query["source_index"],
                "query_abstract": query["abstract"],
                "gold_title": query["title"],
                "retrieved_profile_index": index,
                "retrieved_profile_source_index": profile["source_index"],
                "retrieved_abstract": profile["abstract"],
                "retrieved_title": profile["title"],
                "retrieval_score": score,
                "prompt": prompt,
                "raw_output": raw_output,
                "prediction": prediction,
                **metrics,
            }
        )
    retrieval_name = (
        "raw_inner_product" if mode == MODE_RAW
        else "cosine_via_l2_normalized_inner_product"
    )
    return {
        "mode": mode,
        "retrieval_score": retrieval_name,
        "diagnostic_only": True,
        "metrics": aggregate_results(results),
        "context_audit": context_audit(prompts, tokenizer, llm, args.max_new_tokens),
        "results": results,
    }


def output_path(args: argparse.Namespace, full_bank: bool, query_count: int) -> Path:
    bank = "fullbank" if full_bank else f"smokeprofiles{args.max_profiles}"
    name = (
        f"dblp_teacher384_rag_seed{args.seed}_{bank}_topk1_"
        f"q{query_count}_{args.output_tag}.json"
    )
    return resolve(args.output_dir) / name


def write_exclusive(path: Path, payload: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main() -> None:
    args = parse_args()
    validate_args(args)
    if rouge_scorer is None:
        raise RuntimeError("Missing dependency 'rouge_score'; it will not be installed automatically.")
    train_path, test_path = resolve(args.train_path), resolve(args.test_path)
    llm_path = resolve(args.llm_path)
    reference_root = resolve(args.reference_checkpoint_root)
    manifest_path = resolve(args.manifest_path) if args.manifest_path else None
    if not llm_path.is_dir():
        raise FileNotFoundError(f"Local LLM path not found: {llm_path}")
    train_records, test_records = load_records(train_path, "train"), load_records(test_path, "test")
    if train_test_overlap(train_records, test_records):
        raise RuntimeError("Normalized train/test abstract overlap detected.")
    test_sha = sha256_file(test_path)
    query_records, manifest = select_queries(
        test_records, manifest_path, test_sha, args.max_queries
    )
    full_bank = args.max_profiles is None
    if full_bank:
        if len(train_records) != EXPECTED_FULL_PROFILE_COUNT:
            raise ValueError(f"Formal evaluation requires {EXPECTED_FULL_PROFILE_COUNT} profiles.")
    else:
        train_records = train_records[:args.max_profiles]
    destination = output_path(args, full_bank, len(query_records))
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite output: {destination}")
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    model, checkpoint_path, checkpoint_config, encoder_sha_audit = load_reference_model(
        reference_root, args.checkpoint_epoch, device
    )
    query_embeddings = encode_teacher(
        model, [record["abstract"] for record in query_records],
        args.retrieval_batch_size, "teacher queries",
    )
    profile_embeddings = encode_teacher(
        model, [record["abstract"] for record in train_records],
        args.retrieval_batch_size, "teacher profiles",
    )
    raw_indices, raw_scores = retrieve_top1(
        query_embeddings, profile_embeddings, args.query_batch_size, cosine=False
    )
    cosine_indices, cosine_scores = retrieve_top1(
        query_embeddings, profile_embeddings, args.query_batch_size, cosine=True
    )
    same_count = sum(left == right for left, right in zip(raw_indices, cosine_indices))
    model.to("cpu")
    del model, query_embeddings, profile_embeddings
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tokenizer, llm = load_llm(llm_path, device)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    raw_result = build_mode_results(
        MODE_RAW, query_records, train_records, raw_indices, raw_scores,
        tokenizer, llm, scorer, args, device,
    )
    cosine_result = build_mode_results(
        MODE_COSINE, query_records, train_records, cosine_indices, cosine_scores,
        tokenizer, llm, scorer, args, device,
    )
    del llm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    payload = {
        "experiment": "dblp_teacher384_fullbank_rag",
        "purpose": "diagnose_semantic_loss_before_mlp_reshape",
        "official_rocr_metric": False,
        "diagnostic_only": True,
        "seed": args.seed,
        "reference_checkpoint": display(checkpoint_path),
        "checkpoint_epoch": args.checkpoint_epoch,
        "checkpoint_config_audit": checkpoint_config,
        "encoder_sha256_audit": encoder_sha_audit,
        "train_path": display(train_path),
        "train_sha256": sha256_file(train_path),
        "test_path": display(test_path),
        "test_sha256": test_sha,
        "manifest_path": display(manifest_path),
        "manifest_sha256": sha256_file(manifest_path) if manifest_path else None,
        "manifest_metadata": ({key: value for key, value in manifest.items() if key != "records"} if manifest else None),
        "train_profiles": len(train_records),
        "test_queries_loaded": len(test_records),
        "evaluated_queries": len(query_records),
        "full_profile_bank": full_bank,
        "smoke_profile_limit": None if full_bank else len(train_records),
        "retrieval_input": "abstract_only",
        "title_used_for_retrieval": False,
        "gold_used_for_retrieval": False,
        "gold_used_in_prompt": False,
        "top_k": 1,
        "generation": {
            "llm_path": display(llm_path), "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens, "do_sample": False,
            "chat_template": True,
        },
        "raw_vs_cosine": {
            "raw_vs_cosine_same_top1_count": same_count,
            "raw_vs_cosine_same_top1_rate": same_count / len(query_records),
        },
        MODE_RAW: raw_result,
        MODE_COSINE: cosine_result,
        "metric_definition": {
            "retrieval": "Top-1 over the full train profile bank in frozen 384d teacher space.",
            "raw": "Unnormalized query @ profile.T.",
            "cosine": "Diagnostic-only L2-normalized inner product.",
            "rouge": "Arithmetic mean of per-query ROUGE fmeasure.",
            "prediction_gold": "Generated title compared with the query's own gold title.",
            "retrieved_gold": "Retrieved example title compared with query gold title.",
            "prediction_retrieved": "Generated title compared with retrieved example title.",
        },
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_exclusive(destination, payload)

    raw_metrics, cosine_metrics = raw_result["metrics"], cosine_result["metrics"]
    print(f"Queries: {len(query_records)}")
    print(f"Profiles: {len(train_records)}")
    for label, metrics in (("Raw", raw_metrics), ("Cosine", cosine_metrics)):
        print(f"{label} prediction->gold R1/L: {metrics['prediction_gold_rouge1']:.6f}/{metrics['prediction_gold_rougeL']:.6f}")
        print(f"{label} retrieved->gold R1/L: {metrics['retrieved_gold_rouge1']:.6f}/{metrics['retrieved_gold_rougeL']:.6f}")
        print(f"{label} prediction->retrieved R1/L: {metrics['prediction_retrieved_rouge1']:.6f}/{metrics['prediction_retrieved_rougeL']:.6f}")
    print(f"Raw/cosine same Top-1: {same_count}/{len(query_records)}")
    print(f"Output: {destination}")


if __name__ == "__main__":
    main()
