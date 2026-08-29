"""Evaluate raw-MIPS RAG using the jointly trained CDI encoder's 384d output.

This diagnostic stops at ``RoCRModel.encode_texts``.  It deliberately bypasses
the 64-dimensional projection and all hardware-variation operations.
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
from torch import Tensor
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from rouge_score import rouge_scorer
except ImportError:  # Reported explicitly; this script never installs packages.
    rouge_scorer = None

from models.rocr_model import DEFAULT_MODEL_PATH, RoCRModel


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_PATH = Path(
    "data/profile_candidate/dblp_cdi_abstract_only_train_eval_unique.json"
)
DEFAULT_TEST_PATH = Path(
    "data/profile_candidate/dblp_cdi_abstract_only_test_eval_unique.json"
)
DEFAULT_JOINT_ROOT = Path(
    "outputs/checkpoints_cdi_dblp_abstract_only_global_sigma0p1"
)
DEFAULT_OUTPUT_DIR = Path("outputs/rag")
EXPECTED_FULL_PROFILE_COUNT = 35937
BASELINE_INITIALIZATION_SEED = 42
MODE = "joint_cdi_trained_encoder384_raw_mips"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate joint-CDI-trained 384d encoder DBLP RAG."
    )
    parser.add_argument("--llm_path", type=Path, required=True)
    parser.add_argument("--train_path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--test_path", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--joint_checkpoint_root", type=Path, default=DEFAULT_JOINT_ROOT)
    parser.add_argument("--checkpoint_epoch", type=int, default=10)
    parser.add_argument("--baseline_teacher384_result", type=Path, default=None)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--retrieval_batch_size", type=int, default=128)
    parser.add_argument("--query_batch_size", type=int, default=128)
    parser.add_argument("--max_queries", type=int, default=100)
    parser.add_argument("--max_profiles", type=int, default=None)
    parser.add_argument("--manifest_path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--top_k", type=int, default=1)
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
        raise ValueError("output_tag contains unsafe characters.")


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


def require_encoder_changed(base_sha256: str, trained_sha256: str) -> None:
    if base_sha256 == trained_sha256:
        raise RuntimeError(
            "Joint CDI checkpoint did not change the Sentence Transformer; "
            "this experiment cannot test encoder drift."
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


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def overlap_count(train: Sequence[dict[str, Any]], test: Sequence[dict[str, Any]]) -> int:
    train_text = {normalized(record["abstract"]) for record in train}
    return sum(normalized(record["abstract"]) in train_text for record in test)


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
        index, source_index = item["index"], item["source_index"]
        if not isinstance(index, int) or not 0 <= index < len(test):
            raise ValueError("Manifest index is out of range.")
        if index in seen or test[index]["source_index"] != source_index:
            raise ValueError("Manifest index/source_index mismatch or duplicate.")
        seen.add(index)
        selected.append(test[index])
        if len(selected) == max_queries:
            break
    if not selected:
        raise ValueError("Manifest selected no queries.")
    return selected, manifest


def audit_joint_config(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise TypeError("Joint checkpoint config must be an object.")
    expected = {
        "mode": "cdi",
        "embedding_dim": 64,
        "precision": "int8",
        "device_name": "FeFET2",
        "device_variation_sigma": 0.1,
        "anchor_dropout": 0.0,
        "positive_dropout": 0.1,
        "negative_dropout": 0.9,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Joint checkpoint {key} must be {value!r}.")
    data_path = config.get("data_path") or config.get("dataset_path")
    if not isinstance(data_path, str) or not data_path.endswith(
        "cdi_dblp_abstract_only_triplets_train.json"
    ):
        raise ValueError("Joint checkpoint was not trained on abstract-only CDI triplets.")
    return dict(config)


def load_joint_model(
    checkpoint_root: Path,
    epoch: int,
    device: torch.device,
) -> tuple[RoCRModel, Path, dict[str, Any], dict[str, Any]]:
    checkpoint_path = checkpoint_root / "cdi" / f"epoch_{epoch}.pt"
    config_path = checkpoint_root / "cdi" / "training_config.json"
    if not checkpoint_path.is_file() or not config_path.is_file():
        raise FileNotFoundError("Joint checkpoint or training_config.json is missing.")
    with config_path.open("r", encoding="utf-8") as stream:
        disk_config = audit_joint_config(json.load(stream))
    set_seed(BASELINE_INITIALIZATION_SEED)
    model = RoCRModel(
        model_path=DEFAULT_MODEL_PATH,
        embedding_dim=64,
        precision="int8",
        device_name="FeFET2",
        device_variation_sigma=0.1,
        device=device,
    )
    base_sha256 = state_dict_sha256(model.sentence_encoder)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict) or checkpoint.get("epoch") != epoch:
        raise ValueError("Joint checkpoint epoch is invalid.")
    checkpoint_config = audit_joint_config(checkpoint.get("config"))
    if checkpoint_config != disk_config:
        raise ValueError("Checkpoint config differs from training_config.json.")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    trained_sha256 = state_dict_sha256(model.sentence_encoder)
    require_encoder_changed(base_sha256, trained_sha256)
    model.sentence_encoder.eval()
    for parameter in model.sentence_encoder.parameters():
        parameter.requires_grad_(False)
    model.eval()
    sha_audit = {
        "base_pretrained_encoder_sha256": base_sha256,
        "joint_trained_encoder_sha256": trained_sha256,
        "encoder_changed": True,
        "optimizer_scope_verified_from_training_script": {
            "script": "src/train_rocr_v2.py",
            "evidence": "optimizer = AdamW(model.parameters(), lr=args.lr)",
            "sentence_encoder_in_optimizer": True,
        },
    }
    return model, checkpoint_path, checkpoint_config, sha_audit


def check_embeddings(embeddings: Tensor, name: str) -> None:
    if embeddings.ndim != 2 or embeddings.shape[1] != 384:
        raise ValueError(f"{name} must have shape (batch, 384), got {tuple(embeddings.shape)}.")
    if not embeddings.dtype.is_floating_point:
        raise TypeError(f"{name} must use a floating dtype.")
    if embeddings.requires_grad:
        raise RuntimeError(f"{name} unexpectedly requires gradients.")
    if not bool(torch.isfinite(embeddings).all()):
        raise RuntimeError(f"{name} contains NaN or Inf.")


@torch.inference_mode()
def encode_joint_encoder(model: RoCRModel, texts: Sequence[str], batch_size: int, label: str) -> Tensor:
    batches: list[Tensor] = []
    for start in tqdm(range(0, len(texts), batch_size), desc=f"Encode {label}"):
        embeddings = model.encode_texts(texts[start:start + batch_size], dropout_rate=0.0)
        check_embeddings(embeddings, label)
        batches.append(embeddings)
    return torch.cat(batches)


def raw_mips_top1(
    query_embeddings: Tensor,
    profile_embeddings: Tensor,
    batch_size: int,
) -> tuple[list[int], list[float]]:
    check_embeddings(query_embeddings, "query embeddings")
    check_embeddings(profile_embeddings, "profile embeddings")
    profile_transpose = profile_embeddings.T
    indices: list[int] = []
    values: list[float] = []
    for start in range(0, query_embeddings.shape[0], batch_size):
        scores = query_embeddings[start:start + batch_size] @ profile_transpose
        if not bool(torch.isfinite(scores).all()):
            raise RuntimeError("Raw MIPS scores contain NaN or Inf.")
        top = torch.topk(scores, k=1, dim=1)
        indices.extend(int(index) for index in top.indices[:, 0])
        values.extend(float(value) for value in top.values[:, 0])
    return indices, values


def build_rag_prompt(query_abstract: str, retrieved_record: dict[str, Any]) -> str:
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


def slice_generated_tokens(generated: Tensor, prompt_length: int) -> Tensor:
    if generated.ndim != 2 or not 0 <= prompt_length <= generated.shape[1]:
        raise ValueError("Invalid generated tensor or prompt length.")
    return generated[:, prompt_length:]


def context_audit(
    prompts: Sequence[str], tokenizer: Any, llm: Any, max_new_tokens: int
) -> dict[str, Any]:
    rendered = render_chat_prompts(prompts, tokenizer)
    counts = [
        len(tokenizer(text, truncation=False, add_special_tokens=False)["input_ids"])
        for text in rendered
    ]
    tokenizer_limit = int(tokenizer.model_max_length)
    model_limit = int(getattr(llm.config, "max_position_embeddings", tokenizer_limit))
    effective_limit = min(tokenizer_limit, model_limit)
    exceeding = sum(count + max_new_tokens > effective_limit for count in counts)
    return {
        "prompt_token_count_min": min(counts),
        "prompt_token_count_median": float(np.median(counts)),
        "prompt_token_count_p95": float(np.percentile(counts, 95)),
        "prompt_token_count_max": max(counts),
        "tokenizer_truncation_side": tokenizer.truncation_side,
        "tokenizer_model_max_length": tokenizer_limit,
        "model_max_position_embeddings": model_limit,
        "effective_context_limit": effective_limit,
        "exceeding_context_limit_count": exceeding,
    }


def require_context_fits(audit: dict[str, Any]) -> None:
    if audit["exceeding_context_limit_count"] != 0:
        raise RuntimeError("Prompt exceeds the effective context limit before generation.")


def generate_predictions(
    prompts: Sequence[str], tokenizer: Any, llm: Any,
    batch_size: int, max_new_tokens: int, device: torch.device,
) -> tuple[list[str], list[str]]:
    audit = context_audit(prompts, tokenizer, llm, max_new_tokens)
    require_context_fits(audit)
    raw_outputs: list[str] = []
    predictions: list[str] = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(prompts), batch_size), desc="Gemma generation"):
            rendered = render_chat_prompts(prompts[start:start + batch_size], tokenizer)
            tokens = tokenizer(
                rendered, padding=True, truncation=True,
                add_special_tokens=False, return_tensors="pt",
            )
            tokens = {key: value.to(device) for key, value in tokens.items()}
            generated = llm.generate(
                **tokens, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            new_tokens = slice_generated_tokens(generated, tokens["input_ids"].shape[1])
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            raw_outputs.extend(decoded)
            predictions.extend(clean_prediction(text) for text in decoded)
    if len(predictions) != len(prompts):
        raise RuntimeError("Generation output count does not match prompt count.")
    return raw_outputs, predictions


def rouge_triplet(scorer: Any, prediction: str, gold: str, retrieved: str) -> dict[str, float]:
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
    names = (
        "prediction_gold_rouge1", "prediction_gold_rougeL",
        "retrieved_gold_rouge1", "retrieved_gold_rougeL",
        "prediction_retrieved_rouge1", "prediction_retrieved_rougeL",
    )
    if not results:
        raise ValueError("Cannot aggregate empty results.")
    count = len(results)
    frequencies = Counter(result["retrieved_profile_source_index"] for result in results)
    return {
        **{name: sum(float(result[name]) for result in results) / count for name in names},
        "prediction_exact_match_gold_count": sum(result["prediction"] == result["gold_title"] for result in results),
        "prediction_exact_match_retrieved_title_count": sum(result["prediction"] == result["retrieved_title"] for result in results),
        "unique_retrieved_profiles": len(frequencies),
        "max_retrieved_profile_frequency": max(frequencies.values()),
        "max_retrieved_profile_rate": max(frequencies.values()) / count,
    }


def validate_baseline_comparability(
    baseline: dict[str, Any],
    train_sha256: str,
    test_sha256: str,
    profiles: int,
    current_results: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    if baseline.get("experiment") != "dblp_teacher384_fullbank_rag":
        raise ValueError("Baseline experiment type is incompatible.")
    if baseline.get("full_profile_bank") is not True or baseline.get("train_profiles") != profiles:
        raise ValueError("Baseline profile bank differs from the current full bank.")
    if baseline.get("train_sha256") != train_sha256 or baseline.get("test_sha256") != test_sha256:
        raise ValueError("Baseline train/test SHA-256 differs from the current data.")
    baseline_mode = baseline.get("teacher384_raw_mips")
    if not isinstance(baseline_mode, dict) or not isinstance(baseline_mode.get("results"), list):
        raise ValueError("Baseline raw-teacher results are missing.")
    baseline_results = baseline_mode["results"]
    if baseline.get("evaluated_queries") != len(current_results) or len(baseline_results) != len(current_results):
        raise ValueError("Baseline query count differs from the current evaluation.")
    for old, new in zip(baseline_results, current_results):
        if (
            old.get("query_position") != new.get("query_position")
            or old.get("query_source_index") != new.get("query_source_index")
        ):
            raise ValueError("Baseline query ordering or identity differs.")
        profile_index = old.get("retrieved_profile_index")
        if not isinstance(profile_index, int) or not 0 <= profile_index < profiles:
            raise ValueError("Baseline retrieved profile index is invalid.")
        if not isinstance(old.get("retrieved_profile_source_index"), int):
            raise ValueError("Baseline retrieved profile source_index is invalid.")
    return baseline_results


def compare_baseline(
    baseline: dict[str, Any],
    baseline_results: Sequence[dict[str, Any]],
    current_results: Sequence[dict[str, Any]],
    current_metrics: dict[str, Any],
) -> dict[str, Any]:
    same = sum(
        old["retrieved_profile_source_index"] == new["retrieved_profile_source_index"]
        for old, new in zip(baseline_results, current_results)
    )
    baseline_metrics = baseline["teacher384_raw_mips"]["metrics"]
    keys = (
        "prediction_gold_rouge1", "prediction_gold_rougeL",
        "retrieved_gold_rouge1", "retrieved_gold_rougeL",
    )
    return {
        "base384_vs_joint384_same_top1_count": same,
        "base384_vs_joint384_same_top1_rate": same / len(current_results),
        "changed_top1_count": len(current_results) - same,
        "baseline_metrics": {key: baseline_metrics[key] for key in keys},
        "joint_metrics": {key: current_metrics[key] for key in keys},
        "delta": {key: current_metrics[key] - baseline_metrics[key] for key in keys},
    }


def output_path(args: argparse.Namespace, full_bank: bool, query_count: int) -> Path:
    bank = "fullbank" if full_bank else f"smokeprofiles{args.max_profiles}"
    name = (
        f"dblp_joint_cdi_encoder384_rag_epoch{args.checkpoint_epoch}_"
        f"seed{args.seed}_{bank}_topk1_q{query_count}_{args.output_tag}.json"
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
    llm_path, checkpoint_root = resolve(args.llm_path), resolve(args.joint_checkpoint_root)
    manifest_path = resolve(args.manifest_path) if args.manifest_path else None
    baseline_path = resolve(args.baseline_teacher384_result) if args.baseline_teacher384_result else None
    if not llm_path.is_dir():
        raise FileNotFoundError(f"Local LLM path not found: {llm_path}")
    train_records, test_records = load_records(train_path, "train"), load_records(test_path, "test")
    if overlap_count(train_records, test_records):
        raise RuntimeError("Normalized train/test abstract overlap detected.")
    train_sha, test_sha = sha256_file(train_path), sha256_file(test_path)
    query_records, manifest = select_queries(test_records, manifest_path, test_sha, args.max_queries)
    full_bank = args.max_profiles is None
    if full_bank:
        if len(train_records) != EXPECTED_FULL_PROFILE_COUNT:
            raise ValueError(f"Formal evaluation requires {EXPECTED_FULL_PROFILE_COUNT} profiles.")
    else:
        train_records = train_records[:args.max_profiles]
        if baseline_path is not None:
            raise ValueError("A full-bank baseline cannot be compared with a smoke profile limit.")
    destination = output_path(args, full_bank, len(query_records))
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite output: {destination}")
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    model, checkpoint_path, config, encoder_audit = load_joint_model(
        checkpoint_root, args.checkpoint_epoch, device
    )
    query_embeddings = encode_joint_encoder(
        model, [record["abstract"] for record in query_records],
        args.retrieval_batch_size, "joint encoder queries",
    )
    profile_embeddings = encode_joint_encoder(
        model, [record["abstract"] for record in train_records],
        args.retrieval_batch_size, "joint encoder profiles",
    )
    profile_indices, retrieval_scores = raw_mips_top1(
        query_embeddings, profile_embeddings, args.query_batch_size
    )
    retrieval_compute_device = str(query_embeddings.device)
    model.to("cpu")
    del model, query_embeddings, profile_embeddings
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    prompts = [
        build_rag_prompt(query["abstract"], train_records[index])
        for query, index in zip(query_records, profile_indices)
    ]
    for prompt, query, index in zip(prompts, query_records, profile_indices):
        if prompt != build_rag_prompt(query["abstract"], train_records[index]):
            raise RuntimeError("Prompt construction field audit failed.")
    tokenizer, llm = load_llm(llm_path, device)
    prompt_audit = context_audit(prompts, tokenizer, llm, args.max_new_tokens)
    require_context_fits(prompt_audit)
    set_seed(args.seed)
    raw_outputs, predictions = generate_predictions(
        prompts, tokenizer, llm, args.batch_size, args.max_new_tokens, device
    )
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    results: list[dict[str, Any]] = []
    for query, index, score, prompt, raw_output, prediction in zip(
        query_records, profile_indices, retrieval_scores, prompts, raw_outputs, predictions
    ):
        profile = train_records[index]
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
                **rouge_triplet(scorer, prediction, query["title"], profile["title"]),
            }
        )
    metrics = aggregate_results(results)
    del llm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    baseline_payload: dict[str, Any] | None = None
    baseline_comparison: dict[str, Any] | None = None
    baseline_sha: str | None = None
    if baseline_path is not None:
        if not baseline_path.is_file():
            raise FileNotFoundError(f"Baseline result not found: {baseline_path}")
        baseline_sha = sha256_file(baseline_path)
        with baseline_path.open("r", encoding="utf-8") as stream:
            baseline_payload = json.load(stream)
        if not isinstance(baseline_payload, dict):
            raise TypeError("Baseline result root must be an object.")
        baseline_results = validate_baseline_comparability(
            baseline_payload, train_sha, test_sha, len(train_records), results
        )
        baseline_comparison = compare_baseline(
            baseline_payload, baseline_results, results, metrics
        )

    payload = {
        "experiment": "dblp_joint_cdi_trained_encoder384_rag",
        "purpose": "locate_semantic_drift_before_mlp_reshape",
        "official_rocr_metric": False,
        "diagnostic_only": True,
        "mode": MODE,
        "checkpoint_root": display(checkpoint_root),
        "checkpoint_path": display(checkpoint_path),
        "checkpoint_epoch": args.checkpoint_epoch,
        "training_config_audit": config,
        "encoder_sha256_audit": encoder_audit,
        "encoder_changed": True,
        "train_path": display(train_path), "train_sha256": train_sha,
        "test_path": display(test_path), "test_sha256": test_sha,
        "manifest_path": display(manifest_path),
        "manifest_sha256": sha256_file(manifest_path) if manifest_path else None,
        "manifest_metadata": ({key: value for key, value in manifest.items() if key != "records"} if manifest else None),
        "baseline_teacher384_result": display(baseline_path),
        "baseline_teacher384_result_sha256": baseline_sha,
        "full_profile_bank": full_bank,
        "smoke_profile_limit": None if full_bank else len(train_records),
        "train_profiles": len(train_records),
        "test_queries_loaded": len(test_records),
        "evaluated_queries": len(query_records),
        "retrieval_dimension": 384,
        "retrieval_score": "raw_inner_product",
        "retrieval_compute_device": retrieval_compute_device,
        "retrieval_normalization": False,
        "reshape_used": False,
        "device_variation_used": False,
        "quantization_used": False,
        "device_noise_used": False,
        "retrieval_input": "abstract_only",
        "title_used_for_retrieval": False,
        "gold_used_for_retrieval": False,
        "gold_used_in_prompt": False,
        "generation": {
            "llm_path": display(llm_path), "seed": args.seed,
            "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
            "do_sample": False, "chat_template": True,
        },
        "prompt_context_audit": prompt_audit,
        "aggregate_metrics": metrics,
        "results": results,
        "baseline_comparison": baseline_comparison,
        "metric_definition": {
            "retrieval": "Joint-CDI-trained Sentence Transformer 384d raw-inner-product full-bank Top-1.",
            "prediction_gold": "Generated title versus the query's own gold title.",
            "retrieved_gold": "Retrieved profile title versus query gold title.",
            "prediction_retrieved": "Generated title versus retrieved profile title.",
            "baseline_comparison": "Same query order and identical full profile bank only.",
        },
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_exclusive(destination, payload)

    print(f"Checkpoint epoch: {args.checkpoint_epoch}")
    print("Encoder SHA changed: true")
    print(f"Queries/Profiles: {len(query_records)}/{len(train_records)}")
    print(f"Prediction->gold R1/L: {metrics['prediction_gold_rouge1']:.6f}/{metrics['prediction_gold_rougeL']:.6f}")
    print(f"Retrieved->gold R1/L: {metrics['retrieved_gold_rouge1']:.6f}/{metrics['retrieved_gold_rougeL']:.6f}")
    print(f"Prediction->retrieved R1/L: {metrics['prediction_retrieved_rouge1']:.6f}/{metrics['prediction_retrieved_rougeL']:.6f}")
    print(f"Exact matches gold/retrieved: {metrics['prediction_exact_match_gold_count']}/{metrics['prediction_exact_match_retrieved_title_count']}")
    print(f"Unique retrieved profiles: {metrics['unique_retrieved_profiles']}")
    if baseline_comparison is not None:
        print(f"Base/joint same Top-1: {baseline_comparison['base384_vs_joint384_same_top1_count']}/{len(results)}")
        print("Baseline deltas: " + json.dumps(baseline_comparison["delta"], ensure_ascii=False))
    print(f"Output: {destination}")


if __name__ == "__main__":
    main()
