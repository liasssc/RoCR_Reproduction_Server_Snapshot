"""Evaluate RoCR v2 retrieval-augmented generation on LaMP2 Movie test."""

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
from transformers import AutoModelForCausalLM, AutoTokenizer

from models.rocr_model import DEFAULT_MODEL_PATH, RoCRModel


ROOT = Path(__file__).resolve().parents[1]
TEST_INPUTS_PATH = ROOT / "data/lamp2/user_based/test_inputs.json"
TEST_OUTPUTS_PATH = ROOT / "data/lamp2/user_based/test_outputs.json"
DEFAULT_CHECKPOINT_ROOT = ROOT / "outputs/checkpoints"
CHECKPOINT_PATHS = {
    "cde": DEFAULT_CHECKPOINT_ROOT / "cde/epoch_10.pt",
    "cdi": DEFAULT_CHECKPOINT_ROOT / "cdi/epoch_10.pt",
}
OUTPUT_DIR = ROOT / "outputs/rag"

VALID_LABELS = (
    "sci-fi",
    "based on a book",
    "comedy",
    "action",
    "twist ending",
    "dystopia",
    "dark comedy",
    "classic",
    "psychology",
    "fantasy",
    "romance",
    "thought-provoking",
    "social commentary",
    "violence",
    "true story",
)
VALID_LABEL_SET = set(VALID_LABELS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate RoCR v2 RAG on LaMP2 Movie test."
    )
    parser.add_argument(
        "--mode",
        choices=("ideal", "original", "cde", "cdi"),
        required=True,
    )
    parser.add_argument("--llm_path", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--max_queries", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=10)
    parser.add_argument(
        "--device_variation_sigma",
        type=float,
        default=None,
        help=(
            "Optional uniform FeFET2 cell sigma override. When omitted, "
            "Original uses Device-2 level sigmas and checkpoints keep their "
            "saved configuration."
        ),
    )
    parser.add_argument(
        "--checkpoint_root",
        type=Path,
        default=Path("outputs/checkpoints"),
        help="Checkpoint root; relative paths are resolved from project ROOT.",
    )
    parser.add_argument(
        "--output_tag",
        default=None,
        help="Optional safe suffix containing letters, digits, '_' or '-'.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be positive.")
    if args.max_queries is not None and args.max_queries <= 0:
        raise ValueError("--max_queries must be positive when provided.")
    if args.max_new_tokens <= 0:
        raise ValueError("--max_new_tokens must be positive.")
    if (
        args.device_variation_sigma is not None
        and args.device_variation_sigma < 0
    ):
        raise ValueError("--device_variation_sigma must be non-negative.")
    if not args.llm_path.is_dir():
        raise FileNotFoundError(f"Local LLM path not found: {args.llm_path}")
    if args.output_tag is not None and not re.fullmatch(
        r"[A-Za-z0-9_-]+",
        args.output_tag,
    ):
        raise ValueError(
            "--output_tag may contain only letters, digits, underscores, "
            "and hyphens."
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required test file not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def load_test_data(
    max_queries: int | None,
) -> list[dict[str, Any]]:
    test_inputs = load_json(TEST_INPUTS_PATH)
    test_outputs = load_json(TEST_OUTPUTS_PATH)
    if not isinstance(test_inputs, list):
        raise TypeError("test_inputs.json must contain a JSON array.")
    if not isinstance(test_outputs, dict):
        raise TypeError("test_outputs.json must contain a JSON object.")
    gold_records = test_outputs.get("golds")
    if not isinstance(gold_records, list):
        raise TypeError("test_outputs.json must contain a golds array.")

    gold_by_id: dict[str, str] = {}
    for index, gold_record in enumerate(gold_records):
        if not isinstance(gold_record, dict):
            raise TypeError(f"Gold record {index} is not an object.")
        query_id = str(gold_record.get("id", "")).strip()
        gold_label = str(gold_record.get("output", "")).strip().lower()
        if not query_id or gold_label not in VALID_LABEL_SET:
            raise ValueError(f"Invalid gold record at index {index}.")
        if query_id in gold_by_id:
            raise ValueError(f"Duplicate gold query id: {query_id}")
        gold_by_id[query_id] = gold_label

    merged: list[dict[str, Any]] = []
    seen_input_ids: set[str] = set()
    duplicate_input_ids: set[str] = set()
    for index, test_record in enumerate(test_inputs):
        if not isinstance(test_record, dict):
            raise TypeError(f"Test input {index} is not an object.")
        query_id = str(test_record.get("id", "")).strip()
        query_text = test_record.get("input")
        profiles = test_record.get("profile")
        if (
            not query_id
            or not isinstance(query_text, str)
            or not query_text.strip()
            or not isinstance(profiles, list)
            or not profiles
        ):
            raise ValueError(f"Invalid test input at index {index}.")
        if query_id not in gold_by_id:
            raise KeyError(f"No gold output for query id: {query_id}")
        if query_id in seen_input_ids:
            duplicate_input_ids.add(query_id)
        seen_input_ids.add(query_id)
        merged.append(
            {
                "id": query_id,
                "input": query_text,
                "profile": profiles,
                "gold_label": gold_by_id[query_id],
            }
        )

    if duplicate_input_ids:
        duplicates = ", ".join(sorted(duplicate_input_ids))
        raise ValueError(f"Duplicate test input query ids: {duplicates}")

    if max_queries is not None:
        merged = merged[:max_queries]
    return merged


def checkpoint_model_kwargs(config: Any) -> dict[str, Any]:
    """Read only constructor settings that affect checkpoint compatibility."""
    if not isinstance(config, dict):
        return {}
    kwargs: dict[str, Any] = {}
    if isinstance(config.get("embedding_dim"), int):
        kwargs["embedding_dim"] = config["embedding_dim"]
    if isinstance(config.get("precision"), str):
        kwargs["precision"] = config["precision"]
    if isinstance(config.get("device_name"), str):
        kwargs["device_name"] = config["device_name"]
    device_variation_sigma = config.get("device_variation_sigma")
    if device_variation_sigma is None or isinstance(
        device_variation_sigma,
        (int, float),
    ):
        kwargs["device_variation_sigma"] = device_variation_sigma
    return kwargs


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def checkpoint_paths_for_root(checkpoint_root: Path) -> dict[str, Path]:
    return {
        "cde": checkpoint_root / "cde/epoch_10.pt",
        "cdi": checkpoint_root / "cdi/epoch_10.pt",
    }


def display_project_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def build_rocr_model(
    mode: str,
    device: torch.device,
    device_variation_sigma_override: float | None = None,
    checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT,
) -> RoCRModel:
    if mode in {"ideal", "original"}:
        # Ideal and Original share one fixed, untrained baseline parameter
        # initialization. Evaluation seed changes must not alter these weights.
        set_seed(42)
        model = RoCRModel(
            model_path=DEFAULT_MODEL_PATH,
            device_variation_sigma=device_variation_sigma_override,
            device=device,
        )
        model.eval()
        return model

    checkpoint_path = checkpoint_paths_for_root(checkpoint_root)[mode]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"RoCR {mode.upper()} checkpoint not found: {checkpoint_path}"
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Invalid checkpoint object: {checkpoint_path}")
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise KeyError(
            f"Checkpoint has no model_state_dict: {checkpoint_path}"
        )
    model_kwargs = checkpoint_model_kwargs(checkpoint.get("config"))
    if device_variation_sigma_override is not None:
        model_kwargs["device_variation_sigma"] = (
            device_variation_sigma_override
        )
    model = RoCRModel(
        model_path=DEFAULT_MODEL_PATH,
        device=device,
        **model_kwargs,
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def noise_configuration(
    model: RoCRModel,
    device_variation_sigma_override: float | None,
) -> dict[str, Any]:
    effective_sigma = model.device_variation.global_sigma
    return {
        "device_name": model.device_variation.device_name,
        "device_variation_sigma_override": (
            device_variation_sigma_override
        ),
        "effective_device_variation_sigma": effective_sigma,
        "noise_model": (
            "global_uniform_sigma"
            if effective_sigma is not None
            else "device2_level_dependent_sigma"
        ),
    }


def sigma_output_suffix(device_variation_sigma: float | None) -> str:
    if device_variation_sigma is None:
        return ""
    value = format(device_variation_sigma, ".12g")
    safe_value = value.replace("-", "m").replace("+", "").replace(".", "p")
    return f"_global_sigma{safe_value}"


def output_tag_suffix(output_tag: str | None) -> str:
    return f"_{output_tag}" if output_tag is not None else ""


def batched_embeddings(
    model: RoCRModel,
    texts: Sequence[str],
    *,
    batch_size: int,
    noisy: bool,
) -> Tensor:
    output_key = "embedding_noisy" if noisy else "embedding_clean"
    embeddings: list[Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            output = model(batch, dropout_rate=0.0)
            embedding = output.get(output_key)
            if not isinstance(embedding, Tensor) or embedding.ndim != 2:
                raise RuntimeError(f"Invalid RoCR output: {output_key}")
            if not bool(torch.isfinite(embedding).all().item()):
                raise RuntimeError(f"Non-finite RoCR output: {output_key}")
            embeddings.append(embedding)
    if not embeddings:
        raise ValueError("Cannot embed an empty text collection.")
    return torch.cat(embeddings, dim=0)


def validate_profile(profile: Any, query_id: str, index: int) -> dict[str, str]:
    if not isinstance(profile, dict):
        raise TypeError(f"Profile {index} for query {query_id} is invalid.")
    profile_id = str(profile.get("id", "")).strip()
    tag = profile.get("tag")
    description = profile.get("description")
    if (
        not profile_id
        or not isinstance(tag, str)
        or not tag.strip()
        or not isinstance(description, str)
        or not description.strip()
    ):
        raise ValueError(f"Profile {index} for query {query_id} is invalid.")
    return {
        "id": profile_id,
        "tag": tag.strip(),
        "description": description.strip(),
    }


def extract_movie_description(query_text: str) -> str:
    if not isinstance(query_text, str):
        raise TypeError("LaMP2 query text must be a string.")
    matches = list(re.finditer(r"description\s*:", query_text, re.IGNORECASE))
    if not matches:
        raise ValueError("LaMP2 query contains no description: field.")
    description = query_text[matches[-1].end() :].strip()
    if not description:
        raise ValueError("LaMP2 query movie description is empty.")
    return description


def retrieve_top1(
    model: RoCRModel,
    query_text: str,
    profiles: list[Any],
    *,
    mode: str,
    batch_size: int,
    query_id: str,
) -> dict[str, str]:
    checked_profiles = [
        validate_profile(profile, query_id, index)
        for index, profile in enumerate(profiles)
    ]
    descriptions = [profile["description"] for profile in checked_profiles]

    # MIPS uses raw model outputs: no external normalization or cosine.
    retrieval_query = extract_movie_description(query_text)
    query_embedding = batched_embeddings(
        model,
        [retrieval_query],
        batch_size=1,
        noisy=False,
    )[0]
    profile_embeddings = batched_embeddings(
        model,
        descriptions,
        batch_size=batch_size,
        noisy=mode != "ideal",
    )
    scores = profile_embeddings @ query_embedding
    top_index = int(torch.argmax(scores).item())
    return checked_profiles[top_index]


def build_rag_prompt(
    query_text: str,
    retrieved_tag: str,
    retrieved_description: str,
) -> str:
    labels = "\n".join(f"- {label}" for label in VALID_LABELS)
    return (
        "You are solving a movie tag classification task.\n"
        "Choose exactly one tag from this allowed list:\n"
        f"{labels}\n\n"
        "Retrieved user profile example:\n"
        f"Tag: {retrieved_tag}\n"
        f"Description: {retrieved_description}\n\n"
        "Current query:\n"
        f"{query_text}\n\n"
        "Just answer with one tag name and no explanation."
    )


def parse_prediction(generated_text: str) -> str | None:
    first_line = next(
        (line.strip() for line in generated_text.splitlines() if line.strip()),
        "",
    )
    if not first_line:
        return None

    normalized = first_line.lower().strip()
    normalized = re.sub(r"^(?:\*\*|__|[`'\"])+", "", normalized)

    allowed_prefixes = (
        r"the\s+tag\s+that\s+this\s+movie\s+relates\s+to\s+is\s+",
        r"the\s+predicted\s+tag\s+is\s+",
        r"the\s+prediction\s+is\s+",
        r"the\s+answer\s+is\s+",
        r"the\s+label\s+is\s+",
        r"the\s+tag\s+is\s+",
        r"predicted\s+tag\s*:\s*",
        r"prediction\s*:\s*",
        r"answer\s*:\s*",
        r"label\s*:\s*",
        r"tag\s*:\s*",
    )
    for prefix in allowed_prefixes:
        match = re.match(rf"^{prefix}", normalized, re.IGNORECASE)
        if match:
            normalized = normalized[match.end() :]
            break

    normalized = normalized.strip()
    normalized = re.sub(r"^(?:\*\*|__|[`'\"])+", "", normalized)
    normalized = normalized.lstrip(" \t([{<")

    # Only accept a legal label at the start of the first non-empty line.
    # Longer labels are checked first so "dark comedy" precedes "comedy".
    for label in sorted(VALID_LABELS, key=len, reverse=True):
        pattern = rf"^{re.escape(label)}(?![\w-])"
        if re.match(pattern, normalized):
            return label
    return None


def load_llm(
    llm_path: Path,
    device: torch.device,
) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(
        str(llm_path),
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("LLM tokenizer has neither pad nor EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        str(llm_path),
        local_files_only=True,
        torch_dtype="auto",
    )
    model.to(device)
    model.eval()
    return tokenizer, model


def generate_predictions(
    prompts: Sequence[str],
    tokenizer: Any,
    llm: Any,
    *,
    batch_size: int,
    max_new_tokens: int,
    device: torch.device,
) -> list[str]:
    generated_texts: list[str] = []
    if not tokenizer.chat_template:
        raise RuntimeError(
            "The local instruction-tuned tokenizer has no chat template."
        )
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = list(prompts[start : start + batch_size])
            rendered_prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for prompt in batch_prompts
            ]
            tokens = tokenizer(
                rendered_prompts,
                padding=True,
                truncation=True,
                add_special_tokens=False,
                return_tensors="pt",
            )
            tokens = {
                key: value.to(device)
                for key, value in tokens.items()
            }
            generated = llm.generate(
                **tokens,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            prompt_length = tokens["input_ids"].shape[1]
            new_tokens = generated[:, prompt_length:]
            generated_texts.extend(
                tokenizer.batch_decode(
                    new_tokens,
                    skip_special_tokens=True,
                )
            )
    if len(generated_texts) != len(prompts):
        raise RuntimeError("LLM prediction count does not match prompt count.")
    return generated_texts


def macro_f1(results: Sequence[dict[str, Any]]) -> float:
    per_label_f1: list[float] = []
    for label in VALID_LABELS:
        true_positive = sum(
            item["gold_label"] == label and item["prediction"] == label
            for item in results
        )
        false_positive = sum(
            item["gold_label"] != label and item["prediction"] == label
            for item in results
        )
        false_negative = sum(
            item["gold_label"] == label and item["prediction"] != label
            for item in results
        )
        denominator = 2 * true_positive + false_positive + false_negative
        per_label_f1.append(
            (2 * true_positive / denominator) if denominator else 0.0
        )
    return sum(per_label_f1) / len(per_label_f1)


def main() -> None:
    args = parse_args()
    validate_args(args)
    device = torch.device(args.device)
    checkpoint_root = resolve_project_path(args.checkpoint_root)
    checkpoint_paths = checkpoint_paths_for_root(checkpoint_root)

    test_records = load_test_data(args.max_queries)
    rocr_model = build_rocr_model(
        args.mode,
        device,
        device_variation_sigma_override=args.device_variation_sigma,
        checkpoint_root=checkpoint_root,
    )
    noise_audit = noise_configuration(
        rocr_model,
        args.device_variation_sigma,
    )
    # From this point onward, the CLI seed controls stochastic device
    # variation only; baseline model parameters have already been fixed.
    set_seed(args.seed)

    retrieval_records: list[dict[str, Any]] = []
    prompts: list[str] = []
    for record in test_records:
        retrieved = retrieve_top1(
            rocr_model,
            record["input"],
            record["profile"],
            mode=args.mode,
            batch_size=args.batch_size,
            query_id=record["id"],
        )
        retrieval_records.append(
            {
                "query_id": record["id"],
                "gold_label": record["gold_label"],
                "retrieved_profile_id": retrieved["id"],
                "retrieved_tag": retrieved["tag"],
                "retrieved_description": retrieved["description"],
            }
        )
        prompts.append(
            build_rag_prompt(
                record["input"],
                retrieved["tag"],
                retrieved["description"],
            )
        )

    tokenizer, llm = load_llm(args.llm_path, device)
    raw_predictions = generate_predictions(
        prompts,
        tokenizer,
        llm,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        device=device,
    )

    results: list[dict[str, Any]] = []
    for retrieval_record, raw_prediction in zip(
        retrieval_records,
        raw_predictions,
    ):
        prediction = parse_prediction(raw_prediction)
        results.append(
            {
                **retrieval_record,
                "raw_output": raw_prediction,
                "prediction": prediction,
                "valid_prediction": prediction in VALID_LABEL_SET,
                "correct": prediction == retrieval_record["gold_label"],
            }
        )

    queries = len(results)
    valid_predictions = sum(item["prediction"] is not None for item in results)
    invalid_predictions = queries - valid_predictions
    accuracy = (
        sum(bool(item["correct"]) for item in results) / queries
        if queries
        else 0.0
    )
    metrics = {
        "queries": queries,
        "valid_predictions": valid_predictions,
        "invalid_predictions": invalid_predictions,
        "accuracy": accuracy,
        "macro_f1": macro_f1(results),
    }
    output = {
        "mode": args.mode,
        "seed": args.seed,
        "device_noise_seed": args.seed,
        "retrieval_query_format": "movie_description_only",
        "profile_embedding_type": (
            "clean" if args.mode == "ideal" else "noisy"
        ),
        **noise_audit,
        "checkpoint_root": display_project_path(checkpoint_root),
        "test_inputs": str(TEST_INPUTS_PATH.relative_to(ROOT)),
        "test_outputs": str(TEST_OUTPUTS_PATH.relative_to(ROOT)),
        "checkpoint": (
            display_project_path(checkpoint_paths[args.mode])
            if args.mode in checkpoint_paths
            else None
        ),
        "metrics": metrics,
        "results": results,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_suffix = sigma_output_suffix(args.device_variation_sigma)
    output_suffix += output_tag_suffix(args.output_tag)
    output_path = (
        OUTPUT_DIR
        / f"movie_{args.mode}_seed{args.seed}{output_suffix}.json"
    )
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Results: {output_path}")


if __name__ == "__main__":
    main()
