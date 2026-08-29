#!/usr/bin/env python3
"""Read-only structural audit of the RoCR reproduction project."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "logs/project_structure_check_report.json"
CHECKED_DATA_DIRS = (
    "raw",
    "profile_candidate",
    "profile",
    "labels",
    "triplets",
    "embeddings",
    "results",
)


def safe_files(path: Path) -> Iterable[Path]:
    """Yield regular files without following directory symlinks."""
    for current_root, directories, files in os.walk(path, followlinks=False):
        directories[:] = [
            name
            for name in directories
            if not (Path(current_root) / name).is_symlink()
        ]
        for name in files:
            candidate = Path(current_root) / name
            try:
                if candidate.is_file():
                    yield candidate
            except OSError:
                continue


def file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def human_size(size: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{size} B"


def extension_name(path: Path) -> str:
    if not path.suffix:
        return "[no_extension]"
    return path.suffix.lower()


def directory_summary(path: Path) -> dict[str, Any]:
    files = list(safe_files(path))
    size = sum(file_size(item) for item in files)
    types = Counter(extension_name(item) for item in files)
    return {
        "exists": path.is_dir(),
        "file_count": len(files),
        "size_bytes": size,
        "size_human": human_size(size),
        "main_file_types": [
            {"extension": extension, "count": count}
            for extension, count in types.most_common(10)
        ],
    }


def read_script_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def classify_script(path: Path) -> tuple[str, str]:
    name = path.name.casefold()
    text = read_script_text(path).casefold()

    if any(token in name for token in ("test", "validate", "check", "audit")):
        return "测试", "文件名指向检查、审核、测试或验证"
    if any(
        token in name
        for token in ("analyze", "inspect", "print", "debug", "cleanup")
    ):
        return "临时工具", "只读分析、结构检查或调试工具"
    if any(token in name for token in ("train", "training")):
        return "训练", "文件名包含训练关键词"
    if any(token in name for token in ("reshape", "noise_sim", "antinois")):
        return "训练", "涉及重塑或抗噪模型阶段"
    if any(token in name for token in ("evaluation", "evaluate")):
        return "测试", "文件名指向测试、验证或评估"
    if "triplet" in name or (
        any(token in name for token in ("construct_cde", "construct_cdi"))
    ):
        return "triplet构建", "文件名指向CDE/CDI或triplet构造"
    if "label" in name:
        return "label处理", "读取、分析、清洗或构建label"
    if "profile" in name and any(
        token in name
        for token in (
            "build", "prepare", "convert", "merge", "finalize",
            "normalize", "restore", "expand", "clean",
        )
    ):
        return "profile构建", "构建、转换、合并或清洗profile"
    if "profile" in name:
        return "profile构建", "主要处理profile数据"
    if any(
        token in name
        for token in (
            "dataset", "raw", "sample", "filter", "extract", "prepare",
            "convert", "normalize", "split", "shuffle",
        )
    ):
        return "数据处理", "采样、过滤、转换或整理数据"
    if any(
        marker in text
        for marker in ("optimizer", "backward()", "torch.nn", "model.train(")
    ):
        return "训练", "代码包含模型训练结构"
    return "数据处理", "未命中特定阶段，按通用数据处理归类"


def src_analysis() -> dict[str, Any]:
    src = ROOT / "src"
    scripts = sorted(src.glob("*.py"), key=lambda item: item.name.casefold())
    category_counts: Counter[str] = Counter()
    entries = []
    for script in scripts:
        category, reason = classify_script(script)
        category_counts[category] += 1
        entries.append(
            {
                "name": script.name,
                "path": str(script.relative_to(ROOT)),
                "size_bytes": file_size(script),
                "category": category,
                "purpose_basis": reason,
            }
        )
    return {
        "python_script_count": len(scripts),
        "category_counts": dict(sorted(category_counts.items())),
        "scripts": entries,
    }


def data_stage(relative: Path) -> str:
    parts = relative.parts
    if len(parts) < 2:
        return "容器目录"
    section = parts[1]
    if section == "raw":
        return "原始数据"
    if section == "profile_candidate":
        return "中间数据"
    if section in {"profile", "labels", "triplets", "embeddings", "results"}:
        return "最终实验数据或正式流水线产物"
    return "未分类数据"


def data_analysis() -> dict[str, Any]:
    data = ROOT / "data"
    directories = [data] if data.is_dir() else []
    if data.is_dir():
        directories.extend(
            sorted(
                (item for item in data.rglob("*") if item.is_dir()),
                key=lambda item: str(item.relative_to(ROOT)),
            )
        )
    entries = []
    for directory in directories:
        summary = directory_summary(directory)
        relative = directory.relative_to(ROOT)
        direct_files = [
            item for item in directory.iterdir()
            if item.is_file()
        ]
        entries.append(
            {
                "path": str(relative),
                "stage": data_stage(relative),
                "direct_file_count": len(direct_files),
                "recursive_file_count": summary["file_count"],
                "recursive_size_bytes": summary["size_bytes"],
                "recursive_size_human": summary["size_human"],
                "main_file_types": summary["main_file_types"],
            }
        )
    presence = {
        f"data/{name}": (data / name).is_dir()
        for name in CHECKED_DATA_DIRS
    }
    return {
        "directory_presence": presence,
        "subdirectory_structure": entries,
    }


def possible_old_log(path: Path) -> tuple[bool, str]:
    name = path.name.casefold()
    old_markers = (
        "movie_tag_stage",
        "llm_batch",
        "candidate_normalization",
        "candidate_sampling",
        "final_profile_merge",
        "final_profile_shuffle",
        "source_restore",
        "old",
        "backup",
    )
    if any(marker in name for marker in old_markers):
        return True, "名称对应早期或已替代的实验阶段"
    if name.startswith(("project_structure", "project_cleanup")):
        return True, "项目结构审查日志，可视为管理类历史记录"
    return False, "当前文件名不足以判定为旧实验残留"


def logs_analysis() -> dict[str, Any]:
    logs = ROOT / "logs"
    files = sorted(safe_files(logs), key=lambda item: str(item.relative_to(ROOT)))
    entries = []
    old_count = 0
    for path in files:
        old, reason = possible_old_log(path)
        old_count += int(old)
        entries.append(
            {
                "path": str(path.relative_to(ROOT)),
                "size_bytes": file_size(path),
                "size_human": human_size(file_size(path)),
                "possible_old_experiment_residual": old,
                "assessment": reason,
            }
        )
    return {
        "file_count": len(files),
        "possible_old_residual_count": old_count,
        "files": entries,
        "warning": (
            "残留判断仅依据文件名和当前阶段，不表示文件可以安全删除。"
        ),
    }


def recommended_structure() -> dict[str, Any]:
    return {
        "principle": (
            "旧数据保持只读；所有新实验写入带版本号的独立实验根目录，"
            "避免覆盖 data/profile_candidate、data/profile 和现有 logs。"
        ),
        "suggested_experiment_root": "experiments/rocr_v2/",
        "tree": [
            "experiments/rocr_v2/configs/",
            "experiments/rocr_v2/data_sources/cde_raw_refs/",
            "experiments/rocr_v2/data_sources/cdi_raw_refs/",
            "experiments/rocr_v2/artifacts/profile/profile_all.json",
            "experiments/rocr_v2/artifacts/labels/label_pool.json",
            "experiments/rocr_v2/artifacts/triplets/cde/",
            "experiments/rocr_v2/artifacts/triplets/cdi/",
            "experiments/rocr_v2/artifacts/embeddings/",
            "experiments/rocr_v2/runs/baseline/checkpoints/",
            "experiments/rocr_v2/runs/baseline/logs/",
            "experiments/rocr_v2/runs/noise_aware/checkpoints/",
            "experiments/rocr_v2/runs/noise_aware/logs/",
            "experiments/rocr_v2/runs/reshape_module/checkpoints/",
            "experiments/rocr_v2/runs/reshape_module/logs/",
            "experiments/rocr_v2/evaluation/mips/",
            "experiments/rocr_v2/evaluation/noise_robustness/",
            "experiments/rocr_v2/evaluation/reshape_ablation/",
            "experiments/rocr_v2/tests/reports/",
            "experiments/rocr_v2/manifests/",
        ],
        "recommended_output_paths": {
            "new_cde_dataset_selection": (
                "experiments/rocr_v2/data_sources/cde_raw_refs/"
            ),
            "profile_all": (
                "experiments/rocr_v2/artifacts/profile/profile_all.json"
            ),
            "label_pool": (
                "experiments/rocr_v2/artifacts/labels/label_pool.json"
            ),
            "cde_triplets": (
                "experiments/rocr_v2/artifacts/triplets/cde/"
            ),
            "cdi_triplets": (
                "experiments/rocr_v2/artifacts/triplets/cdi/"
            ),
            "baseline_training": "experiments/rocr_v2/runs/baseline/",
            "noise_aware_training": (
                "experiments/rocr_v2/runs/noise_aware/"
            ),
            "reshape_module": (
                "experiments/rocr_v2/runs/reshape_module/"
            ),
            "testing": "experiments/rocr_v2/tests/reports/",
            "evaluation_results": "experiments/rocr_v2/evaluation/",
        },
        "run_isolation": (
            "后续可在 runs 下继续使用 run_YYYYMMDD_HHMMSS 或显式实验名，"
            "每次运行独立保存 config、checkpoint、log 和 metrics。"
        ),
    }


def build_report() -> dict[str, Any]:
    first_level = sorted(
        (item for item in ROOT.iterdir() if item.is_dir()),
        key=lambda item: item.name.casefold(),
    )
    first_level_summaries = {}
    for directory in first_level:
        summary = directory_summary(directory)
        first_level_summaries[directory.name] = summary

    named = {"data", "src", "logs", "models"}
    other_directories = [
        name for name in first_level_summaries if name not in named
    ]
    return {
        "project_root": str(ROOT),
        "audit_mode": "read_only_except_this_report_and_requested_script",
        "first_level_directories": first_level_summaries,
        "requested_first_level_groups": {
            "data": first_level_summaries.get("data"),
            "src": first_level_summaries.get("src"),
            "logs": first_level_summaries.get("logs"),
            "models": first_level_summaries.get("models"),
            "other_directory_names": other_directories,
        },
        "src_analysis": src_analysis(),
        "data_analysis": data_analysis(),
        "logs_analysis": logs_analysis(),
        "recommended_new_experiment_structure": recommended_structure(),
    }


def main() -> int:
    report = build_report()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_name(f".{OUTPUT.name}.tmp")
    with temporary.open("w", encoding="utf-8") as destination:
        json.dump(report, destination, ensure_ascii=False, indent=2)
        destination.write("\n")
    temporary.replace(OUTPUT)
    print("Project structure check completed")
    print(f"Report: {OUTPUT.relative_to(ROOT)}")
    print(
        "src Python scripts: "
        f"{report['src_analysis']['python_script_count']}"
    )
    print(
        "logs: "
        f"{report['logs_analysis']['file_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
