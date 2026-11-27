#!/usr/bin/env python
"""Aggregate fold-1 and partial cross-validation fine-tuning results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def display_path(path: Path) -> str:
    p = path.resolve()
    try:
        return p.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def read_summary(path: Path) -> dict[str, Any] | None:
    try:
        with (path / "run_summary.json").open("r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def read_config(run_dir: Path) -> dict[str, Any]:
    try:
        with (run_dir / "config.yaml").open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        return {}


def infer_group(summary: dict[str, Any], config: dict[str, Any]) -> str:
    group = summary.get("experiment_group") or config.get("experiment_group", "")
    if group:
        return group
    if config.get("freeze_encoder"):
        return "freeze"
    if config.get("train_language") == "id":
        return "language"
    epochs = float(config.get("num_train_epochs", 0) or 0)
    if int(config.get("max_steps", -1) or -1) <= 0 and abs(epochs - 5.0) > 1e-9:
        return "epochs"
    return "learning_rate"


def summary_to_row(summary: dict[str, Any], summary_path: Path) -> dict[str, Any]:
    run_dir = summary_path.parent
    config = read_config(run_dir)
    return {
        "run_name": summary.get("run_name", run_dir.name),
        "experiment_group": infer_group(summary, config),
        "model_name": config.get("model_name", "openai/whisper-small"),
        "use_lora": config.get("use_lora", False),
        "fold": summary.get("fold"),
        "learning_rate": config.get("learning_rate"),
        "num_train_epochs": config.get("num_train_epochs"),
        "max_steps": config.get("max_steps"),
        "freeze_encoder": config.get("freeze_encoder"),
        "train_language": config.get("train_language"),
        "seed": config.get("seed"),
        "best_step": summary.get("best_step"),
        "best_epoch": summary.get("best_epoch"),
        "best_val_wer": summary.get("best_val_wer"),
        "best_val_cer": summary.get("best_val_cer"),
        "test_wer": summary.get("test_wer"),
        "test_cer": summary.get("test_cer"),
        "train_loss": summary.get("train_loss"),
        "train_wall_time_seconds": summary.get("train_wall_time_seconds"),
        "peak_gpu_memory_allocated_mb": summary.get("peak_gpu_memory_allocated_mb"),
        "trainable_params": summary.get("trainable_params"),
        "total_params": summary.get("total_params"),
        "best_model_dir": summary.get("best_model_dir"),
        "run_dir": display_path(run_dir),
    }


def collect(fold_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not fold_dir.exists():
        return rows
    for summary_path in sorted(fold_dir.glob("*/run_summary.json")):
        summary = read_summary(summary_path.parent)
        if summary is None:
            continue
        rows.append(summary_to_row(summary, summary_path))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs_root", default=str(REPO_ROOT / "results" / "finetuning" / "runs"))
    parser.add_argument("--out_dir", default=str(REPO_ROOT / "results" / "finetuning" / "metrics"))
    parser.add_argument("--fold1", type=int, default=1)
    parser.add_argument("--cv_folds", type=int, nargs="*", default=[2, 3, 4, 5])
    args = parser.parse_args()
    runs_root = Path(args.runs_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fold1_rows = collect(runs_root / f"fold{args.fold1}")
    if fold1_rows:
        df = pd.DataFrame(fold1_rows).sort_values(["experiment_group", "run_name"])
        df.to_csv(out_dir / "fold1_experiments.csv", index=False)
        print(df[["run_name", "experiment_group", "best_val_wer", "best_val_cer", "best_epoch"]].to_string(index=False))
        print(f"\nWrote {out_dir / 'fold1_experiments.csv'} ({len(df)} runs)")
    else:
        print(f"No fold-{args.fold1} runs found under {runs_root}")

    cv_rows: list[dict[str, Any]] = []
    for fold in args.cv_folds:
        cv_rows.extend(collect(runs_root / f"fold{fold}"))
    if cv_rows:
        cv = pd.DataFrame(cv_rows)
        cv = cv[cv["test_wer"].notna()].sort_values(["fold", "run_name"])
        cv.to_csv(out_dir / "cv_folds.csv", index=False)
        print("\n" + cv[["fold", "run_name", "best_val_wer", "test_wer", "test_cer"]].to_string(index=False))
        if len(cv):
            print(
                f"\nCV mean test WER={cv['test_wer'].mean():.4f} "
                f"CER={cv['test_cer'].mean():.4f} ({len(cv)} folds)"
            )
        print(f"Wrote {out_dir / 'cv_folds.csv'} ({len(cv)} runs)")
    else:
        print("No cross-validation runs with test metrics found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
