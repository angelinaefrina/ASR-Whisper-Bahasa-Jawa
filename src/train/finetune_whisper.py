#!/usr/bin/env python
"""Fine-tune Whisper-small on the Javanese ASR corpus.

This script reuses the repository's split CSVs, audio loader, and text normalizer.
It is CLI/YAML driven so the same entry point can be used for the fold-1 grid,
partial cross-validation, and later folds.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "data"))


def _preparse_cache(argv: list[str]) -> str | None:
    """Set Hugging Face cache env vars before importing datasets/transformers."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--hf_cache_dir", default=None)
    known, _ = p.parse_known_args(argv)
    cache = known.hf_cache_dir or os.environ.get("HF_HOME")
    if cache:
        cache_path = Path(cache).expanduser().resolve()
        os.environ["HF_HOME"] = str(cache_path)
        os.environ.setdefault("HF_HUB_CACHE", str(cache_path / "hub"))
        os.environ.setdefault("HF_DATASETS_CACHE", str(cache_path / "datasets"))
        return str(cache_path)
    return None


_CACHE_DIR = _preparse_cache(sys.argv[1:])

from load_dataset import load_split  # noqa: E402
from normalisasi_teks import normalize  # noqa: E402

import jiwer  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from transformers import (  # noqa: E402
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    set_seed,
)


DEFAULTS: dict[str, Any] = {
    "model_name": "openai/whisper-small",
    "fold": 1,
    "data_splits_dir": "data/splits",
    "train_language": "jw",
    "learning_rate": 1e-5,
    "num_train_epochs": 5.0,
    "max_steps": -1,
    "freeze_encoder": False,
    "seed": 42,
    "per_device_train_batch_size": 2,
    "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "warmup_steps": 50,
    "weight_decay": 0.01,
    "lr_scheduler_type": "linear",
    "precision": "auto",
    "gradient_checkpointing": True,
    "generation_max_length": 128,
    "generation_num_beams": 1,
    "eval_strategy": "epoch",
    "save_strategy": "epoch",
    "logging_steps": 10,
    "eval_steps": None,
    "save_steps": None,
    "save_total_limit": 2,
    "early_stopping_patience": 0,
    "output_root": "results/finetuning/runs",
    "checkpoint_root": "checkpoints/finetuning",
    "run_name": "",
    "experiment_group": "",
    "hf_cache_dir": _CACHE_DIR,
    "attn_implementation": None,
    "num_proc": 1,
    "max_train_samples": None,
    "max_eval_samples": None,
    "evaluate_test": False,
    "resume_from_checkpoint": None,
    "overwrite": False,
    "report_to": "tensorboard",
    "use_lora": False,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target_modules": ["q_proj", "v_proj"],
}


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    value = value.strip().lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean, got {value!r}")


def load_yaml_config(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {config_path}")
    return data


def build_parser(defaults: dict[str, Any]) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=None, help="YAML config; CLI arguments override it")
    p.add_argument("--model_name", default=defaults["model_name"])
    p.add_argument("--fold", type=int, default=defaults["fold"])
    p.add_argument("--data_splits_dir", default=defaults["data_splits_dir"])
    p.add_argument("--train_language", choices=["jw", "id"], default=defaults["train_language"])
    p.add_argument("--learning_rate", type=float, default=defaults["learning_rate"])
    p.add_argument("--num_train_epochs", type=float, default=defaults["num_train_epochs"])
    p.add_argument("--max_steps", type=int, default=defaults["max_steps"])
    p.add_argument("--freeze_encoder", type=str2bool, default=defaults["freeze_encoder"])
    p.add_argument("--seed", type=int, default=defaults["seed"])
    p.add_argument("--per_device_train_batch_size", type=int, default=defaults["per_device_train_batch_size"])
    p.add_argument("--per_device_eval_batch_size", type=int, default=defaults["per_device_eval_batch_size"])
    p.add_argument("--gradient_accumulation_steps", type=int, default=defaults["gradient_accumulation_steps"])
    p.add_argument("--warmup_steps", type=int, default=defaults["warmup_steps"])
    p.add_argument("--weight_decay", type=float, default=defaults["weight_decay"])
    p.add_argument("--lr_scheduler_type", default=defaults["lr_scheduler_type"])
    p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default=defaults["precision"])
    p.add_argument("--gradient_checkpointing", type=str2bool, default=defaults["gradient_checkpointing"])
    p.add_argument("--generation_max_length", type=int, default=defaults["generation_max_length"])
    p.add_argument("--generation_num_beams", type=int, default=defaults["generation_num_beams"])
    p.add_argument("--eval_strategy", choices=["epoch", "steps", "no"], default=defaults["eval_strategy"])
    p.add_argument("--save_strategy", choices=["epoch", "steps", "no"], default=defaults["save_strategy"])
    p.add_argument("--logging_steps", type=int, default=defaults["logging_steps"])
    p.add_argument("--eval_steps", type=int, default=defaults["eval_steps"])
    p.add_argument("--save_steps", type=int, default=defaults["save_steps"])
    p.add_argument("--save_total_limit", type=int, default=defaults["save_total_limit"])
    p.add_argument("--early_stopping_patience", type=int, default=defaults["early_stopping_patience"])
    p.add_argument("--output_root", default=defaults["output_root"])
    p.add_argument("--checkpoint_root", default=defaults["checkpoint_root"])
    p.add_argument("--run_name", default=defaults["run_name"])
    p.add_argument("--experiment_group", default=defaults["experiment_group"])
    p.add_argument("--hf_cache_dir", default=defaults["hf_cache_dir"])
    p.add_argument("--attn_implementation", default=defaults["attn_implementation"])
    p.add_argument("--num_proc", type=int, default=defaults["num_proc"])
    p.add_argument("--max_train_samples", type=int, default=defaults["max_train_samples"])
    p.add_argument("--max_eval_samples", type=int, default=defaults["max_eval_samples"])
    p.add_argument("--evaluate_test", type=str2bool, default=defaults["evaluate_test"])
    p.add_argument("--resume_from_checkpoint", default=defaults["resume_from_checkpoint"])
    p.add_argument("--overwrite", type=str2bool, default=defaults["overwrite"])
    p.add_argument("--report_to", default=defaults["report_to"])
    p.add_argument("--use_lora", type=str2bool, default=defaults["use_lora"])
    p.add_argument("--lora_r", type=int, default=defaults["lora_r"])
    p.add_argument("--lora_alpha", type=int, default=defaults["lora_alpha"])
    p.add_argument("--lora_dropout", type=float, default=defaults["lora_dropout"])
    p.add_argument("--lora_target_modules", nargs="+", default=defaults["lora_target_modules"])
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Find --config without requiring a full parse first.
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=None)
    known, _ = config_parser.parse_known_args(argv)
    config = load_yaml_config(known.config)
    defaults = {**DEFAULTS, **config}
    parser = build_parser(defaults)
    args = parser.parse_args(argv)
    return args


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def display_path(path: str | Path) -> str:
    """Return a repo-relative POSIX path when possible, otherwise an absolute POSIX path."""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def make_run_name(args: argparse.Namespace) -> str:
    if args.run_name:
        return args.run_name
    mode = "lora" if args.use_lora else ("frozen" if args.freeze_encoder else "full")
    budget = f"steps{args.max_steps}" if args.max_steps > 0 else f"ep{args.num_train_epochs:g}"
    lr = f"{args.learning_rate:g}"
    model_slug = args.model_name.rsplit("/", 1)[-1].replace("whisper-", "")
    prefix = f"f{args.fold}" if model_slug == "small" else f"f{args.fold}_{model_slug}"
    return f"{prefix}_{mode}_lr{lr}_{budget}_{args.train_language}_s{args.seed}"


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_precision(args: argparse.Namespace, device: str) -> tuple[bool, bool]:
    if device != "cuda":
        return False, False
    if args.precision == "fp32":
        return False, False
    if args.precision == "bf16":
        return True, False
    if args.precision == "fp16":
        return False, True
    if torch.cuda.is_bf16_supported():
        return True, False
    return False, True


def prepare_dataset(
    dataset,
    processor: WhisperProcessor,
    decoder_start_token_id: int,
    desc: str,
    num_proc: int = 1,
):
    def _prepare(example: dict[str, Any]) -> dict[str, Any]:
        audio = example["audio"]
        features = processor.feature_extractor(
            np.asarray(audio["array"], dtype=np.float32),
            sampling_rate=audio["sampling_rate"],
            return_tensors="np",
        ).input_features[0].astype(np.float32)
        labels = processor.tokenizer(example["text"]).input_ids
        if labels and labels[0] == decoder_start_token_id:
            labels = labels[1:]
        return {"input_features": features, "labels": labels}

    kwargs = {
        "remove_columns": dataset.column_names,
        "load_from_cache_file": False,
        "desc": desc,
    }
    if num_proc and num_proc > 1:
        kwargs["num_proc"] = num_proc
    return dataset.map(_prepare, **kwargs)


@dataclass
class SpeechSeq2SeqCollator:
    processor: WhisperProcessor

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch["attention_mask"].ne(1), -100
        )

        # Defensive: labels should already have had the leading SOT removed.
        if labels.shape[1] > 0 and bool((labels[:, 0] == self.processor.tokenizer.prefix_tokens[0]).all()):
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


class CsvLogCallback(TrainerCallback):
    FIELDS = [
        "step",
        "epoch",
        "loss",
        "eval_loss",
        "eval_wer",
        "eval_cer",
        "test_loss",
        "test_wer",
        "test_cer",
        "learning_rate",
        "grad_norm",
        "runtime",
        "eval_runtime",
        "eval_samples_per_second",
    ]

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._wrote_header = False

    def on_log(
        self,
        args: Seq2SeqTrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, float] | None = None,
        **kwargs,
    ) -> None:
        logs = logs or {}
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDS, extrasaction="ignore")
            if not self._wrote_header:
                writer.writeheader()
                self._wrote_header = True
            writer.writerow({key: logs.get(key, "") for key in self.FIELDS})


class WhisperSeq2SeqTrainer(Seq2SeqTrainer):
    """Trainer that enables the KV cache only while generating for evaluation."""

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **gen_kwargs):
        old_use_cache = getattr(model.config, "use_cache", None)
        if old_use_cache is not None:
            model.config.use_cache = True
        try:
            return super().prediction_step(
                model,
                inputs,
                prediction_loss_only=prediction_loss_only,
                ignore_keys=ignore_keys,
                **gen_kwargs,
            )
        finally:
            if old_use_cache is not None:
                model.config.use_cache = old_use_cache


def build_compute_metrics(processor: WhisperProcessor):
    def compute_metrics(eval_pred) -> dict[str, float]:
        predictions, label_ids = eval_pred.predictions, eval_pred.label_ids
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        label_ids = np.where(label_ids == -100, processor.tokenizer.pad_token_id, label_ids)
        pred_text = processor.tokenizer.batch_decode(
            predictions, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        label_text = processor.tokenizer.batch_decode(
            label_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        preds = [normalize(text) for text in pred_text]
        refs = [normalize(text) for text in label_text]

        if not refs:
            return {"wer": 0.0, "cer": 0.0}
        return {
            "wer": float(jiwer.wer(refs, preds)),
            "cer": float(jiwer.cer(refs, preds)),
        }

    return compute_metrics


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.hf_cache_dir:
        cache = Path(args.hf_cache_dir).expanduser().resolve()
        os.environ["HF_HOME"] = str(cache)
        os.environ["HF_HUB_CACHE"] = str(cache / "hub")
        os.environ["HF_DATASETS_CACHE"] = str(cache / "datasets")

    if args.fold not in range(1, 6):
        raise ValueError(f"--fold must be 1..5, got {args.fold}")
    if args.learning_rate <= 0:
        raise ValueError("--learning_rate must be positive")
    if args.max_steps <= 0 and args.num_train_epochs <= 0:
        raise ValueError("Either --num_train_epochs or --max_steps must be positive")
    if args.per_device_train_batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError("Batch size and gradient accumulation must be >= 1")

    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    run_name = make_run_name(args)
    if args.run_name == "":
        # Keep the resolved name in the saved config.
        args.run_name = run_name
    run_dir = resolve_path(args.output_root) / f"fold{args.fold}" / run_name
    checkpoint_dir = resolve_path(args.checkpoint_root) / f"fold{args.fold}" / run_name
    if run_dir.exists() and any(run_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(
                f"Run directory already exists: {run_dir}. Use --overwrite true to replace it."
            )
        shutil.rmtree(run_dir)
    if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(
                f"Checkpoint directory already exists: {checkpoint_dir}. "
                "Use --overwrite true to replace it."
            )
        shutil.rmtree(checkpoint_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    config_path = run_dir / "config.yaml"
    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(vars(args), f, sort_keys=False, allow_unicode=True)

    print(f"Run directory: {run_dir}", flush=True)
    print(f"Checkpoint directory: {checkpoint_dir}", flush=True)
    print(f"Loading fold {args.fold} splits...", flush=True)
    train_raw = load_split(args.fold, "train", splits_dir=args.data_splits_dir)
    val_raw = load_split(args.fold, "val", splits_dir=args.data_splits_dir)
    test_raw = (
        load_split(args.fold, "test", splits_dir=args.data_splits_dir)
        if args.evaluate_test
        else None
    )
    if args.max_train_samples is not None:
        train_raw = train_raw.select(range(min(args.max_train_samples, len(train_raw))))
    if args.max_eval_samples is not None:
        val_raw = val_raw.select(range(min(args.max_eval_samples, len(val_raw))))

    print(f"Loading processor: {args.model_name}", flush=True)
    processor = WhisperProcessor.from_pretrained(args.model_name)
    processor.tokenizer.clean_up_tokenization_spaces = False
    processor.tokenizer.set_prefix_tokens(
        language=args.train_language, task="transcribe", predict_timestamps=False
    )

    print("Extracting features and tokenizing labels...", flush=True)
    decoder_start_token_id = int(processor.tokenizer.prefix_tokens[0])
    train_ds = prepare_dataset(
        train_raw,
        processor,
        decoder_start_token_id,
        desc=f"Preparing fold{args.fold}/train",
        num_proc=args.num_proc,
    )
    val_ds = prepare_dataset(
        val_raw,
        processor,
        decoder_start_token_id,
        desc=f"Preparing fold{args.fold}/val",
        num_proc=args.num_proc,
    )
    test_ds = (
        prepare_dataset(
            test_raw,
            processor,
            decoder_start_token_id,
            desc=f"Preparing fold{args.fold}/test",
            num_proc=args.num_proc,
        )
        if test_raw is not None
        else None
    )
    del train_raw, val_raw, test_raw

    print(f"Train examples: {len(train_ds)}; val examples: {len(val_ds)}", flush=True)

    device = get_device()
    print(f"Loading model: {args.model_name} (device={device})", flush=True)
    model_kwargs: dict[str, Any] = {}
    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation
    model = WhisperForConditionalGeneration.from_pretrained(args.model_name, **model_kwargs)

    if args.freeze_encoder and not args.use_lora:
        for param in model.model.encoder.parameters():
            param.requires_grad = False

    # Configure generation prefix for both evaluation and later inference.
    model.generation_config.forced_decoder_ids = None
    model.generation_config.language = args.train_language
    model.generation_config.task = "transcribe"
    if args.gradient_checkpointing:
        model.config.use_cache = False

    if args.use_lora:
        from peft import LoraConfig, get_peft_model

        if args.gradient_checkpointing:
            model.enable_input_require_grads()
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=args.lora_target_modules,
            bias="none",
        )
        model = get_peft_model(model, lora_config)

    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Parameters: trainable={trainable_params:,} / total={total_params:,} "
        f"({100 * trainable_params / total_params:.2f}%)",
        flush=True,
    )

    bf16, fp16 = get_precision(args, device)
    use_cpu = device == "cpu"
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(checkpoint_dir),
        run_name=run_name,
        do_train=True,
        do_eval=True,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        lr_scheduler_type=args.lr_scheduler_type,
        eval_strategy=args.eval_strategy,
        save_strategy=args.save_strategy,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        logging_first_step=True,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=args.generation_max_length,
        generation_num_beams=args.generation_num_beams,
        fp16=fp16,
        bf16=bf16,
        activation_checkpointing=args.gradient_checkpointing,
        activation_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        dataloader_pin_memory=(device == "cuda"),
        remove_unused_columns=False,
        label_names=["labels"],
        seed=args.seed,
        data_seed=args.seed,
        report_to=[s.strip() for s in args.report_to.split(",") if s.strip()],
        use_cpu=use_cpu,
    )

    collator = SpeechSeq2SeqCollator(processor)
    csv_logger = CsvLogCallback(run_dir / "log_history.csv")
    callbacks: list[TrainerCallback] = [csv_logger]
    if args.early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience))

    trainer = WhisperSeq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=build_compute_metrics(processor),
        processing_class=processor,
        callbacks=callbacks,
    )

    wall_start = time.time()
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    train_wall_seconds = time.time() - wall_start

    # Write a complete, union-column log in addition to the crash-resilient CSV.
    import pandas as pd

    log_df = pd.DataFrame(trainer.state.log_history)
    log_df.to_csv(run_dir / "log_history.csv", index=False)

    # Make the exported best model convenient for inference/evaluation.
    model.config.use_cache = True
    best_model_dir = checkpoint_dir / "best_model"
    trainer.save_model(str(best_model_dir))
    processor.save_pretrained(str(best_model_dir))

    test_metrics: dict[str, float] = {}
    if test_ds is not None:
        print("Evaluating locked test split...", flush=True)
        test_metrics = trainer.evaluate(eval_dataset=test_ds, metric_key_prefix="test")

    if device == "cuda":
        peak_alloc = torch.cuda.max_memory_allocated() / 2**20
        peak_reserved = torch.cuda.max_memory_reserved() / 2**20
    elif device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
        peak_alloc = torch.mps.current_allocated_memory() / 2**20
        peak_reserved = 0.0
    else:
        peak_alloc = 0.0
        peak_reserved = 0.0
    eval_history = [dict(entry) for entry in trainer.state.log_history if "eval_wer" in entry]
    best_eval_metrics = (
        min(eval_history, key=lambda entry: entry["eval_wer"]) if eval_history else {}
    )
    summary = {
        "run_name": run_name,
        "experiment_group": args.experiment_group,
        "fold": args.fold,
        "best_val_wer": best_eval_metrics.get("eval_wer"),
        "best_val_cer": best_eval_metrics.get("eval_cer"),
        "best_epoch": best_eval_metrics.get("epoch"),
        "best_step": best_eval_metrics.get("step"),
        "test_wer": test_metrics.get("test_wer"),
        "test_cer": test_metrics.get("test_cer"),
        "train_loss": train_result.metrics.get("train_loss"),
        "train_wall_time_seconds": round(train_wall_seconds, 2),
        "peak_gpu_memory_allocated_mb": round(peak_alloc, 2),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "best_model_dir": display_path(best_model_dir),
    }
    with (run_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"Best model: {best_model_dir}", flush=True)
    print(f"Best metric: {trainer.state.best_metric}", flush=True)
    if test_metrics:
        print(f"Test metrics: {test_metrics}", flush=True)
    print(f"Peak GPU memory: allocated={peak_alloc:.1f} MB reserved={peak_reserved:.1f} MB", flush=True)
    print(f"Summary: {run_dir / 'run_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
