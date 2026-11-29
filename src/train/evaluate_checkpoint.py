#!/usr/bin/env python
"""Evaluate a saved Whisper checkpoint with different beam widths."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import jiwer
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "data"))

from load_dataset import load_split  # noqa: E402
from normalisasi_teks import normalize  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--language", default="id", choices=["jw", "id"])
    parser.add_argument("--beam-sizes", type=int, nargs="+", default=[1, 5])
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--hf-cache-dir", default=None)
    parser.add_argument(
        "--data-splits-dir",
        default="data/splits",
        help="Folder split (mis. data/splits_k1_baru). Default sama dengan perilaku lama.",
    )
    parser.add_argument(
        "--autocast-dtype",
        default="bf16",
        choices=["bf16", "fp16", "none"],
        help="Autocast saat generate di CUDA. Default bf16 = perilaku lama.",
    )
    args = parser.parse_args()
    autocast_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.autocast_dtype]

    if args.hf_cache_dir:
        cache = Path(args.hf_cache_dir).expanduser().resolve()
        import os

        os.environ["HF_HOME"] = str(cache)
        os.environ["HF_HUB_CACHE"] = str(cache / "hub")
        os.environ["HF_DATASETS_CACHE"] = str(cache / "datasets")

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = REPO_ROOT / checkpoint
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Loading checkpoint: {checkpoint} (device={device})", flush=True)
    processor = WhisperProcessor.from_pretrained(str(checkpoint))
    processor.tokenizer.clean_up_tokenization_spaces = False
    processor.tokenizer.set_prefix_tokens(
        language=args.language, task="transcribe", predict_timestamps=False
    )
    if (checkpoint / "adapter_config.json").exists():
        from peft import PeftConfig, PeftModel

        peft_cfg = PeftConfig.from_pretrained(str(checkpoint))
        base_model = WhisperForConditionalGeneration.from_pretrained(peft_cfg.base_model_name_or_path)
        model = PeftModel.from_pretrained(base_model, str(checkpoint))
    else:
        model = WhisperForConditionalGeneration.from_pretrained(str(checkpoint))
    model.to(device)
    model.eval()
    model.config.use_cache = True
    model.generation_config.forced_decoder_ids = None
    model.generation_config.language = args.language
    model.generation_config.task = "transcribe"
    model.generation_config.max_length = args.max_length

    dataset = load_split(args.fold, args.split, splits_dir=args.data_splits_dir)
    if args.limit:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    print(f"Evaluating fold {args.fold}/{args.split}: {len(dataset)} examples", flush=True)

    features = []
    references = []
    references_basic = []
    for example in dataset:
        audio = example["audio"]
        feature = processor.feature_extractor(
            np.asarray(audio["array"], dtype=np.float32),
            sampling_rate=audio["sampling_rate"],
            return_tensors="np",
        ).input_features[0]
        features.append(feature)
        references_basic.append(normalize(example["text"], standardize_orthography=False))
        references.append(normalize(references_basic[-1]))

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = REPO_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    predictions_by_beam: dict[int, list[str]] = {}
    for beam_size in args.beam_sizes:
        print(f"\nBeam size {beam_size}", flush=True)
        predictions = []
        predictions_basic = []
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        started = time.time()
        with torch.inference_mode():
            for idx, feature in enumerate(features):
                input_features = torch.tensor(feature, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.autocast(
                    device_type="cuda",
                    dtype=autocast_dtype or torch.bfloat16,
                    enabled=device == "cuda" and autocast_dtype is not None,
                ):
                    generated = model.generate(
                        input_features,
                        num_beams=beam_size,
                        max_length=args.max_length,
                        do_sample=False,
                    )
                text = processor.tokenizer.decode(
                    generated[0], skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                predictions_basic.append(normalize(text, standardize_orthography=False))
                predictions.append(normalize(predictions_basic[-1]))
                if (idx + 1) % 25 == 0:
                    elapsed = time.time() - started
                    print(f"  {idx + 1}/{len(features)} ({elapsed:.1f}s)", flush=True)
        elapsed = time.time() - started
        predictions_by_beam[beam_size] = predictions
        wer = float(jiwer.wer(references, predictions)) if references else 0.0
        cer = float(jiwer.cer(references, predictions)) if references else 0.0
        if device == "cuda":
            peak = torch.cuda.max_memory_allocated() / 2**20
        elif device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
            peak = torch.mps.current_allocated_memory() / 2**20
        else:
            peak = 0.0
        result = {
            "beam_size": beam_size,
            "samples": len(predictions),
            "wer": wer,
            "cer": cer,
            "runtime_seconds": round(elapsed, 2),
            "samples_per_second": round(len(predictions) / elapsed, 4) if elapsed else None,
            "peak_gpu_memory_allocated_mb": round(peak, 2),
        }
        print(result, flush=True)
        results.append(result)

        with (output_path.parent / f"{output_path.stem}_beam{beam_size}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.writer(f)
            writer.writerow(["id", "reference", "prediction", "reference_basic", "prediction_basic"])
            for values in zip(dataset["id"], references, predictions, references_basic, predictions_basic):
                writer.writerow(values)

    payload = {
        "checkpoint": str(checkpoint.relative_to(REPO_ROOT) if checkpoint.is_relative_to(REPO_ROOT) else checkpoint),
        "fold": args.fold,
        "split": args.split,
        "data_splits_dir": args.data_splits_dir,
        "autocast_dtype": args.autocast_dtype,
        "language": args.language,
        "max_length": args.max_length,
        "limit": args.limit or None,
        "results": results,
    }
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
