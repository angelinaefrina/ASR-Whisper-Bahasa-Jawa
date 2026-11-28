#!/usr/bin/env python
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import zlib
from datetime import datetime
from itertools import product
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "data"))
from normalisasi_teks import normalize 

SAMPLING_RATE = 16_000
SPLITS_DIR = REPO_ROOT / "data" / "splits"
MANIFEST = REPO_ROOT / "data" / "manifests" / "segments_K1.csv"
RAW_AUDIO_DIR = REPO_ROOT / "data" / "raw" / "Korpus_Bahasa_Jawa" / "audio"
RUNS_DIR = REPO_ROOT / "experiments" / "runs"
EXPERIMENT_LOG = REPO_ROOT / "experiments" / "experiment_log.csv"
TABLES_DIR = REPO_ROOT / "results" / "tables"
OWNER = "B"

MODELS = ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"]
LANGUAGES = {"jw": "jw", "id": "id", "auto": None}
DECODINGS: dict[str, dict] = {
    "greedy_nofilter": dict(
        temperature=0.0,
        compression_ratio_threshold=None,
        logprob_threshold=None,
        no_speech_threshold=None,
    ),

    "greedy": dict(temperature=0.0),

    "beam5": dict(temperature=0.0, beam_size=5),

    "beam5_fallback": dict(
        temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        beam_size=5,
        best_of=5,
        compression_ratio_threshold=2.4,
        logprob_threshold=-1.0,
        no_speech_threshold=0.6,
        condition_on_previous_text=False,
    ),
}

PRED_COLUMNS = ["id", "speaker", "topic", "reference", "prediction", "run_name"]
META_COLUMNS = ["gender", "speaker_type", "dialect", "quality", "duration"]


def make_run_name(model: str, lang: str, decoding: str) -> str:
    return f"zs_{model}_{lang}_{decoding}"


def read_audio(path: str | Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLING_RATE:
        from scipy.signal import resample_poly

        g = math.gcd(sr, SAMPLING_RATE)
        audio = resample_poly(audio, SAMPLING_RATE // g, sr // g).astype(np.float32)
    return audio


def compression_ratio(text: str) -> float:
    data = text.encode("utf-8")
    return len(data) / len(zlib.compress(data)) if data else 0.0


def max_repeat_run(words: list[str], max_n: int = 4) -> int:
    best = 1 if words else 0
    for n in range(1, max_n + 1):
        i = 0
        while i + n <= len(words):
            run = 1
            while words[i + run * n : i + (run + 1) * n] == words[i : i + n]:
                run += 1
            best = max(best, run)
            i += 1
    return best


def is_hallucination(prediction: str, reference: str | None) -> bool:
    words = prediction.split()
    if not words:
        return False
    if max_repeat_run(words) >= 4 or compression_ratio(prediction) > 2.4:
        return True
    if reference is not None:
        n_ref = len(reference.split())
        return len(words) > 2 * n_ref + 5
    return False


def resolve_audio(path: str) -> Path:
    p = Path(str(path))
    return p if p.is_absolute() else REPO_ROOT / p


def load_split_df(fold: int, split: str) -> pd.DataFrame:
    csv_path = SPLITS_DIR / f"fold{fold}" / f"{split}.csv"
    df = pd.read_csv(csv_path)
    if "keep" in df.columns:
        df = df[df["keep"].astype(str).str.lower().isin(["true", "1"])]
    missing = [p for p in df["audio_path"] if not resolve_audio(p).exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} audio tidak ditemukan (contoh: {missing[0]}). "
            "Jalankan dulu: python src/data/segmentasi_audio.py"
        )
    return df.reset_index(drop=True)


def load_config(path: str | None) -> dict:
    if not path:
        return {}
    with open(REPO_ROOT / path if not Path(path).is_absolute() else path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


_MODEL_CACHE: dict = {}


def get_model(name: str, device: str):
    import whisper

    if name not in _MODEL_CACHE:
        _MODEL_CACHE.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[load] whisper {name} on {device}", flush=True)
        _MODEL_CACHE[name] = whisper.load_model(name, device=device)
    return _MODEL_CACHE[name]


def transcribe_array(model, audio: np.ndarray, lang: str, decoding: str, device: str) -> dict:
    opts = dict(DECODINGS[decoding])
    result = model.transcribe(
        audio,
        task="transcribe",
        language=LANGUAGES[lang],
        fp16=device == "cuda",
        verbose=None,
        **opts,
    )
    segs = result.get("segments") or []
    return {
        "text": result["text"].strip(),
        "language": result.get("language"),
        "no_speech_prob": max((s["no_speech_prob"] for s in segs), default=float("nan")),
        "avg_logprob": float(np.mean([s["avg_logprob"] for s in segs])) if segs else float("nan"),
    }


def apply_normalization(pred: pd.DataFrame) -> pd.DataFrame:
    for suffix, standardize in (("", False), ("_baku", True)):
        for col in ("reference", "prediction"):
            pred[col + suffix] = [
                normalize(t, standardize_orthography=standardize)
                for t in pred[f"{col}_raw"].fillna("").astype(str)
            ]
    return pred


def compute_metrics(pred: pd.DataFrame) -> dict:
    df = pred.dropna(subset=["reference"]).copy()
    df["reference"] = df["reference"].astype(str)
    df["prediction"] = df["prediction"].fillna("").astype(str)
    df = df[df["reference"].str.strip() != ""]
    if df.empty:
        raise ValueError("Tidak ada referensi untuk evaluasi.")
    refs, hyps = df["reference"].tolist(), df["prediction"].tolist()
    words = jiwer.process_words(refs, hyps)
    n_ref_words = words.hits + words.substitutions + words.deletions
    refs_baku = df["reference_baku"].astype(str).tolist()
    hyps_baku = df["prediction_baku"].fillna("").astype(str).tolist()
    out = {
        "n_samples": len(df),
        "wer": words.wer,
        "cer": jiwer.cer(refs, hyps),
        "wer_baku": jiwer.wer(refs_baku, hyps_baku),
        "cer_baku": jiwer.cer(refs_baku, hyps_baku),
        "substitutions": words.substitutions,
        "deletions": words.deletions,
        "insertions": words.insertions,
        "hits": words.hits,
        "n_ref_words": n_ref_words,
        "sub_rate": words.substitutions / n_ref_words,
        "del_rate": words.deletions / n_ref_words,
        "ins_rate": words.insertions / n_ref_words,
    }
    if "hallucination" in df:
        out["n_hallucination"] = int(df["hallucination"].astype(bool).sum())
        out["hallucination_rate"] = out["n_hallucination"] / len(df)
    if "empty_prediction" in df:
        out["n_empty_prediction"] = int(df["empty_prediction"].astype(bool).sum())
    if "detected_language" in df:
        out["detected_language_counts"] = df["detected_language"].fillna("?").value_counts().to_dict()
    return out


def add_row_flags(pred: pd.DataFrame) -> pd.DataFrame:
    pred["prediction"] = pred["prediction"].fillna("").astype(str)
    pred["empty_prediction"] = pred["prediction"].str.strip() == ""
    pred["hallucination"] = [
        is_hallucination(p, r if isinstance(r, str) else None)
        for p, r in zip(pred["prediction"], pred["reference"])
    ]
    return pred


def update_experiment_log(row: dict) -> None:
    EXPERIMENT_LOG.parent.mkdir(parents=True, exist_ok=True)
    cols = ["run_name", "owner", "stage", "config", "fold", "split", "wer", "cer",
            "wer_baku", "cer_baku", "n_samples", "runtime_s", "timestamp", "notes"]
    log = pd.read_csv(EXPERIMENT_LOG) if EXPERIMENT_LOG.exists() else pd.DataFrame(columns=cols)
    key = (log["run_name"] == row["run_name"]) & (log["fold"].astype(str) == str(row["fold"])) & (
        log["split"] == row["split"]
    )
    log = pd.concat([log[~key], pd.DataFrame([row])[cols]], ignore_index=True)
    log.to_csv(EXPERIMENT_LOG, index=False)


def write_run(out_dir: Path, pred: pd.DataFrame, meta: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = add_row_flags(apply_normalization(pred))
    pred.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8")
    metrics = {**meta, **compute_metrics(pred)}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metrics



def run_one(model_name, lang, decoding, fold, split, device, limit=0, overwrite=False, config_path=""):
    run_name = make_run_name(model_name, lang, decoding)
    out_dir = RUNS_DIR / run_name / f"fold{fold}_{split}"
    if (out_dir / "metrics.json").exists() and not overwrite and not limit:
        print(f"[skip] {run_name} fold{fold}/{split} (sudah ada, pakai --overwrite untuk ulang)")
        return json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    if limit:
        out_dir = RUNS_DIR / "_smoke" / run_name / f"fold{fold}_{split}"

    df = load_split_df(fold, split)
    if limit:
        df = df.head(limit)
    model = get_model(model_name, device)
    torch.manual_seed(42)

    rows, t0 = [], time.time()
    for i, r in enumerate(df.itertuples(index=False), start=1):
        res = transcribe_array(model, read_audio(resolve_audio(r.audio_path)), lang, decoding, device)
        rows.append({
            "id": r.id, "speaker": r.speaker, "topic": r.topic,
            "reference_raw": r.text_norm, "run_name": run_name,
            "fold": fold, "split": split,
            **{c: getattr(r, c) for c in META_COLUMNS},
            "prediction_raw": res["text"], "detected_language": res["language"],
            "no_speech_prob": res["no_speech_prob"], "avg_logprob": res["avg_logprob"],
            "compression_ratio": compression_ratio(res["text"]),
        })
        if i % 10 == 0 or i == len(df):
            print(f"\r  {run_name} fold{fold}/{split}: {i}/{len(df)}", end="", flush=True)
    runtime = time.time() - t0
    audio_sec = float(df["duration"].sum())
    print()

    meta = {
        "run_name": run_name, "stage": "zeroshot", "model": model_name,
        "checkpoint": f"openai-whisper:{model_name}", "language": lang, "decoding": decoding,
        "decoding_options": {k: v for k, v in DECODINGS[decoding].items()},
        "fold": fold, "split": split, "device": device,
        "runtime_s": round(runtime, 1), "audio_s": round(audio_sec, 1),
        "rtf": round(runtime / audio_sec, 4) if audio_sec else None,
        "limit": limit or None, "config": config_path,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "versions": library_versions(),
    }
    metrics = write_run(out_dir, pd.DataFrame(rows), meta)
    print(f"  WER={metrics['wer']:.4f} CER={metrics['cer']:.4f} "
          f"WER_baku={metrics['wer_baku']:.4f} CER_baku={metrics['cer_baku']:.4f} "
          f"halusinasi={metrics['n_hallucination']} kosong={metrics['n_empty_prediction']} "
          f"({runtime:.0f} dtk) -> {out_dir.relative_to(REPO_ROOT)}")
    if not limit:
        update_experiment_log({
            "run_name": run_name, "owner": OWNER, "stage": "zeroshot", "config": config_path,
            "fold": fold, "split": split, "wer": round(metrics["wer"], 4), "cer": round(metrics["cer"], 4),
            "wer_baku": round(metrics["wer_baku"], 4), "cer_baku": round(metrics["cer_baku"], 4),
            "n_samples": metrics["n_samples"], "runtime_s": meta["runtime_s"],
            "timestamp": meta["timestamp"], "notes": f"device={device}",
        })
    return metrics


def library_versions() -> dict:
    import importlib.metadata as md

    out = {"python": sys.version.split()[0]}
    for pkg in ["torch", "openai-whisper", "transformers", "jiwer", "numpy"]:
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    if torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name(0)
    return out


def grid_from_args(args) -> tuple[list, dict]:
    cfg = load_config(args.config)
    pick = lambda key: getattr(args, key) or cfg.get(key)
    models = pick("models") or ["small"]
    langs = pick("languages") or ["jw"]
    decs = pick("decodings") or ["greedy"]
    folds = pick("folds") or [1]
    for m in models:
        if m not in MODELS:
            raise SystemExit(f"Model tidak dikenal: {m}. Pilihan: {MODELS}")
    for lng in langs:
        if lng not in LANGUAGES:
            raise SystemExit(f"Bahasa tidak dikenal: {lng}. Pilihan: {list(LANGUAGES)}")
    for d in decs:
        if d not in DECODINGS:
            raise SystemExit(f"Decoding tidak dikenal: {d}. Pilihan: {list(DECODINGS)}")
    return list(product(models, langs, decs, folds)), cfg


def cmd_run(args) -> None:
    grid, cfg = grid_from_args(args)
    split = args.split or cfg.get("split", "val")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{len(grid)} run | split={split} | device={device}")
    for model_name, lang, dec, fold in grid:
        run_one(model_name, lang, dec, int(fold), split, device, args.limit, args.overwrite, args.config or "")
    if not args.limit:
        cmd_summarize(args)


def build_silence_clips(max_gap_clips: int, min_gap: float, seed: int = 42) -> list[dict]:
    clips: list[dict] = []
    rng = np.random.default_rng(seed)
    for dur in (2.0, 5.0, 10.0):
        clips.append({"id": f"synthetic_zero_{dur:g}s", "kind": "digital_silence",
                      "audio": np.zeros(int(dur * SAMPLING_RATE), np.float32)})
        noise = rng.normal(0, 10 ** (-50 / 20), int(dur * SAMPLING_RATE)).astype(np.float32)
        clips.append({"id": f"synthetic_noise-50dB_{dur:g}s", "kind": "white_noise", "audio": noise})

    if not RAW_AUDIO_DIR.exists():
        print(f"[warn] {RAW_AUDIO_DIR} tidak ada; hanya klip sintetis yang dipakai.")
        return clips
    man = pd.read_csv(MANIFEST).sort_values(["source_file", "start"])
    wavs = {p.name: p for p in RAW_AUDIO_DIR.rglob("*.wav")}
    gaps = []
    for src, g in man.groupby("source_file"):
        starts, ends = g["start"].to_numpy(), g["end"].to_numpy()
        for prev_end, nxt_start in zip(ends[:-1], starts[1:]):
            a, b = prev_end + 0.3, nxt_start - 0.3
            if b - a >= min_gap and src in wavs:
                gaps.append((src, a, min(b, a + 30.0), g["speaker"].iloc[0]))
    rng.shuffle(gaps)
    for src, a, b, spk in gaps[:max_gap_clips]:
        audio = read_audio(wavs[src])[int(a * SAMPLING_RATE) : int(b * SAMPLING_RATE)]
        clips.append({"id": f"gap_{Path(src).stem}_{a:.1f}-{b:.1f}", "kind": "corpus_gap",
                      "speaker": spk, "audio": audio})
    return clips


def cmd_silence(args) -> None:
    grid, cfg = grid_from_args(args)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    clips = build_silence_clips(args.max_gap_clips or cfg.get("max_gap_clips", 40),
                                args.min_gap or cfg.get("min_gap", 1.5))
    print(f"{len(clips)} klip tanpa ucapan "
          f"({sum(c['kind'] == 'corpus_gap' for c in clips)} jeda korpus)")
    summary = []
    for model_name, lang, dec, _ in sorted({g[:3] + (0,) for g in grid}):
        run_name = make_run_name(model_name, lang, dec)
        model = get_model(model_name, device)
        rows = []
        for c in clips:
            res = transcribe_array(model, c["audio"], lang, dec, device)
            text = normalize(res["text"])
            rows.append({"id": c["id"], "kind": c["kind"], "speaker": c.get("speaker", ""),
                         "duration": round(len(c["audio"]) / SAMPLING_RATE, 2),
                         "prediction": text, "prediction_raw": res["text"],
                         "n_words": len(text.split()), "no_speech_prob": res["no_speech_prob"],
                         "detected_language": res["language"], "run_name": run_name})
        df = pd.DataFrame(rows)
        out_dir = RUNS_DIR / run_name / "silence"
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8")
        res = {"run_name": run_name, "model": model_name, "language": lang, "decoding": dec,
               "n_clips": len(df), "n_nonempty": int((df["n_words"] > 0).sum()),
               "hallucination_rate": float((df["n_words"] > 0).mean()),
               "mean_words": float(df["n_words"].mean())}
        for kind, g in df.groupby("kind"):
            res[f"rate_{kind}"] = float((g["n_words"] > 0).mean())
        (out_dir / "metrics.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"  {run_name}: {res['n_nonempty']}/{res['n_clips']} klip hening menghasilkan teks")
        summary.append(res)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out = TABLES_DIR / "zeroshot_silence.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    new = pd.DataFrame(summary)
    if not old.empty:
        old = old[~old["run_name"].isin(new["run_name"])]
    pd.concat([old, new], ignore_index=True).sort_values("run_name").to_csv(out, index=False)
    print(f"-> {out.relative_to(REPO_ROOT)}")

def cmd_rescore(args) -> None:
    for path in args.paths:
        path = Path(path)
        pred = pd.read_csv(path)
        for col in ("reference", "prediction"):
            if f"{col}_raw" not in pred:
                pred[f"{col}_raw"] = pred[col]
        run_name = str(pred["run_name"].iloc[0])
        run_name = run_name.replace("_javanese_", "_jw_").replace("_indonesian_", "_id_")
        run_name = run_name.replace("beam5_no_context", "beam5")
        pred["run_name"] = run_name
        fold = pred["fold"].iloc[0] if "fold" in pred else args.fold
        split = str(pred["split"].iloc[0]) if "split" in pred else args.split
        if not str(fold).isdigit() or split not in ("train", "val", "test"):
            print(f"[skip] {path} (fold={fold}, split={split} bukan run evaluasi)")
            continue
        fold = int(fold)
        out_dir = RUNS_DIR / run_name / f"fold{fold}_{split}"
        model, lang, dec = run_name[3:].split("_", 2)
        meta = {"run_name": run_name, "stage": "zeroshot", "model": model,
                "checkpoint": f"openai-whisper:{model}", "language": lang, "decoding": dec,
                "fold": fold, "split": split, "rescored_from": str(path),
                "timestamp": datetime.now().isoformat(timespec="seconds")}
        metrics = write_run(out_dir, pred, meta)
        update_experiment_log({
            "run_name": run_name, "owner": OWNER, "stage": "zeroshot", "config": "rescore",
            "fold": fold, "split": split, "wer": round(metrics["wer"], 4), "cer": round(metrics["cer"], 4),
            "wer_baku": round(metrics["wer_baku"], 4), "cer_baku": round(metrics["cer_baku"], 4),
            "n_samples": metrics["n_samples"], "runtime_s": "", "timestamp": meta["timestamp"],
            "notes": "dihitung ulang dari notebook Colab (referensi dan prediksi dinormalisasi)",
        })
        print(f"{run_name} fold{fold}/{split}: WER={metrics['wer']:.4f} CER={metrics['cer']:.4f} "
              f"WER_baku={metrics['wer_baku']:.4f} CER_baku={metrics['cer_baku']:.4f}")
    cmd_summarize(args)


def cmd_summarize(args) -> None:
    rows = []
    for mpath in sorted(RUNS_DIR.glob("zs_*/fold*_*/metrics.json")):
        m = json.loads(mpath.read_text(encoding="utf-8"))
        if m.get("limit"):
            continue
        rows.append({k: v for k, v in m.items() if not isinstance(v, dict)})
    if not rows:
        print("Belum ada run zero-shot.")
        return
    df = pd.DataFrame(rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["run_name", "model", "language", "decoding", "fold", "split", "n_samples", "wer", "cer",
            "wer_baku", "cer_baku",
            "sub_rate", "del_rate", "ins_rate", "n_hallucination", "n_empty_prediction", "runtime_s", "rtf"]
    df = df.reindex(columns=cols).sort_values(["split", "fold", "wer"])
    df.to_csv(TABLES_DIR / "zeroshot_all_runs.csv", index=False)

    agg = (df.groupby(["run_name", "model", "language", "decoding", "split"])
             .agg(folds=("fold", "nunique"), wer_mean=("wer", "mean"), wer_std=("wer", "std"),
                  cer_mean=("cer", "mean"), cer_std=("cer", "std"),
                  wer_baku_mean=("wer_baku", "mean"), wer_baku_std=("wer_baku", "std"),
                  cer_baku_mean=("cer_baku", "mean"), cer_baku_std=("cer_baku", "std"))
             .reset_index().sort_values(["split", "wer_mean"]))
    agg.to_csv(TABLES_DIR / "zeroshot_summary.csv", index=False)
    print(f"-> results/tables/zeroshot_all_runs.csv ({len(df)} baris), zeroshot_summary.csv")
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(agg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def cmd_check_lang(args) -> None:
    from whisper.tokenizer import LANGUAGES as W_LANG, get_tokenizer

    tok = get_tokenizer(multilingual=True, num_languages=100)
    print("openai-whisper:")
    for code in ["jw", "id", "su", "ms"]:
        tid = tok.encode(f"<|{code}|>", allowed_special="all")
        print(f"  {code:3s} -> {W_LANG.get(code)!s:12s} token_id={tid}")
    print("  catatan: kode ISO Jawa yang benar 'jv', tapi Whisper memakai 'jw'.")
    try:
        from transformers import WhisperTokenizer

        hf = WhisperTokenizer.from_pretrained("openai/whisper-small")
        print("transformers (openai/whisper-small):")
        for code in ["jw", "id"]:
            print(f"  <|{code}|> -> token_id={hf.convert_tokens_to_ids(f'<|{code}|>')}")
    except Exception as e:  
        print(f"transformers: dilewati ({e})")


def cmd_file(args) -> None:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(args.model, device)
    res = transcribe_array(model, read_audio(args.audio), args.language, args.decoding, device)
    print(f"[{res['language']}] {res['text']}")
    print(f"normal: {normalize(res['text'])}")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def grid_args(sp):
        sp.add_argument("--config", help="YAML di configs/zeroshot/")
        sp.add_argument("--models", nargs="+")
        sp.add_argument("--languages", nargs="+")
        sp.add_argument("--decodings", nargs="+")
        sp.add_argument("--folds", nargs="+", type=int)
        sp.add_argument("--device", choices=["cuda", "cpu"])

    sp = sub.add_parser("run", help="jalankan grid zero-shot")
    grid_args(sp)
    sp.add_argument("--split", choices=["train", "val", "test"])
    sp.add_argument("--limit", type=int, default=0, help="hanya N klip pertama (smoke test)")
    sp.add_argument("--overwrite", action="store_true")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("silence", help="uji halusinasi pada audio tanpa ucapan")
    grid_args(sp)
    sp.add_argument("--max-gap-clips", type=int)
    sp.add_argument("--min-gap", type=float)
    sp.set_defaults(func=cmd_silence)

    sp = sub.add_parser("rescore", help="normalisasi ulang predictions.csv lama")
    sp.add_argument("paths", nargs="+")
    sp.add_argument("--fold", type=int, default=1)
    sp.add_argument("--split", default="val")
    sp.set_defaults(func=cmd_rescore)

    sub.add_parser("summarize", help="rekap semua run").set_defaults(func=cmd_summarize)
    sub.add_parser("check-lang", help="cek token bahasa di tokenizer").set_defaults(func=cmd_check_lang)

    sp = sub.add_parser("file", help="transkripsi satu file audio")
    sp.add_argument("audio")
    sp.add_argument("--model", default="small", choices=MODELS)
    sp.add_argument("--language", default="jw", choices=list(LANGUAGES))
    sp.add_argument("--decoding", default="beam5", choices=list(DECODINGS))
    sp.add_argument("--device", choices=["cuda", "cpu"])
    sp.set_defaults(func=cmd_file)

    args = p.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
