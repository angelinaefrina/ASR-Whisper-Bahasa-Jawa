"""Loader dataset untuk dipakai bersama"""
"""
Pemakaian (dari root repo, termasuk di Colab):
    import sys; sys.path.append("src/data")
    from load_dataset import load_split
    train = load_split(fold=1, split="train")
    train[0]["audio"]["array"], train[0]["text"]
"""
from pathlib import Path

import pandas as pd
import soundfile as sf
from datasets import Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]   # src/data/load_dataset.py -> root repo
SAMPLING_RATE = 16_000
COLUMNS = ["id", "speaker", "corpus", "topic", "dialect", "duration", "text_norm", "audio_path"]


def _read_audio(example):
    """Baca WAV dengan soundfile (tanpa torchcodec). Segmen sudah 16 kHz, jadi tidak perlu resampling."""
    array, sr = sf.read(example["audio"], dtype="float32")
    if sr != SAMPLING_RATE:
        raise ValueError(f"{example['audio']}: {sr} Hz, seharusnya {SAMPLING_RATE} Hz")
    return {"audio": {"array": array, "sampling_rate": sr}}


def load_split(fold: int, split: str, splits_dir: str = "data/splits") -> Dataset:
    """Kembalikan HF Dataset berisi kolom 'audio' {'array', 'sampling_rate'} dan 'text' (sudah dinormalisasi)."""
    df = pd.read_csv(REPO_ROOT / splits_dir / f"fold{fold}" / f"{split}.csv")[COLUMNS]
    df["audio"] = df["audio_path"].map(lambda p: str(REPO_ROOT / p))

    missing = [p for p in df["audio"] if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} file audio tidak ditemukan (contoh: {missing[0]}). "
            "Jalankan dulu: python src/data/segment_audio.py")

    df = df.rename(columns={"text_norm": "text"})
    ds = Dataset.from_dict(df.to_dict(orient="list"))
    return ds.map(_read_audio, desc=f"Membaca audio fold{fold}/{split}")


if __name__ == "__main__":
    ds = load_split(1, "val")
    print(ds)
    ex = ds[0]
    n_detik = len(ex["audio"]["array"]) / ex["audio"]["sampling_rate"]
    print(f"\n{ex['id']} | {ex['speaker']}")
    print(f"Teks   : {ex['text']}")
    print(f"Audio  : {ex['audio']['sampling_rate']} Hz, {n_detik:.2f} detik (manifest: {ex['duration']} detik)")