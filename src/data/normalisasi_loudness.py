"""Eksperimen preprocessing: normalisasi loudness per segmen (RMS) dengan batas puncak.

Input : data/segments/K1/*.wav (hasil segmentasi_audio.py)
Output: data/segments/K1_loudnorm/*.wav
        results/preprocessing/loudness_per_segmen.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

SRC = Path("data/segments/K1")
DST = Path("data/segments/K1_loudnorm")
TARGET_RMS_DB = -20.0   # target kekerasan rata-rata
PEAK_LIMIT_DB = -1.0    # puncak tidak boleh melewati ini (cegah clipping)


def db(x: float) -> float:
    return 20 * np.log10(x + 1e-12)


DST.mkdir(parents=True, exist_ok=True)
rows = []
for f in sorted(SRC.glob("*.wav")):
    x, sr = sf.read(f, dtype="float32")
    rms_db, peak_db = db(np.sqrt(np.mean(x ** 2))), db(np.max(np.abs(x)))
    gain_db = min(TARGET_RMS_DB - rms_db, PEAK_LIMIT_DB - peak_db)
    y = x * 10 ** (gain_db / 20)
    sf.write(DST / f.name, y, sr, subtype="PCM_16")
    rows.append({
        "id": f.stem,
        "speaker": f.stem.split("-")[0],
        "rms_db": rms_db,
        "peak_db": peak_db,
        "gain_db": gain_db,
        "rms_db_after": db(np.sqrt(np.mean(y ** 2))),
    })

df = pd.DataFrame(rows)
out = Path("results/preprocessing")
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "loudness_per_segmen.csv", index=False)
print(f"{len(df)} segmen diproses")
print(df.groupby("speaker")[["rms_db", "peak_db", "gain_db", "rms_db_after"]].mean().round(1))