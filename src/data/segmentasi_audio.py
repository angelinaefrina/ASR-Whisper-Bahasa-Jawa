"""Memotong audio per segmen dan membuat manifest untuk korpus kelompok"""
""" 
Output: data/segments/K1/<id>.wav       audio per segmen (di-gitignore)
        data/manifests/segments_K1.csv  satu baris per segmen, termasuk segmen yg dibuang
"""
import argparse
from pathlib import Path

import pandas as pd
import soundfile as sf

from normalisasi_teks import normalize, should_drop

CORPUS = "K1"   # awalan supaya ID penutur tidak bentrok dengan korpus lain
PAD = 0.1       # padding 0.1 detik
GENDER_MAP = {"male": "M", "female": "F"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus_dir", default="data/raw/Korpus_Bahasa_Jawa")
    p.add_argument("--out_audio", default="data/segments/K1")
    p.add_argument("--manifest", default="data/manifests/segments_K1.csv")
    args = p.parse_args()
    root, out_audio = Path(args.corpus_dir), Path(args.out_audio)
    out_audio.mkdir(parents=True, exist_ok=True)

    ann = pd.read_csv(root / "annotation" / "annotation.csv")
    meta = pd.read_csv(next(root.rglob("metadata.csv")))
    wavs = {f.name: f for f in root.rglob("*.wav")}

    rows = []
    for file, group in ann.sort_values(["File", "Start_Time"]).groupby("File"):
        audio, sr = sf.read(wavs[file], dtype="int16")
        file_dur = len(audio) / sr
        info = meta[meta.File == file].iloc[0]
        starts, ends = group.Start_Time.to_list(), group.End_Time.to_list()

        for i, r in enumerate(group.itertuples()):
            # Batas padding: titik tengah ke segmen tetangga, atau batas file
            lo = (ends[i - 1] + starts[i]) / 2 if i > 0 else 0.0
            hi = (ends[i] + starts[i + 1]) / 2 if i < len(starts) - 1 else file_dur
            start = max(r.Start_Time - PAD, lo)
            end = min(r.End_Time + PAD, hi)

            seg_id = f"{CORPUS}_{Path(file).stem}_{i:04d}"
            text_norm = "" if should_drop(r.Transcription) else normalize(r.Transcription)
            if should_drop(r.Transcription):
                drop_reason = "tag [NAMA]/[UNCLEAR]"
            elif not text_norm:
                drop_reason = "teks kosong setelah normalisasi"
            else:
                drop_reason = ""

            audio_path = out_audio / f"{seg_id}.wav"
            if not drop_reason:
                sf.write(audio_path, audio[int(start * sr):int(end * sr)], sr, subtype="PCM_16")

            rows.append({
                "id": seg_id,
                "corpus": CORPUS,
                "audio_path": "" if drop_reason else audio_path.as_posix(),
                "source_file": file,
                "speaker": f"{CORPUS}_{r.Speaker_ID}",
                "gender": GENDER_MAP.get(str(info.Gender).lower(), info.Gender),
                "speaker_type": str(info.Speaker_Type).lower(),
                "dialect": r.Language_Dialect,
                "topic": r.Topic,
                "quality": str(info.Quality).capitalize(),
                "event_label": r.Event_Label,
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(end - start, 3),
                "text_raw": r.Transcription,
                "text_norm": text_norm,
                "keep": not drop_reason,
                "drop_reason": drop_reason,
            })

    df = pd.DataFrame(rows)
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.manifest, index=False)

    kept = df[df.keep]
    print(f"Segmen dipakai : {len(kept)} ({kept.duration.sum() / 60:.1f} menit)")
    print(f"Segmen dibuang : {(~df.keep).sum()}")
    print(df.loc[~df.keep, "drop_reason"].value_counts().to_string())
    print("\nDurasi per penutur (menit):")
    print(kept.groupby("speaker").duration.sum().div(60).round(1).to_string())

if __name__ == "__main__":
    main()