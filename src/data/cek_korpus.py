"""Mengecek format audio dan konsistensi anotasi korpus"""
import argparse
from pathlib import Path
import pandas as pd
import soundfile as sf

def check_audio(corpus_dir: Path) -> dict:
    """Pastikan semua WAV 16 kHz, mono, 16-bit. Kembalikan durasi tiap file."""
    print("\n[1] FORMAT AUDIO")
    durations = {}
    for path in sorted(corpus_dir.rglob("*.wav")):
        info = sf.info(path)
        durations[path.name] = info.duration
        if not (info.samplerate == 16000 and info.channels == 1 and info.subtype == "PCM_16"):
            print(f"  TIDAK SESUAI {path.name}: {info.samplerate} Hz, "
                  f"{info.channels} kanal, {info.subtype}")
    print(f"  {len(durations)} file WAV diperiksa")
    print(f"  Total durasi: {sum(durations.values()) / 60:.1f} menit")
    return durations


def check_annotation(ann: pd.DataFrame, durations: dict) -> None:
    print("\n[2] KECOCOKAN FILE")
    ann_files, wav_files = set(ann["File"]), set(durations)
    print(f"  Ada di anotasi, tidak ada audionya : {sorted(ann_files - wav_files) or '-'}")
    print(f"  Ada audionya, tidak ada di anotasi : {sorted(wav_files - ann_files) or '-'}")

    print("\n[3] TIMESTAMP")
    bad_order = ann[ann["End_Time"] <= ann["Start_Time"]]
    print(f"  End_Time <= Start_Time      : {len(bad_order)} segmen")
    over = ann[ann.apply(lambda r: r["End_Time"] > durations.get(r["File"], float("inf")), axis=1)]
    print(f"  Melewati durasi file        : {len(over)} segmen")

    print("\n[4] TRANSKRIPSI KOSONG")
    empty = ann[ann["Transcription"].isna() | (ann["Transcription"].astype(str).str.strip() == "")]
    print(f"  {len(empty)} segmen")

    print("\n[5] SEGMEN TUMPANG TINDIH")
    n_overlap = 0
    for file, group in ann.sort_values(["File", "Start_Time"]).groupby("File"):
        prev_end = group["End_Time"].shift()
        overlap = group[group["Start_Time"] < prev_end]
        for _, r in overlap.iterrows():
            print(f"  {file}: segmen mulai {r['Start_Time']} s menimpa segmen sebelumnya")
        n_overlap += len(overlap)
    print(f"  Total: {n_overlap}")

    print("\n[6] RINGKASAN DURASI SEGMEN ")
    seg_dur = ann["End_Time"] - ann["Start_Time"]
    print(f"  Jumlah segmen : {len(ann)}")
    print(f"  Total         : {seg_dur.sum() / 60:.1f} menit")
    print(f"  Min / median / max : {seg_dur.min():.2f} / {seg_dur.median():.2f} / {seg_dur.max():.2f} detik")
    print(f"  > 30 detik    : {(seg_dur > 30).sum()} segmen")
    print(f"  < 1 detik     : {(seg_dur < 1).sum()} segmen")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus_dir", default="data/raw/Korpus_Bahasa_Jawa")
    parser.add_argument("--annotation", default=None)
    args = parser.parse_args()
    corpus_dir = Path(args.corpus_dir)

    durations = check_audio(corpus_dir)
    # ann_path = next(corpus_dir.rglob("annotation.csv"))
    ann_path = Path(args.annotation) if args.annotation else next(corpus_dir.rglob("annotation.csv"))
    ann = pd.read_csv(ann_path)
    print(f"\nKolom annotation.csv: {list(ann.columns)}")
    check_annotation(ann, durations)

if __name__ == "__main__":
    main()