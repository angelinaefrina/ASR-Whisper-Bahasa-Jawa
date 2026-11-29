"""Segmentasi + manifest untuk korpus kelompok lain (K2), HANYA untuk data latih.

Korpus K2 (https://github.com/rlukassa/Korpus_Bahasa_Jawa) memiliki struktur berbeda dari K1:
satu file panjang per penutur, transkripsi hasil ASR otomatis (draf), dan banyak segmen sangat pendek.
Script ini:
  1. Menyaring segmen yang tidak layak (tanpa transkripsi, bukan bahasa Jawa/campur, kejadian bermasalah,
     confidence ASR rendah, durasi > 30 detik).
  2. Menggabungkan segmen berurutan yang bersambung menjadi potongan maksimal MAX_LEN detik,
     supaya fragmen 1 detik menjadi ujaran yang lebih utuh.
  3. Memotong audio, menormalisasi teks dengan normalisasi_teks.normalize (sama dengan K1),
     dan menulis manifest dengan kolom yang sama dengan segments_K1.csv.

Output:
  data/segments/K2/<id>.wav          (di-gitignore)
  data/manifests/segments_K2.csv

Pemakaian (dari root repo):
  python src/data/segmentasi_audio_k2.py                # proses penuh
  python src/data/segmentasi_audio_k2.py --dry_run      # hanya hitung statistik, tanpa audio
"""
import argparse
import re
from pathlib import Path

import pandas as pd
import soundfile as sf

from normalisasi_teks import normalize

CORPUS = "K2"
PAD = 0.1                # detik, sama dengan K1
MAX_LEN = 15.0           # panjang maksimal potongan hasil penggabungan (detik)
MAX_GAP = 0.5            # jeda maksimal antarsegmen agar boleh digabung (detik)
MIN_LEN = 1.0            # potongan akhir lebih pendek dari ini dibuang
MIN_CONF = 0.7           # confidence ASR minimal (baris tanpa confidence, mis. S07, tidak disaring)
END_TOLERANCE = 0.05     # kelebihan end sekecil ini dianggap pembulatan

ALLOWED_LANG = {
    "Jawa",
    "Campur (Jawa-Indonesia)",
    "Campur (Jawa-Inggris)",
    "Campur (Jawa-Indonesia-Inggris)",
}
BAD_EVENTS = ["hening digital", "melewatkan", "halusinasi", "mengulang kalimat", "kurang yakin", "musik"]


def speaker_type(dialek: str) -> str:
    d = str(dialek).lower()
    if "non-asli" in d:
        return "non-native"
    if "warisan" in d:
        return "heritage"
    return "native"


def pre_filter(r) -> str:
    """Alasan baris dibuang sebelum penggabungan ('' kalau lolos)."""
    if pd.isna(r.transkripsi) or str(r.transkripsi).strip() in ("", "-"):
        return "tanpa transkripsi (gap)"
    if r.label_bahasa not in ALLOWED_LANG:
        return f"bahasa: {r.label_bahasa}"
    ev = str(r.label_kejadian).lower()
    if any(b in ev for b in BAD_EVENTS):
        return f"kejadian: {r.label_kejadian}"
    if pd.notna(r.confidence_asr) and r.confidence_asr < MIN_CONF:
        return f"confidence ASR < {MIN_CONF}"
    if r.end - r.start > 30:
        return "durasi > 30 detik"
    return ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus_dir", default="data/raw/Korpus_Bahasa_Jawa_K2")
    p.add_argument("--out_audio", default="data/segments/K2")
    p.add_argument("--manifest", default="data/manifests/segments_K2.csv")
    p.add_argument("--dry_run", action="store_true", help="tanpa membaca/menulis audio")
    args = p.parse_args()
    root, out_audio = Path(args.corpus_dir), Path(args.out_audio)

    ann = pd.read_csv(next(root.rglob("annotation-semua.csv")), encoding="utf-8-sig",
                      dtype={"segment_id": str})
    meta = pd.read_csv(next(root.rglob("metadata.csv")), encoding="utf-8-sig")
    wavs = {f.name: f for f in root.rglob("*.wav")}
    if not args.dry_run:
        out_audio.mkdir(parents=True, exist_ok=True)

    rows = []
    for file, g in ann.sort_values(["file", "start"]).groupby("file"):
        g = g.reset_index(drop=True)
        spk_id = re.match(r"S\d{2}", file).group(0)   # ambil ID saja; label_speaker memuat nama asli
        info = meta[meta.File == file].iloc[0]
        if args.dry_run:
            audio, sr, file_dur = None, 16000, float("inf")
        else:
            audio, sr = sf.read(wavs[file], dtype="int16")
            file_dur = len(audio) / sr
        g["reason"] = [pre_filter(r) for r in g.itertuples()]

        # Kelompokkan baris lolos yang bersambung menjadi potongan (chunk)
        chunks, cur = [], []
        for i, r in g.iterrows():
            if r.reason:
                if cur:
                    chunks.append(cur)
                    cur = []
                rows.append({"id": f"{CORPUS}_{Path(file).stem}_{r.segment_id}_x", "keep": False,
                             "drop_reason": r.reason, "source_file": file,
                             "speaker": f"{CORPUS}_{spk_id}", "text_raw": r.transkripsi,
                             "start": r.start, "end": r.end, "duration": round(r.end - r.start, 3)})
                continue
            if cur:
                prev = g.loc[cur[-1]]
                too_long = r.end - g.loc[cur[0]].start > MAX_LEN
                too_far = r.start - prev.end > MAX_GAP
                if too_long or too_far:
                    chunks.append(cur)
                    cur = []
            cur.append(i)
        if cur:
            chunks.append(cur)

        for idx in chunks:
            first, last = g.loc[idx[0]], g.loc[idx[-1]]
            # Batas padding: titik tengah ke baris tetangga asli (apa pun statusnya), atau batas file
            lo = (g.loc[idx[0] - 1].end + first.start) / 2 if idx[0] > 0 else 0.0
            hi = (last.end + g.loc[idx[-1] + 1].start) / 2 if idx[-1] < len(g) - 1 else file_dur
            start = max(first.start - PAD, lo)
            end = min(last.end + PAD, hi)

            text_raw = " ".join(str(t).strip() for t in g.loc[idx, "transkripsi"])
            text_norm = normalize(text_raw)
            seg_id = f"{CORPUS}_{Path(file).stem}_{first.segment_id}"
            if last.end > file_dur + END_TOLERANCE:
                reason = "melewati durasi file"
            elif not text_norm:
                reason = "teks kosong setelah normalisasi"
            elif last.end - first.start < MIN_LEN:
                reason = f"potongan < {MIN_LEN} detik"
            else:
                reason = ""
            end = min(end, file_dur)

            audio_path = out_audio / f"{seg_id}.wav"
            if not reason and not args.dry_run:
                sf.write(audio_path, audio[int(start * sr):int(end * sr)], sr, subtype="PCM_16")

            rows.append({
                "id": seg_id,
                "corpus": CORPUS,
                "audio_path": "" if reason else audio_path.as_posix(),
                "source_file": file,
                "speaker": f"{CORPUS}_{spk_id}",
                "gender": info.Gender,
                "speaker_type": speaker_type(first.label_dialek),
                "dialect": first.label_dialek,
                "topic": first.label_topik,
                "quality": str(info.Quality).capitalize(),
                "event_label": "; ".join(sorted({str(e) for e in g.loc[idx, "label_kejadian"] if str(e) != "-"})) or "-",
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(end - start, 3),
                "text_raw": text_raw,
                "text_norm": text_norm,
                "n_segmen_asli": len(idx),
                "keep": not reason,
                "drop_reason": reason,
            })

    df = pd.DataFrame(rows)
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.manifest, index=False)

    kept = df[df.keep]
    print(f"Baris anotasi K2      : {len(ann)}")
    print(f"Potongan dipakai      : {len(kept)} ({kept.duration.sum() / 60:.1f} menit, "
          f"dari {int(kept.n_segmen_asli.sum())} segmen asli)")
    print(f"Durasi potongan (min / median / maks): "
          f"{kept.duration.min():.2f} / {kept.duration.median():.2f} / {kept.duration.max():.2f} detik")
    print("\nAlasan dibuang:")
    reasons = df.loc[~df.keep, "drop_reason"].str.replace(r"^kejadian: .*", "kejadian bermasalah", regex=True)
    print(reasons.value_counts().to_string())
    print("\nDurasi per penutur (menit):")
    print(kept.groupby("speaker").duration.sum().div(60).round(1).to_string())


if __name__ == "__main__":
    main()