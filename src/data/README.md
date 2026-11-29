## Ringkasan alur data
 
```
Korpus Fase 1 (tag v1.1-koreksi)
        │
        ▼
check_corpus.py        → (opsional) cek format audio & konsistensi anotasi
        │
        ▼
segment_audio.py       → potong audio per segmen + buat manifest
        │                 memakai normalize_text.py
        ▼
build_splits.py        → 5 fold speaker-independent (train/val/test)
        │
        ▼
load_dataset.py        → load_split(fold, split) → HF Dataset siap pakai
```

Yang **sudah ada di repo** (tidak perlu dibuat ulang): `data/manifests/segments_K1.csv` dan `data/splits/`.
Yang **harus dibuat sendiri** di tiap komputer/Colab: audio segmen di `data/segments/` (tidak di-commit karena ukurannya besar).
 
---

## 1. Setup (sekali saja)
 
Semua perintah dijalankan dari **root repo**. Pastikan sudah clone repo ASR-Whisper-Bahasa-Jawa
 
### Di laptop
 
```bash
cd ASR-Whisper-Bahasa-Jawa
git clone --branch v1.1-koreksi https://github.com/angelinaefrina/Korpus_Bahasa_Jawa.git data/raw/Korpus_Bahasa_Jawa
python -m pip install -r requirements.txt
```
 
### Di Colab
 
```python
%cd ASR-Whisper-Bahasa-Jawa
!git clone --branch v1.1-koreksi https://github.com/angelinaefrina/Korpus_Bahasa_Jawa.git data/raw/Korpus_Bahasa_Jawa
!pip install -r requirements.txt
```

## 2. Buat audio segmen (wajib sebelum training/inferensi)
 
```bash
python src/data/segmentasi_audio.py
```
 
Hasilnya:
- `data/segments/K1/<id>.wav`: 904 segmen audio, 16 kHz mono.
- `data/manifests/segments_K1.csv`: ditulis ulang (isinya sama dengan yang di repo).
Jalankan ulang setiap kali `normalisasi_teks.py` atau `segmentasi_audio.py` berubah, supaya audio dan teks selalu sesuai versi kode terbaru.
 
---
 
## 3. Memakai data
 
### Memuat satu split
 
```python
import sys
sys.path.append("src/data")
from load_dataset import load_split
 
train = load_split(fold=1, split="train")   # split: "train", "val", "test"
ex = train[0]
ex["audio"]["array"]          # sinyal audio (list float32)
ex["audio"]["sampling_rate"]  # 16000
ex["text"]                    # transkripsi yang SUDAH dinormalisasi
```
 
Catatan:
- `array` berupa list Python. Kalau butuh numpy, pakai `np.asarray(ex["audio"]["array"])`.
- Audio dibaca dengan **soundfile**, jadi **tidak butuh torchcodec**.
- Kolom lain yang tersedia: `id`, `speaker`, `corpus`, `topic`, `dialect`, `duration`, `audio_path`.

### Fold yang dipakai
 
| Fold | Test | Validation | Catatan |
|---|---|---|---|
| 1 | S01, S07 | S03 | **Split utama untuk semua eksperimen konfigurasi** |
| 2 | S02, S03 | S08 | |
| 3 | S04, S08 | S09 | |
| 4 | S05, S09 | S10 | |
| 5 | S06, S10 | S07 | |
 
Penutur sisanya (7 orang) menjadi training. Jumlah segmen dan durasi per split ada di `data/splits/split_summary.csv`.
 
**Aturan penting:** pemilihan konfigurasi terbaik (learning rate, epoch, dll.) berdasarkan **WER validation**, bukan WER test.
 
---

## 4. Normalisasi teks: WAJIB untuk evaluasi
 
Teks referensi di split sudah dinormalisasi. **Prediksi model juga harus dinormalisasi dengan fungsi yang sama** sebelum WER/CER dihitung:
 
```python
import sys
sys.path.append("src/data")
from normalisasi_teks import normalize
 
pred_norm = normalize(prediksi_model)
# hitung WER/CER antara ex["text"] dan pred_norm
```
 
Jangan membuat fungsi normalisasi sendiri. Kalau aturannya berbeda, angka WER antar eksperimen tidak bisa dibandingkan.

Secara default, `normalize()` juga menyeragamkan varian ortografi Bahasa Jawa.
Untuk menghitung hasil pembanding tanpa standardisasi ortografi, gunakan
`normalize(teks, standardize_orthography=False)` pada referensi dan prediksi.
Pada evaluasi fine-tuning, referensi yang menjadi kosong tetap disertakan dan
kata prediksi dihitung sebagai insersi.
 
Aturan yang dipakai:
 
| Kasus | Aturan |
|---|---|
| Huruf besar | Jadi huruf kecil |
| Tanda baca | Dihapus |
| Kata ulang (`bocah-bocah`) | Tanda hubung jadi spasi (`bocah bocah`) |
| `é`, `è` | Jadi `e` |
| `per-[TRUNCATED]` | Tag dihapus, potongan kata disimpan (`per`) |
| Kata pengisi `eee`, `eh`, `hmm`, `mmm`, `ah` | Dihapus |
| `e` tunggal | **Tidak dihapus** (bisa akhiran -e, mis. *output e*) |
| Segmen berisi `[NAMA]` / `[UNCLEAR]` | Segmen dikeluarkan dari data (18 segmen) |
 
Untuk melihat contohnya: `python src/data/normalisasi_teks.py`.
 
---

## 5. Daftar script di `src/data/`
 
| Script | Fungsi | Perlu dijalankan tim? |
|---|---|---|
| `cek_korpus.py` | Mengecek format audio (16 kHz, mono, 16-bit), kecocokan file, timestamp, tumpang tindih | Opsional |
| `normalisasi_teks.py` | `normalize()` dan `should_drop()` | Dipakai lewat import |
| `segmentasi_audio.py` | Memotong audio per segmen (padding 0,1 detik) + buat manifest | **Ya, sekali di tiap lingkungan** |
| `build_splits.py` | Membuat 5 fold + `split_summary.csv`, dengan pengecekan kebocoran penutur | Tidak (hasilnya sudah di repo) |
| `load_dataset.py` | `load_split(fold, split)` | Dipakai lewat import |

Contoh opsi:
 
```bash
python src/data/check_corpus.py --annotation data/raw/Korpus_Bahasa_Jawa/annotation/annotation.csv
python src/data/build_splits.py --extra_train data/manifests/segments_K2.csv   # korpus lain, HANYA ke training
```

Opsi `--extra_train` disiapkan untuk korpus kelompok lain. Data dari korpus itu hanya masuk ke training, tidak pernah ke validation/test.
 
---

## 6. Troubleshooting
 
| Masalah | Penyebab & solusi |
|---|---|
| `FileNotFoundError: ... file audio tidak ditemukan` | Audio segmen belum dibuat. Jalankan `python src/data/segment_audio.py`. |
| Error meminta install `torchcodec` | Kemungkinan memakai versi lama `load_dataset.py`. Pull versi terbaru; loader sekarang memakai soundfile. |
| `ArrowNotImplementedError: Unsupported cast from large_string` | Muncul di pandas/Python versi sangat baru dengan versi lama loader. Pull versi terbaru. |
| `ModuleNotFoundError` setelah `pip install` | Paket terpasang di Python lain. Pakai `python -m pip install ...`. |
| Path error di Colab | Pastikan semua perintah dijalankan dari root repo (`%cd ASR-Whisper-Bahasa-Jawa`). |
 
---

## 7. Aturan repo
 
- **Jangan commit file audio (`.wav`) atau checkpoint model.** Cek dengan `git status` sebelum commit.
- Prediksi model disimpan dalam format CSV yang sama: `id, speaker, topic, reference, prediction, run_name`.
- Setiap run eksperimen buat catatan di `experiments/experiment_log.csv`.