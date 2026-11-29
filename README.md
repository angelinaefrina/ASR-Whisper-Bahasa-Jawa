# Sistem Pengenal Ucapan (ASR) Bahasa Jawa Berbasis Whisper

> **Status: Draft (Korpus K1)** — Dokumentasi dan hasil eksperimen saat ini menggunakan korpus Fase 1 Kelompok 1 (`K1`, 904 segmen, 10 penutur) dan belum menggabungkan korpus dari kelompok lain.

Proyek Tugas Besar **IF4071 Pemrosesan Ucapan** (Semester 1 2026/2027) — membangun, mengevaluasi, dan mendemonstrasikan sistem *Automatic Speech Recognition* (ASR) untuk **Bahasa Jawa** (*low-resource regional language*) menggunakan model Transformer encoder-decoder **OpenAI Whisper**.

---

## Ringkasan

Bahasa Jawa merupakan bahasa daerah dengan jumlah penutur besar di Indonesia, namun sumber daya data ucapan bertranskrip (*paired speech-text*) masih terbatas. Model ASR multibahasa siap pakai (*zero-shot*) seperti Whisper sering kesulitan mengenali kosakata Bahasa Jawa, terpengaruh ejaan Bahasa Indonesia, atau mengalami halusinasi.

Pada proyek ini, kami menguji seberapa jauh **adaptasi (*fine-tuning*) Whisper pada korpus suara Bahasa Jawa berukuran kecil** dapat meningkatkan akurasi transkripsi, serta membedah secara kuantitatif **mengapa** kesalahan terjadi dan **apa** perbaikan paling berdampak:

- **Fine-tuning memangkas error secara drastis**: Model `openai/whisper-small` yang di-*fine-tune* dengan evaluasi *5-fold speaker-independent cross-validation* mencapai **WER 34.15%** dan **CER 11.08%** (`beam_size=5`), jauh lebih baik dibanding baseline *zero-shot* (`whisper-small` zero-shot >100% WER; bahkan `whisper-large-v3` zero-shot masih ~84.7% WER pada Fold 1 Val).
- **Ukuran model tidak selalu "lebih besar lebih baik" pada data kecil**: Pada Fold 1 Test (`beam=5`), `whisper-small` full fine-tuning (**32.26% WER**) mengungguli `whisper-base` full fine-tuning (**40.72%**) maupun `whisper-medium` LoRA `r=16` (**47.34%**).
- **Beam search terbukti signifikan**: Menggunakan `beam_size=5` menurunkan 5-fold WER sebesar **-2.70 pp** dibanding greedy decoding (`beam=1`, *paired bootstrap* $p < 0.0001$).
- **Akar masalah utama bukan sekadar akustik, melainkan OOV & ortografi**:
  1. **Kata Out-of-Vocabulary (OOV)** memiliki tingkat kesalahan **62.33%** vs **22.20%** pada kata *in-vocabulary* (**risio risiko 2.81x**) dan menjadi prediktor WER terkuat secara statistik ($p = 0.0001$).
  2. **Inkonsistensi ejaan Bahasa Jawa dua arah** (`ya`↔`yo`, `uga`↔`ugo`, `utawa`↔`utowo`, `wis`↔`wes`, `trus`↔`terus`) menyumbang **11.4%** dari seluruh error kata. Penerapan **standarisasi ortografi Bahasa Jawa** di preprocessing & evaluasi menurunkan 5-fold WER tambahan sebesar **-3.18 pp** menjadi **30.97% WER** (CER **10.59%**, $p < 0.0001$) tanpa menambah data eksternal.
  3. **Efek penutur**: Penutur *non-native* di korpus ini mencatat WER lebih rendah (**22.9%**) dibanding rata-rata *native* (**36.8%**), tetapi analisis regresi multivariat membuktikan hal ini disebabkan oleh *confounding* **OOV rate rendah** dan **laju bicara lebih lambat**, bukan status *non-native* itu sendiri.

---

## Kontributor

| Nama | NIM | Fokus Kontribusi |
| :--- | :---: | :--- |
| **Stefan Mattew Susanto** | `13523020` | Eksperimen variasi ukuran model (`whisper-base` & `whisper-medium` LoRA PEFT) |
| **Ferdinand Gabe Tua Sinaga** | `13523051` | Eksperimen *zero-shot*, skrip inferensi CLI, dan aplikasi demo Gradio |
| **Angelina Efrina Prahastaputri** | `13523060` | Persiapan data, koreksi anotasi, segmentasi audio, normalisasi teks, dan 5-fold *speaker-independent split* |
| **Henry Filberto Shenelo** | `13523108` | Pipeline *fine-tuning* `whisper-small`, tuning hyperparameter, 5-fold CV, dan visualisasi training |
| **Ahmad Syafiq** | `13523135` | Standarisasi ortografi Bahasa Jawa, modul evaluasi & analisis kesalahan (deskriptif, prediktif, preskriptif), dan dokumentasi |

---

## Data & Metodologi Teknis

### 1. Korpus Suara & Pembagian Data (*Speaker-Independent*)
- **Sumber korpus Fase 1**: [`angelinaefrina/Korpus_Bahasa_Jawa`](https://github.com/angelinaefrina/Korpus_Bahasa_Jawa) (tag `v1.1-koreksi`).
- **Spesifikasi audio**: WAV, 16 kHz, mono, 16-bit.
- **Ukuran dataset bersih (`K1`)**: **904 segmen ujaran** dari **10 penutur** (8 *native*, 2 *non-native*; 4 label dialek: Jawa Jogja, Jawa Solo, Jawa Timuran, Jawa umum; 4 topik: `INTRO`, `DAILY`, `WORK_EDUCATION`, `TRAVEL`), dengan durasi rata-rata 6.73 detik/segmen.
- **Strategi evaluasi**: **5-Fold Speaker-Independent Cross-Validation** (penutur pada *validation* dan *testing* tidak pernah muncul di *training*).

| Fold | Penutur Test | Penutur Validation | Penutur Training | Peran |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `S01`, `S07` | `S03` | 7 penutur lainnya | Split utama untuk eksperimen hyperparameter & ukuran model |
| **2** | `S02`, `S03` | `S08` | 7 penutur lainnya | Evaluasi 5-fold CV |
| **3** | `S04`, `S08` | `S09` | 7 penutur lainnya | Evaluasi 5-fold CV |
| **4** | `S05`, `S09` | `S10` | 7 penutur lainnya | Evaluasi 5-fold CV |
| **5** | `S06`, `S10` | `S07` | 7 penutur lainnya | Evaluasi 5-fold CV |

Detail lengkap alur data tersedia di [`src/data/README.md`](src/data/README.md) dan [`data/splits/split_summary.csv`](data/splits/split_summary.csv).

### 2. Preprocessing & Standarisasi Ortografi
Implementasi di [`src/data/normalisasi_teks.py`](src/data/normalisasi_teks.py):
- *Lowercasing*, normalisasi Unicode NFKC, konversi `é`/`è` → `e`, penghapusan tanda baca dan tag `[TRUNCATED]`, serta pemisahan kata ulang (`bocah-bocah` → `bocah bocah`).
- Penghapusan *filler* (`eee`, `eem`, `eh`, `hmm`, `mmm`, `ah`) dan penyaringan segmen bertag `[NAMA]`/`[UNCLEAR]`.
- **Standarisasi ortografi Bahasa Jawa** (`standardize_javanese_orthography()`): menyeragamkan variasi ejaan kolokial/fonetik dua arah ke bentuk baku Bahasa Jawa (`yo`→`ya`, `ugo`→`uga`, `utowo`→`utawa`, `dino`→`dina`, `wes`→`wis`, `neng`→`ning`, `trus`/`teros`→`terus`, `dewe`→`dhewe`, dll.).

### 3. Arsitektur & Konfigurasi Eksperimen
- **Model & Framework**: `openai/whisper-{base,small,medium}` via Hugging Face `transformers`, `datasets`, `accelerate`, `peft` (LoRA), `openai-whisper`, `PyTorch`, dan `jiwer`.
- **Variasi eksperimen yang dijalankan**:
  1. **Zero-Shot Baseline**: variasi ukuran model (`tiny`–`large-v3`), token bahasa (`jw`, `id`, `auto`), dan konfigurasi anti-halusinasi ([`configs/zeroshot/`](configs/zeroshot/)).
  2. **Hyperparameter Study (Fold 1, `whisper-small`)**: *learning rate* (`5e-6`, `1e-5`, `3e-5`), *epoch* (`3`, `5`, `8`), *encoder freezing* (`full` vs `frozen`), dan *language token* (`jw` vs `id`) → konfigurasi terbaik: `lr=3e-5`, `epochs=3`, `full fine-tuning`, `train_language=id`.
  3. **Variasi Ukuran Model (Fold 1)**: `whisper-base` (full, ~72.6M param), `whisper-small` (full, ~241.7M param), dan `whisper-medium` dengan **LoRA** (`q_proj`, `v_proj`, `r=16` ~4.7M trainable param & `r=32` ~9.4M trainable param) sebagai alternatif saat VRAM terbatas.
  4. **Strategi Decoding**: Greedy (`beam_size=1`) vs Beam Search (`beam_size=5`).

---

## Hasil Utama & Analisis

### 1. Evaluasi 5-Fold CV (`whisper-small`) & Dampak Standarisasi Ortografi

| Cakupan Evaluasi | WER (Raw) | WER (Ortografi Baku) | $\Delta$ WER | CER (Raw → Baku) | Bootstrap $p$ |
| :--- | ---: | ---: | ---: | :---: | ---: |
| **5-Fold CV (`beam=1`, Greedy)** | 36.85% | **33.69%** | **-3.16 pp** | 11.94% → **11.48%** | `<0.0001` |
| **5-Fold CV (`beam=5`, Beam Search)** | 34.15% | **30.97%** | **-3.18 pp** | 11.08% → **10.59%** | `<0.0001` |
| Fold 1 Test (`beam=5`) | 32.26% | 30.25% | -2.01 pp | 9.31% → 8.92% | `<0.0001` |
| Fold 2 Test (`beam=5`) | 35.88% | 33.05% | -2.83 pp | 11.23% → 10.99% | `<0.0001` |
| Fold 3 Test (`beam=5`) | 33.09% | 29.50% | -3.59 pp | 9.41% → 9.03% | `<0.0001` |
| Fold 4 Test (`beam=5`) | 23.08% | 19.67% | -3.41 pp | 6.99% → 6.50% | `<0.0001` |
| Fold 5 Test (`beam=5`) | 44.80% | 40.78% | -4.02 pp | 17.11% → 16.31% | `<0.0001` |

![Hasil 5-Fold Cross Validation Whisper-Small](results/finetuning/figures/cv_folds.png)

### 2. Perbandingan Ukuran Model (Fold 1 Test, `beam=5`)

| Model | Metode | Test WER (Raw) | Test WER (Baku) | Test CER (Raw) | Peak VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `openai/whisper-base` | Full fine-tuning | 40.72% | 38.71% | 12.55% | 279 MB |
| **`openai/whisper-small`** | **Full fine-tuning** | **32.26%** | **30.25%** | **9.31%** | **1,749 MB** |
| `openai/whisper-medium` | LoRA (`r=16`, `q/v_proj`) | 47.34% | 44.95% | 11.99% | 2,935 MB |

![Perbandingan Ukuran Model dan Trade-off VRAM](results/evaluation/figures/04_model_size_tradeoff_fold1.png)

### 3. Analisis Kesalahan: Deskriptif, Prediktif, dan Preskriptif

- **Komposisi & Taksonomi Error**: 80.8% error berupa substitusi, didominasi kesalahan fonetik/ortografi dekat (35.4%), substitusi leksikal (33.0%), dan varian ortografi Jawa `a`/`o` & `i`/`e` (11.4%).
  ![Komposisi Error dan Taksonomi Kesalahan](results/evaluation/figures/01_error_breakdown_and_taxonomy.png)
- **Variasi Penutur & Dialek**: Rentang antar-penutur mencapai 29.5 pp (`K1_S02` 18.7% vs `K1_S03` Jawa Solo 48.2%).
  ![Pengaruh Penutur, Native/Non-Native, dan Dialek](results/evaluation/figures/02_wer_by_speaker_and_dialect.png)
- **Faktor Prediktif WER**: Model regresi 13 fitur (5-fold *speaker-independent* CV, *High-WER triage* ROC-AUC **0.683**, lift top-20% risiko **1.72x**) mengidentifikasi 5 penggerak signifikan ($p < 0.05$): **OOV rate** (+3.57 pp per +10% OOV), **laju bicara** (+7.05 pp per +1 kata/detik), **frekuensi kata latih** (-5.69 pp), **durasi ujaran** (-3.90 pp per +5 detik), dan **dialek Jawa Solo** (+6.90 pp).
  ![Analisis Prediktif Faktor Penentu WER](results/evaluation/figures/05_predictive_wer_drivers.png)
- **Prioritas Perbaikan Preskriptif**:
  ![Analisis Preskriptif Estimasi Penurunan WER](results/evaluation/figures/06_prescriptive_impact_waterfall.png)

> Laporan lengkap analisis kesalahan tersedia di [`results/evaluation/summary.md`](results/evaluation/summary.md) dan tabel contoh prediksi format Spesifikasi 5.C di [`results/evaluation/tables/07_sample_predictions.md`](results/evaluation/tables/07_sample_predictions.md).

---

## Struktur Repositori

```text
ASR-Whisper-Bahasa-Jawa/
├── configs/
│   ├── data.yaml                         # Konfigurasi korpus & split
│   ├── finetune/                         # Konfigurasi training (base, small, medium_lora)
│   └── zeroshot/                         # Konfigurasi eksperimen zero-shot
├── data/
│   ├── manifests/segments_K1.csv         # Manifest 904 segmen bersih
│   ├── splits/fold{1..5}/{train,val,test}.csv  # 5-fold speaker-independent splits
│   └── splits/split_summary.csv          # Ringkasan jumlah segmen & durasi per fold
├── experiments/
│   └── demo/app.py                       # Aplikasi web demo interaktif (Gradio)
├── notebooks/
│   └── Eksperimen_ZeroShot.ipynb         # Notebook eksperimen zero-shot
├── results/
│   ├── finetuning/                       # Metrik, log training, dan grafik fine-tuning
│   └── evaluation/                       # Laporan, 16 tabel CSV, dan 6 grafik analisis kesalahan
├── scripts/
│   └── run_finetuning.sh                 # Skrip reproduksi end-to-end fine-tuning
├── src/
│   ├── data/                             # Cek korpus, segmentasi, normalisasi, split, loader
│   ├── train/                            # Fine-tuning, evaluasi checkpoint, agregasi, plot
│   ├── inference/                        # Skrip inferensi CLI (transcribe.py)
│   └── evaluation/                       # Metrik, analisis kesalahan, dan plot evaluasi
├── requirements.txt
└── README.md
```

---

## Setup & Cara Menjalankan Program

Semua perintah dijalankan dari **root repositori**.

### 1. Instalasi Lingkungan & Unduh Korpus Fase 1

```bash
# Clone repositori utama
git clone https://github.com/angelinaefrina/ASR-Whisper-Bahasa-Jawa.git
cd ASR-Whisper-Bahasa-Jawa

# (Disarankan) buat virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependensi
python -m pip install -r requirements.txt

# Clone korpus Fase 1 (wajib hanya jika ingin menjalankan segmentasi/training/inferensi audio)
git clone --branch v1.1-koreksi https://github.com/angelinaefrina/Korpus_Bahasa_Jawa.git data/raw/Korpus_Bahasa_Jawa
```

### 2. Preprocessing & Segmentasi Audio
*(Wajib dijalankan sekali di setiap lingkungan sebelum training/inferensi audio karena file `.wav` tidak di-commit ke Git.)*

```bash
python src/data/segmentasi_audio.py
```

*(Opsional)* Cek kualitas korpus atau bangun ulang 5-fold split:
```bash
python src/data/cek_korpus.py
python src/data/split_fold.py
```

### 3. Eksperimen Fine-Tuning & Evaluasi Checkpoint

Menjalankan seluruh studi Fold 1 + 5-fold CV `whisper-small`:
```bash
bash scripts/run_finetuning.sh all
```

Atau jalankan tahap tertentu secara terpisah:
```bash
bash scripts/run_finetuning.sh fold1-grid      # Eksperimen hyperparameter Fold 1
bash scripts/run_finetuning.sh cv 2 3 4 5      # Cross-validation Fold 2–5
bash scripts/run_finetuning.sh aggregate       # Agregasi hasil ke CSV
bash scripts/run_finetuning.sh plot            # Generate grafik training
```

Menjalankan variasi ukuran model (`whisper-base` dan `whisper-medium` LoRA):
```bash
python src/train/finetune_whisper.py --config configs/finetune/whisper_base.yaml
python src/train/finetune_whisper.py --config configs/finetune/medium_lora.yaml
```

### 4. Evaluasi & Analisis Kesalahan (Tanpa GPU / Audio Mentah)
Seluruh input prediksi dan metadata split sudah tersedia di repo, sehingga evaluasi dan pembuatan grafik dapat dijalankan langsung di CPU laptop (~10 detik):

```bash
python src/evaluation/error_analysis.py
python src/evaluation/plot_error_analysis.py
```

Output ditulis ke `results/evaluation/summary.md`, `results/evaluation/tables/`, dan `results/evaluation/figures/`.

### 5. Inferensi CLI & Demo Interaktif (Gradio)

**Inferensi Zero-Shot CLI:**
```bash
python src/inference/transcribe.py --help
```

**Demo Web Interaktif (Gradio):**
```bash
# Menggunakan checkpoint lokal hasil fine-tuning
python experiments/demo/app.py --finetuned checkpoints/finetuning/fold1/lr3e-05_ep3_full_id/best_model

# Atau langsung dari Hugging Face Hub
python experiments/demo/app.py --finetuned <user>/<repo-hf-hub>
```

---

## Penyimpanan Model (Checkpoint)

Karena ukuran bobot model terlalu besar untuk GitHub (`checkpoints/` di-gitignore), model hasil fine-tuning disimpan secara terpisah:
- **Link Checkpoint Model Terbaik (`whisper-small` 5-fold)**: *(TBD — akan diisi setelah finalisasi & upload ke Google Drive / Hugging Face Hub)*
- **Model Pretrained Referensi**: [`openai/whisper-base`](https://huggingface.co/openai/whisper-base), [`openai/whisper-small`](https://huggingface.co/openai/whisper-small), [`openai/whisper-medium`](https://huggingface.co/openai/whisper-medium)

---

## Referensi Utama
- Radford, A., et al. (2023). *Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)*. ICML.
- Hu, E. J., et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.
- Hugging Face Transformers, Datasets, Accelerate, & PEFT: https://huggingface.co/docs
- JiWER (WER/CER evaluation): https://github.com/jitsi/jiwer
