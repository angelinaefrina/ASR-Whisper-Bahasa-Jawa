# Sistem Pengenal Ucapan (ASR) Bahasa Jawa Berbasis Whisper

> **Status: Draft (Korpus K1)** — Dokumentasi dan hasil eksperimen saat ini menggunakan korpus Fase 1 Kelompok 1 (`K1`, 904 segmen, 10 penutur) dan belum menggabungkan korpus dari kelompok lain.

Proyek Tugas Besar **IF4071 Pemrosesan Ucapan** (Semester 1 2026/2027) — membangun, mengevaluasi, dan mendemonstrasikan sistem *Automatic Speech Recognition* (ASR) untuk **Bahasa Jawa** (*low-resource regional language*) menggunakan model Transformer encoder-decoder **OpenAI Whisper**.

---

## Ringkasan

Bahasa Jawa merupakan bahasa daerah dengan jumlah penutur besar di Indonesia, namun sumber daya data ucapan bertranskrip (*paired speech-text*) masih terbatas. Model ASR multibahasa siap pakai (*zero-shot*) seperti Whisper sering kesulitan mengenali kosakata Bahasa Jawa, terpengaruh ejaan Bahasa Indonesia, atau mengalami halusinasi.

Pada proyek ini, kami menguji seberapa jauh **adaptasi (*fine-tuning*) Whisper pada korpus suara Bahasa Jawa berukuran kecil** dapat meningkatkan akurasi transkripsi, serta membedah secara kuantitatif **mengapa** kesalahan terjadi dan **apa** perbaikan paling berdampak:

- **Fine-tuning memangkas error secara drastis**: Model `openai/whisper-small` yang di-*fine-tune* dengan evaluasi *5-fold speaker-independent cross-validation* mencapai **WER 34.15%** dan **CER 11.08%** (`beam_size=5`), jauh lebih baik dibanding baseline *zero-shot* (lihat [Evaluasi Zero-Shot](#evaluasi-zero-shot-model-pretrained)).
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

### Evaluasi Zero-Shot (Model Pretrained)

Model Whisper *pretrained* diuji tanpa pelatihan tambahan menggunakan `openai-whisper` 20250625. Semua angka di bagian ini dihitung **dengan standardisasi ejaan** (kolom `wer_baku` dan `cer_baku` pada [`results/zeroshot/zeroshot_all_runs.csv`](results/zeroshot/zeroshot_all_runs.csv)). WER dapat melebihi 100% karena kata sisipan ikut dihitung sebagai kesalahan.

#### Pengaruh Ukuran Model

Validasi Fold 1 (118 segmen yang dinilai; 1 dari 119 segmen memiliki referensi kosong setelah normalisasi), token bahasa `jw`.

| Model | WER greedy | WER beam5 | CER greedy | CER beam5 |
| :--- | ---: | ---: | ---: | ---: |
| tiny | 163.3% | 191.0% | 87.9% | 124.7% |
| base | 119.6% | 126.4% | 74.5% | 64.7% |
| small | 173.7% | 271.2% | 186.2% | 201.7% |
| medium | 87.8% | 85.1% | 49.5% | 41.6% |
| large-v3 | 77.4% | 63.7% | 44.1% | 26.8% |
| large-v3-turbo | 67.5% | **59.9%** | 26.7% | **23.7%** |

#### Pengaruh Token Bahasa

Validasi Fold 1 (118 segmen yang dinilai), `beam=5`, ditulis sebagai WER / CER.

| Model | `jw` | `id` | `auto` |
| :--- | :---: | :---: | :---: |
| base | 126.4% / 64.7% | 130.0% / 78.3% | 120.6% / 65.8% |
| small | 271.2% / 201.7% | 74.2% / 35.5% | 110.1% / 64.3% |
| medium | 85.1% / 41.6% | 80.9% / 46.4% | 92.9% / 46.5% |
| large-v3 | 63.7% / 26.8% | 68.8% / 35.8% | 83.8% / 39.0% |
| large-v3-turbo | **59.9% / 23.7%** | 69.9% / 33.5% | 71.1% / 34.8% |

Token dengan WER terendah berbeda antarmodel: `auto` untuk base, `id` untuk small dan medium, serta `jw` untuk large-v3 dan large-v3-turbo.

#### Baseline pada Data Test

Baseline memakai token `id`, sama dengan model fine-tuned.

**Test Fold 1 (178 segmen)**

| Model | WER greedy | WER beam5 | CER greedy | CER beam5 |
| :--- | ---: | ---: | ---: | ---: |
| base | 96.5% | 88.8% | 45.6% | 37.5% |
| small | 81.0% | 76.8% | 29.4% | 25.6% |
| medium | 77.8% | 70.3% | 33.9% | 23.3% |
| large-v3-turbo | 59.5% | **56.3%** | 18.5% | **15.4%** |

**whisper-small pada 5 fold (rata-rata ± simpangan baku)**

| Decoding | WER | CER |
| :--- | :---: | :---: |
| greedy | 75.26 ± 6.80% | 29.91 ± 5.06% |
| beam5 | 72.76 ± 3.33% | 28.54 ± 2.99% |

> Pada tabel ini, seluruh segmen dihitung seperti pada evaluasi model fine-tuned, termasuk satu segmen Fold 2 yang referensinya kosong setelah normalisasi. transcribe.py tidak menghitung segmen tersebut, sehingga rata-rata dari CSV di repositori sedikit berbeda (WER beam5 72.75%, bukan 72.76%)..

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
│   └── Eksperimen ZeroShot.ipynb         # Notebook eksperimen zero-shot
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

### 5. Inferensi & Eksperimen Zero-Shot (CLI)

Eksperimen zero-shot dijalankan di Google Colab (GPU T4) melalui [`src/inference/transcribe.py`](src/inference/transcribe.py). Audio segmen di `data/segments/` harus sudah dibuat (langkah 2).

| Subperintah | Fungsi |
| :--- | :--- |
| `run` | Mentranskripsi satu atau beberapa buah kumpulan pada fold/split data dengan kombinasi model, token bahasa, dan decoding, lalu menghitung WER/CER |
| `silence` | Menguji halusinasi pada audio tanpa ucapan (6 klip buatan dan jeda pada audio korpus) |
| `summarize` | Merekap metrik semua run menjadi tabel CSV |
| `file` | Mentranskripsi satu file audio |
| `check-lang` | Memeriksa token bahasa `jw` dan `id` pada tokenizer |
| `rescore` | Menghitung ulang WER/CER dari prediksi yang sudah ada |

Opsi `--models`, `--languages`, `--decodings`, dan `--folds` menimpa isi file di [`configs/zeroshot/`](configs/zeroshot/). Beberapa eksperimen memakai kombinasi yang berbeda dari isi file konfigurasi, sehingga opsinya ditulis lengkap di bawah.

> Perintah `run` melewati hasil yang sudah ada di `experiments/runs/`; tambahkan `--overwrite` untuk menjalankannya ulang. Perintah `silence` dan `rescore` tidak melewatinya, sehingga hasil lama langsung tertimpa.

**Eksperimen 1: pengaruh ukuran model** (validasi Fold 1, token `jw`)
```bash
python src/inference/transcribe.py run --config configs/zeroshot/01_model_size.yaml
```

**Eksperimen 2: pengaruh token bahasa** (validasi Fold 1, `jw` / `id` / `auto`)
```bash
python src/inference/transcribe.py run --config configs/zeroshot/02_language.yaml \
  --models base small medium large-v3 large-v3-turbo
```

**Eksperimen 3: pengaruh decoding terhadap halusinasi.** Perintah pertama untuk audio berisi ucapan, perintah kedua untuk audio tanpa ucapan. Perintah kedua mengambil jeda dari audio korpus di `data/raw/Korpus_Bahasa_Jawa/` (jeda disini maksudnya adalah gap antar segment transkripsi); jika folder tersebut tidak ada, hanya klip buatan yang diuji.
```bash
python src/inference/transcribe.py run --config configs/zeroshot/03_hallucination.yaml \
  --models small large-v3 large-v3-turbo
python src/inference/transcribe.py silence --config configs/zeroshot/03_hallucination.yaml \
  --models small large-v3 large-v3-turbo
```

**Eksperimen 4: baseline pada data test** (token `id`). Perintah pertama untuk perbandingan empat model pada Fold 1, perintah kedua untuk `small` pada 5 fold.
```bash
python src/inference/transcribe.py run --config configs/zeroshot/04_test_cv.yaml \
  --models base small medium large-v3-turbo --languages id --decodings greedy beam5 --folds 1
python src/inference/transcribe.py run --config configs/zeroshot/04_test_cv.yaml \
  --models small --languages id --decodings greedy beam5 --folds 1 2 3 4 5
```

**Rekap hasil dan transkripsi satu file**
```bash
python src/inference/transcribe.py summarize
python src/inference/transcribe.py file path/ke/audio.wav --model small --language id --decoding beam5
```

`run`, `silence`, dan `summarize` menulis tabel ke `results/tables/`. Tabel hasil eksperimen yang dilaporkan disimpan di [`results/zeroshot/`](results/zeroshot/).

### 6. Demo Interaktif (Gradio)

Demo [`experiments/demo/app.py`](experiments/demo/app.py) menampilkan transkripsi model **pretrained** dan **fine-tuned** secara berdampingan. Audio dapat diunggah, direkam, atau dipilih dari contoh test set Fold 1 (jika audio segmen tersedia). WER/CER dihitung jika transkripsi referensi diisi.

**Menjalankan di komputer lokal** (model diunduh otomatis dari Hugging Face saat pertama kali dipakai):
```bash
python experiments/demo/app.py --finetuned Ferdinand-Gabe/whisper_small_finetuned_Kelompok05_iwak
```

Buka `http://127.0.0.1:7860`. `--finetuned` juga menerima folder lokal berisi model yang sudah diunduh.

| Opsi | Fungsi |
| :--- | :--- |
| `--pretrained` | Model pembanding (bawaan: `openai/whisper-small`) |
| `--finetuned` | Folder lokal atau nama repo Hugging Face model fine-tuned |
| `--finetuned-language` | Token bahasa model fine-tuned (bawaan: `id`) |
| `--preload` | Memuat kedua model sebelum halaman dibuka |
| `--port` | Port aplikasi (bawaan: `7860`) |
| `--share` | Membuat tautan publik Gradio |

Catatan penggunaan:
- Pilihan awal token bahasa pretrained di halaman demo adalah `jw`. Untuk **small**, ubah menjadi **`id`**, karena small dengan `jw` banyak berhalusinasi. Untuk large-v3, `jw` memberi WER terendah pada data validasi.
- Bandingkan model dengan ukuran yang sama, misalnya `--pretrained openai/whisper-base` dengan model fine-tuned base.
- Demo dapat dijalankan di CPU, tetapi lebih lambat dibanding GPU.
- Demo memakai Hugging Face Transformers, sehingga hasil pretrained dapat sedikit berbeda dari tabel zero-shot (`openai-whisper`).
- Model medium LoRA memerlukan library `peft` dan mengunduh model dasar `openai/whisper-medium`.

**Menjalankan di Google Colab (GPU).** Dari folder repositori, jalankan demo di latar belakang:
```python
!pip install -q gradio jiwer soundfile
!nohup python -u experiments/demo/app.py --finetuned Ferdinand-Gabe/whisper_small_finetuned_Kelompok05_iwak --preload --port 7860 > demo.log 2>&1 &
```
Tunggu hingga `!tail -n 5 demo.log` menampilkan `Running on local URL`, lalu buat tautannya:
```python
from google.colab.output import eval_js
print(eval_js("google.colab.kernel.proxyPort(7860)"))
```
Hentikan demo dengan `!pkill -f experiments/demo/app.py`. Pada tautan proxy ini, pemutar audio di browser dapat tampil `0:00` walaupun transkripsi tetap berjalan. Jika pemuatan model LoRA gagal karena versi `torchao` tidak cocok, jalankan `!pip uninstall -y torchao` dan `!pip install -q -U peft`.

---

## Penyimpanan Model (Checkpoint)

Karena ukuran bobot model terlalu besar untuk GitHub (`checkpoints/` di-gitignore), model hasil fine-tuning disimpan di Hugging Face Hub:

| Model | Metode | Tautan |
| :--- | :--- | :--- |
| whisper-base | Full fine-tuning | [whisper_base_finetuned_Kelompok05_iwak](https://huggingface.co/Ferdinand-Gabe/whisper_base_finetuned_Kelompok05_iwak) |
| whisper-small | Full fine-tuning | [whisper_small_finetuned_Kelompok05_iwak](https://huggingface.co/Ferdinand-Gabe/whisper_small_finetuned_Kelompok05_iwak) |
| whisper-medium | LoRA (`r=16`, `q_proj`/`v_proj`), hanya adapter | [whisper_medium_lora_finetuned_Kelompok05_iwak](https://huggingface.co/Ferdinand-Gabe/whisper_medium_lora_finetuned_Kelompok05_iwak) |

Model medium hanya berisi adapter LoRA, sehingga memerlukan `peft` dan model dasar `openai/whisper-medium`.

**Model pretrained yang digunakan:** [`tiny`](https://huggingface.co/openai/whisper-tiny), [`base`](https://huggingface.co/openai/whisper-base), [`small`](https://huggingface.co/openai/whisper-small), [`medium`](https://huggingface.co/openai/whisper-medium), [`large-v3`](https://huggingface.co/openai/whisper-large-v3), dan [`large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo). Eksperimen zero-shot memuat bobotnya melalui library `openai-whisper`; fine-tuning dan demo memuatnya dari Hugging Face Hub.

---

## Referensi Utama
- Radford, A., et al. (2023). *Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)*. ICML.
- Hu, E. J., et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.
- Hugging Face Transformers, Datasets, Accelerate, & PEFT: https://huggingface.co/docs
- JiWER (WER/CER evaluation): https://github.com/jitsi/jiwer
- OpenAI Whisper (repositori dan library `openai-whisper` 20250625): https://github.com/openai/whisper
- Model pretrained Whisper di Hugging Face Hub: https://huggingface.co/openai
- Gradio (antarmuka demo): https://github.com/gradio-app/gradio
