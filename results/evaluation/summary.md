# Laporan Evaluasi & Analisis Kesalahan ASR Bahasa Jawa (Whisper)

Dokumen ini menyajikan analisis menyeluruh **Deskriptif → Diagnostik/Prediktif → Preskriptif** atas hasil evaluasi 5-fold *speaker-independent cross-validation* (904 ujaran, 10 penutur) dan perbandingan ukuran model pada Fold 1 (178 ujaran).

---

## 1. Analisis Deskriptif (Apa yang Terjadi?)

### 1.1 Kinerja 5-Fold Cross-Validation (`whisper-small` Fine-Tuned)
- **Beam Search (`beam=5`)**: Micro WER **34.15%** (CER **11.08%**), lebih baik **2.70 pp** dibanding Greedy (`beam=1`: WER **36.85%**, CER **11.94%**).
- **Uji Signifikansi Paired Bootstrap (2.000 iterasi)**: $\Delta\text{WER} = -2.70$ pp (95% CI: `[-4.13, -1.32]` pp, $p = 0.0000$) → **signifikan secara statistik**.
- **Komposisi Error (`beam=5`)**: Substitusi **80.8%** (3087 kata), Delesi **8.4%** (321 kata), Insersi **10.8%** (412 kata). Error sangat didominasi oleh **substitusi**, bukan delesi atau halusinasi panjang.

### 1.2 Perbandingan Ukuran Model (Fold 1 Test, `beam=5`)

| Model | Metode | Test WER | Test CER | $\Delta$ WER vs `small` | Bootstrap $p$ | Peak VRAM (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `whisper-base` | Full fine-tuning | 40.72% | 12.55% | +8.46 pp | 0.0000 | 279 |
| `whisper-small` | Full fine-tuning | 32.26% | 9.31% | baseline | - | 1749 |
| `whisper-medium (LoRA r=16)` | LoRA (q_proj, v_proj) | 47.34% | 11.99% | +15.08 pp | 0.0000 | 2935 |

> **Insight Ukuran Model**: `whisper-small` (full fine-tuning) mencapai WER terbaik (**32.26%**) di Fold 1, mengungguli `whisper-base` (40.72%) dan `whisper-medium` LoRA `r=16` (47.34%). Menariknya, CER `medium_lora` (11.99%) relatif dekat dengan `base` (12.55%) meski WER lebih tinggi — indikasi bahwa LoRA 3 epoch hanya pada `q_proj/v_proj` mengalami *under-adaptation* di level kata pada korpus kecil (~600 segmen latih).

### 1.3 Taksonomi Kesalahan Kata (5-Fold `whisper-small`, `beam=5`)

| Kategori Kesalahan | Jumlah | Proporsi dari Total Error |
| :--- | ---: | ---: |
| `phonetic_orthographic_near` | 1343 | 35.2% |
| `lexical_substitution` | 1261 | 33.0% |
| `javanese_orthographic_variant` | 446 | 11.7% |
| `insertion` | 412 | 10.8% |
| `deletion` | 321 | 8.4% |
| `indonesian_interference` | 21 | 0.5% |
| `word_boundary_split_merge` | 16 | 0.4% |

**Top 10 Substitusi Kata Paling Sering Terjadi:**

| Referensi (Jawa) | Prediksi Model | Frekuensi | Kategori |
| :--- | :--- | ---: | :--- |
| `ya` | `yo` | 19 | `javanese_orthographic_variant` |
| `yo` | `ya` | 16 | `javanese_orthographic_variant` |
| `trus` | `terus` | 15 | `javanese_orthographic_variant` |
| `pengin` | `pengen` | 13 | `javanese_orthographic_variant` |
| `uga` | `ugo` | 13 | `javanese_orthographic_variant` |
| `bocah` | `pocah` | 13 | `phonetic_orthographic_near` |
| `ana` | `ono` | 12 | `javanese_orthographic_variant` |
| `amarga` | `amargo` | 12 | `javanese_orthographic_variant` |
| `saka` | `seko` | 12 | `javanese_orthographic_variant` |
| `awake` | `awakke` | 11 | `phonetic_orthographic_near` |

### 1.4 Variasi Antar-Penutur, Dialek, dan Kualitas Audio
- **Rentang Antar-Penutur**: Penutur terbaik `K1_S02` (18.72% WER) vs terburuk `K1_S03` (48.25% WER) — kesenjangan **29.5 pp**.
- **Kata OOV vs In-Vocabulary**: Word error rate pada kata yang **belum pernah muncul di data latih fold terkait (OOV)** adalah **62.33%** (2304 token), jauh lebih tinggi dibanding kata **In-Vocabulary** sebesar **22.20%** (8881 token) — rasio risiko **2.81x**.

---

## 2. Analisis Diagnostik & Prediktif (Mengapa Terjadi & Apa Prediktor Utamanya?)

Model regresi linier terstandarisasi (OLS untuk inferensi statistik + Ridge 5-fold *speaker-independent CV* untuk validasi keluar-sampel) dibangun untuk memprediksi `utterance_wer` dari 13 fitur linguistik, akustik, dan metadata penutur:

- **Daya Prediksi Out-of-Fold (5-Fold Speaker-Independent CV)**: $R^2_{CV} = 0.068$ (in-sample $R^2 = 0.189$), MAE = **17.54 pp WER**, Spearman $\rho = 0.335$ ($p = 3.41e-25$).
- **Prediksi Risiko Ujaran High-WER (`WER >= 50%`)**: Out-of-fold **ROC-AUC = 0.683**. Top 20% ujaran dengan skor risiko tertinggi memiliki rata-rata WER **49.4%** dan tingkat High-WER **47.8%** (**1.72x lift** dibanding baseline 27.8%). Artinya, model prediktif ini dapat dipakai sebagai *triage* otomatis untuk memilih ujaran yang perlu direview manusia (*human-in-the-loop*).

### Prediktor WER yang Signifikan Secara Statistik ($p < 0.05$)

| Fitur Prediktor | Standardized $\beta$ | Efek Marginal (pp WER) | $t$-stat | $p$-value |
| :--- | ---: | ---: | ---: | ---: |
| OOV word rate (0-1) (+10% OOV rate) | +0.228 | +3.57 pp | +3.91 | 0.0001006 |
| Speech rate (words/s) (+1 word/sec) | +0.128 | +7.05 pp | +3.41 | 0.0006824 |
| Mean log(1+train_freq) (+1 log-freq unit) | -0.124 | -5.69 pp | -2.15 | 0.03163 |
| Utterance duration (s) (+5 seconds) | -0.082 | -3.90 pp | -2.38 | 0.01764 |
| Dialect: Jawa Solo (vs Jawa Jogja/base) | +0.077 | +6.90 pp | +2.22 | 0.0267 |

---

## 3. Analisis Preskriptif (Rekomendasi Aksi & Estimasi Dampak WER)

Berdasarkan simulasi *out-of-fold* dan analisis kontrafaktual pada 904 ujaran 5-fold CV (baseline `beam=5`: **34.15% WER**), berikut prioritas aksi konkret yang diurutkan berdasarkan dampak dan upaya:

| Prioritas | Intervensi | Horizon | Estimasi $\Delta$ WER | Effort | Dasar Bukti |
| :--- | :--- | :--- | ---: | :--- | :--- |
| P0 (Implemented) | Beam Search Decoding (beam=5 vs greedy beam=1) | Immediate (Inference) | **-2.70 pp** | Low | Measured 5-fold CV (p=0.0000) |
| P1 (Implemented) | Standardize Javanese Orthography (a/o jejeg, wes/wis, trus/terus) | Implemented (src/data/normalisasi_teks.py) | **-3.18 pp** | Low | Measured on 5-fold CV (p=0.0000) |
| P1 (Quick Win) | Repetition-Loop Guard (no_repeat_ngram_size=3 / repetition_penalty) | Immediate (Inference) | **-0.04 pp** | Low | Measured (2 hallucinated utterances, 4 excess insertions) |
| P2 (Highest Impact) | Targeted OOV Vocabulary Expansion (50% OOV gap closure) | Medium-term (Fase 2+) | **-4.13 pp** | Medium | Counterfactual (OOV WER 62.3% vs IV 22.2%, n=2304 OOV tokens) |
| P2 (Dialect Coverage) | Expand Native Jawa Solo Speaker Diversity (50% gap closure) | Medium-term (Fase 2+) | **-0.69 pp** | Medium | Counterfactual (Jawa Solo WER 48.2% vs median 35.1%, n=1 speaker) |
| P2 (Acoustic Aug) | Speed Perturbation (0.9x-1.1x) for Fast Speech (>2.6 w/s, 50% gap) | Medium-term (Training) | **-0.78 pp** | Low-Medium | Counterfactual (Fast-speech WER 46.4% vs normal 32.6%, n=111) |
| P3 (Data QC & Aug) | Audio QC / VAD Padding & SpecAugment for Audio Events (50% gap) | Medium-term | **-0.22 pp** | Low-Medium | Counterfactual (Event WER 39.5% vs Clean 33.7%, n=71 segs) |

### Evaluasi Dampak Standarisasi Ortografi Jawa (Sudah Diimplementasikan di `src/data/normalisasi_teks.py`)

| Cakupan Evaluasi | WER Sebelum | WER Sesudah | $\Delta$ WER | CER Sebelum | CER Sesudah | Bootstrap $p$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5-Fold CV | whisper-small (beam=1) | 36.85% | 33.69% | **-3.16 pp** | 11.94% | 11.48% | 0.0000 |
| 5-Fold CV | whisper-small (beam=5) | 34.15% | 30.97% | **-3.18 pp** | 11.08% | 10.59% | 0.0000 |
| Fold 1 Test | whisper-small (beam=5) | 32.26% | 30.25% | **-2.01 pp** | 9.31% | 8.92% | 0.0000 |
| Fold 2 Test | whisper-small (beam=5) | 35.88% | 33.05% | **-2.83 pp** | 11.23% | 10.99% | 0.0000 |
| Fold 3 Test | whisper-small (beam=5) | 33.09% | 29.50% | **-3.59 pp** | 9.41% | 9.03% | 0.0000 |
| Fold 4 Test | whisper-small (beam=5) | 23.08% | 19.67% | **-3.41 pp** | 6.99% | 6.50% | 0.0000 |
| Fold 5 Test | whisper-small (beam=5) | 44.80% | 40.78% | **-4.02 pp** | 17.11% | 16.31% | 0.0000 |
| Fold 1 Test | whisper-base (beam=5) | 40.72% | 38.71% | **-2.01 pp** | 12.55% | 12.19% | 0.0000 |
| Fold 1 Test | whisper-small (beam=5) | 32.26% | 30.25% | **-2.01 pp** | 9.31% | 8.92% | 0.0000 |
| Fold 1 Test | whisper-medium (LoRA r=16) (beam=5) | 47.34% | 44.95% | **-2.39 pp** | 11.99% | 11.56% | 0.0000 |

### Ringkasan Rencana Aksi & Saran Perbaikan (Bab 10 Laporan)
1. **Sudah Diimplementasikan (Immediate Impact)**:
   - **Beam Search (`beam=5`)**: menurunkan 5-fold WER sebesar **-2.70 pp** ($p < 0.0001$).
   - **Standarisasi Ortografi Bahasa Jawa** di `src/data/normalisasi_teks.py` (`a`/`o` jejeg-miring, `i`/`e`, `dh`/`d`, pemendekan `trus`→`terus`, dan pembersihan filler `eem`): menurunkan 5-fold WER tambahan sebesar **-3.18 pp** ($p < 0.0001$) serta menghilangkan *pseudo-OOV* tanpa menambah data luar.
2. **Quick Win Inferensi (Tanpa Re-training)**: Tambahkan `no_repeat_ngram_size=3` pada `generate()` di inferensi/demo untuk mencegah halusinasi repetisi ekstrem (seperti `K1_S10-T04-20102026_0024`, 637.5% WER).
3. **Saran Perbaikan Training & Regularisasi (Future Work — Perlu Tuning di Validation Set)**:
   - Uji **regularisasi ringan** secara bertahap (`label_smoothing_factor=0.05–0.1`, `apply_spec_augment=True`) dan **speed perturbation (0.9x–1.1x)** untuk menekan *catastrophic forgetting* pada kata OOV umum serta penalti bicara cepat (+7.05 pp per +1 kata/detik), sambil memantau *train vs val loss* agar tidak terjadi *underfitting*.
   - Untuk `whisper-medium` LoRA, perluas `target_modules` ke seluruh proyeksi linear (`q/k/v/out_proj, fc1, fc2`) dengan epoch lebih panjang (6–10 epoch) + *early stopping*.
4. **Saran Pengembangan Korpus (Jangka Menengah)**: Tambah keragaman penutur **Jawa Solo** (saat ini baru 1 penutur `K1_S03`) dan perluas cakupan kosakata OOV Bahasa Jawa pada perekaman lanjutan yang telah melalui *quality control* ketat.

---

## Daftar Artefak Output
- Tabel lengkap: `results/evaluation/tables/01_*.csv` hingga `11_orthography_standardization_eval.csv`
- Contoh ujaran (format Spesifikasi 5.C): `results/evaluation/tables/07_sample_predictions.md`
- Grafik analisis: `results/evaluation/figures/01_*.png` hingga `06_*.png`
