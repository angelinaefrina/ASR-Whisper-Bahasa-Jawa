"""Statistik korpus K1 dan split"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("results/data/K1")
(OUT / "figures").mkdir(parents=True, exist_ok=True)

m = pd.read_csv("data/manifests/segments_K1_baru.csv")
kept = m[m.keep].copy()
kept["n_kata"] = kept.text_norm.str.split().str.len()
vocab_all = set(" ".join(kept.text_norm).split())

# 1. Ringkasan korpus
ringkasan = pd.DataFrame([
    ("Segmen anotasi", len(m)),
    ("Segmen dipakai", len(kept)),
    ("Segmen dibuang ([NAMA]/[UNCLEAR])", int((~m.keep).sum())),
    ("Durasi dipakai (menit)", round(kept.duration.sum() / 60, 1)),
    ("Jumlah kata", int(kept.n_kata.sum())),
    ("Kosakata (kata unik)", len(vocab_all)),
    ("Durasi segmen min/median/maks (detik)",
     f"{kept.duration.min():.2f} / {kept.duration.median():.2f} / {kept.duration.max():.2f}"),
], columns=["item", "nilai"])

# 2. Per penutur dan per topik
agg = dict(segmen=("id", "size"),
           menit=("duration", lambda d: round(d.sum() / 60, 1)),
           kata=("n_kata", "sum"))
per_penutur = kept.groupby("speaker").agg(
    gender=("gender", "first"), tipe=("speaker_type", "first"),
    dialek=("dialect", "first"), **agg).reset_index()
per_topik = kept.groupby("topic").agg(**agg).reset_index()

# 3. OOV: kata di test yang tidak pernah muncul di train
oov_rows = []
for k in range(1, 6):
    train = pd.read_csv(f"data/splits/fold{k}/train.csv")
    test = pd.read_csv(f"data/splits/fold{k}/test.csv")
    vocab_train = set(" ".join(train.text_norm).split())
    tokens = " ".join(test.text_norm).split()
    types = set(tokens)
    oov_rows.append({
        "fold": k,
        "kata_test": len(tokens),
        "oov_token_%": round(100 * sum(w not in vocab_train for w in tokens) / len(tokens), 1),
        "kata_unik_test": len(types),
        "oov_unik_%": round(100 * len(types - vocab_train) / len(types), 1),
    })
oov = pd.DataFrame(oov_rows)

# 4. Distribusi durasi segmen
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(kept.duration, bins=30, color="#4C72B0", edgecolor="white")
ax.set_xlabel("Durasi segmen (detik)")
ax.set_ylabel("Jumlah segmen")
ax.set_title(f"Distribusi durasi segmen korpus K1 (n = {len(kept)})")
fig.tight_layout()
fig.savefig(OUT / "figures" / "distribusi_durasi_segmen.png", dpi=150)

for name, df in [("ringkasan_korpus", ringkasan), ("per_penutur", per_penutur),
                 ("per_topik", per_topik), ("oov_per_fold", oov)]:
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n=== {name} ===\n{df.to_string(index=False)}")