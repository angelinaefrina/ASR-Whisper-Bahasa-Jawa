""""Membuat 5 fold speaker-independent dari manifest kelompok sendiri (manifest K1)"""
import argparse
from pathlib import Path

import pandas as pd

CORPUS = "K1"
FOLDS = {
    1: {"test": ["S01", "S07"], "val": ["S03"]},
    2: {"test": ["S02", "S03"], "val": ["S08"]},
    3: {"test": ["S04", "S08"], "val": ["S09"]},
    4: {"test": ["S05", "S09"], "val": ["S10"]},
    5: {"test": ["S06", "S10"], "val": ["S07"]},
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="data/manifests/segments_K1.csv")
    p.add_argument("--extra_train", nargs="*", default=[],
                   help="manifest korpus lain, hanya untuk training")
    p.add_argument("--out_dir", default="data/splits")
    args = p.parse_args()

    df = pd.read_csv(args.manifest).query("keep")
    extra = (pd.concat([pd.read_csv(m).query("keep") for m in args.extra_train])
             if args.extra_train else None)

    summary = []
    for k, f in FOLDS.items():
        test_spk = {f"{CORPUS}_{s}" for s in f["test"]}
        val_spk = {f"{CORPUS}_{s}" for s in f["val"]}
        splits = {
            "train": df[~df.speaker.isin(test_spk | val_spk)],
            "val": df[df.speaker.isin(val_spk)],
            "test": df[df.speaker.isin(test_spk)],
        }

        # Pengaman 1: tidak boleh ada penutur yang muncul di dua split
        spk = {name: set(s.speaker) for name, s in splits.items()}
        assert not (spk["train"] & spk["val"]), f"Fold {k}: penutur bocor train-val"
        assert not (spk["train"] & spk["test"]), f"Fold {k}: penutur bocor train-test"
        assert not (spk["val"] & spk["test"]), f"Fold {k}: penutur bocor val-test"
        # Pengaman 2: setiap segmen K1 terpakai tepat satu kali
        assert sum(len(s) for s in splits.values()) == len(df), f"Fold {k}: ada segmen hilang/ganda"

        if extra is not None:
            splits["train"] = pd.concat([splits["train"], extra])

        out = Path(args.out_dir) / f"fold{k}"
        out.mkdir(parents=True, exist_ok=True)
        for name, s in splits.items():
            s.to_csv(out / f"{name}.csv", index=False)
            summary.append({
                "fold": k, "split": name, "segmen": len(s),
                "menit": round(s.duration.sum() / 60, 1),
                "penutur": " ".join(sorted(s.speaker.unique())),
            })

    summ = pd.DataFrame(summary)
    summ.to_csv(Path(args.out_dir) / "split_summary.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()