#!/usr/bin/env python
"""Generate publication-ready figures for Descriptive, Predictive, and Prescriptive ASR analysis."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREEN = "#1baf7a"
AMBER = "#eda100"
RED = "#d1495b"
SLATE = "#6c757d"


def style_axis(ax: plt.Axes, title: str, xlabel: str = "", ylabel: str = "", grid_axis: str = "x") -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_SECONDARY, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, linestyle="-")
    other = "y" if grid_axis == "x" else "x"
    ax.grid(axis=other, visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS)


def style_figure(fig: plt.Figure, title: str, footer: str = "Source: results/evaluation/tables/") -> None:
    fig.patch.set_facecolor(SURFACE)
    fig.suptitle(title, x=0.02, y=0.98, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.02, 0.01, footer, color=MUTED, fontsize=8)


def plot_01_error_taxonomy(tables_dir: Path, fig_dir: Path) -> None:
    cv = pd.read_csv(tables_dir / "01_cv_overall_and_decoding.csv")
    tax = pd.read_csv(tables_dir / "05_error_taxonomy.csv").sort_values("count", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    style_figure(fig, "1. Komposisi Error WER & Taksonomi Kesalahan Kata (5-Fold CV)")

    # Left: S/D/I stacked bar for greedy vs beam5
    labels = ["Greedy (beam=1)", "Beam Search (beam=5)"]
    sub_r = cv["sub_rate"].to_numpy() * 100
    del_r = cv["del_rate"].to_numpy() * 100
    ins_r = cv["ins_rate"].to_numpy() * 100
    x = np.arange(len(labels))
    w = 0.52

    ax1.bar(x, sub_r, width=w, color=BLUE, label="Substitution (S)")
    ax1.bar(x, del_r, width=w, bottom=sub_r, color=ORANGE, label="Deletion (D)")
    ax1.bar(x, ins_r, width=w, bottom=sub_r + del_r, color=AMBER, label="Insertion (I)")
    for i, total in enumerate(sub_r + del_r + ins_r):
        ax1.text(i, total + 0.8, f"{total:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=INK)
        ax1.text(i, sub_r[i] / 2, f"S: {sub_r[i]:.1f}%", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, max(sub_r + del_r + ins_r) * 1.18)
    style_axis(ax1, "A. Dekomposisi WER: Greedy vs Beam=5", ylabel="Error Rate (%)", grid_axis="y")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Right: Javanese Error Taxonomy
    cat_labels = {
        "lexical_substitution": "Substitusi Leksikal",
        "phonetic_orthographic_near": "Fonetik / Ortografi Dekat",
        "javanese_orthographic_variant": "Varian Ortografi Jawa (a/o, i/e)",
        "indonesian_interference": "Interferensi Bahasa Indonesia",
        "deletion": "Delesi Kata",
        "insertion": "Insersi Kata",
        "word_boundary_split_merge": "Pemisahan/Gabung Batas Kata",
    }
    cat_colors = {
        "lexical_substitution": BLUE,
        "phonetic_orthographic_near": AMBER,
        "javanese_orthographic_variant": "#8e44ad",
        "indonesian_interference": RED,
        "deletion": ORANGE,
        "insertion": SLATE,
        "word_boundary_split_merge": GREEN,
    }
    y_pos = np.arange(len(tax))
    bars = ax2.barh(
        y_pos,
        tax["share"] * 100,
        color=[cat_colors.get(c, BLUE) for c in tax["category"]],
        height=0.62,
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([cat_labels.get(c, c) for c in tax["category"]])
    for bar, cnt, sh in zip(bars, tax["count"], tax["share"]):
        ax2.text(
            bar.get_width() + 0.7,
            bar.get_y() + bar.get_height() / 2,
            f"{sh*100:.1f}% ({int(cnt)})",
            va="center",
            fontsize=8.5,
            color=INK,
        )
    ax2.set_xlim(0, (tax["share"].max() * 100) * 1.32)
    style_axis(ax2, "B. Taksonomi Kesalahan Kata (beam=5)", xlabel="Proporsi dari Total Error (%)", grid_axis="x")

    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(fig_dir / "01_error_breakdown_and_taxonomy.png", dpi=180)
    plt.close(fig)


def plot_02_speaker_and_dialect(tables_dir: Path, fig_dir: Path) -> None:
    spk = pd.read_csv(tables_dir / "03_sliced_by_speaker.csv").sort_values("wer", ascending=True)
    meta = pd.read_csv(tables_dir / "04_sliced_by_metadata.csv")
    dial = meta[meta["axis"] == "dialect"].sort_values("wer", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    style_figure(fig, "2. Pengaruh Penutur, Status Native/Non-Native, dan Dialek terhadap WER")

    # Left: Per-speaker WER colored by native vs non-native
    y1 = np.arange(len(spk))
    colors1 = [ORANGE if t == "non-native" else BLUE for t in spk["speaker_type"]]
    bars1 = ax1.barh(y1, spk["wer"] * 100, color=colors1, height=0.64)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([f"{r.group} ({r.dialect})" for r in spk.itertuples(index=False)])
    for bar, r in zip(bars1, spk.itertuples(index=False)):
        ax1.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{r.wer*100:.1f}% (CER {r.cer*100:.1f}%, n={int(r.utterances)})",
            va="center",
            fontsize=8,
            color=INK,
        )
    ax1.set_xlim(0, spk["wer"].max() * 100 * 1.42)
    style_axis(ax1, "A. WER & CER per Penutur (5-Fold Test, beam=5)", xlabel="WER (%)", grid_axis="x")
    from matplotlib.patches import Patch

    ax1.legend(
        handles=[Patch(color=BLUE, label="Native"), Patch(color=ORANGE, label="Non-Native")],
        frameon=False,
        fontsize=8.5,
        loc="lower right",
    )

    # Right: Dialect WER & CER
    y2 = np.arange(len(dial))
    h = 0.35
    ax2.barh(y2 + h / 2, dial["wer"] * 100, height=h, color=BLUE, label="WER (%)")
    ax2.barh(y2 - h / 2, dial["cer"] * 100, height=h, color=GREEN, label="CER (%)")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([f"{r.group}\n(n={int(r.utterances)})" for r in dial.itertuples(index=False)])
    for i, r in enumerate(dial.itertuples(index=False)):
        ax2.text(r.wer * 100 + 0.8, i + h / 2, f"{r.wer*100:.1f}%", va="center", fontsize=8.5, color=INK)
        ax2.text(r.cer * 100 + 0.8, i - h / 2, f"{r.cer*100:.1f}%", va="center", fontsize=8, color=INK_SECONDARY)
    ax2.set_xlim(0, dial["wer"].max() * 100 * 1.28)
    p_dial = dial["sig_p_value"].iloc[0]
    style_axis(ax2, f"B. WER & CER per Dialek (p={p_dial:.1e})", xlabel="Error Rate (%)", grid_axis="x")
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")

    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(fig_dir / "02_wer_by_speaker_and_dialect.png", dpi=180)
    plt.close(fig)


def plot_03_oov_and_audio_factors(tables_dir: Path, fig_dir: Path) -> None:
    meta = pd.read_csv(tables_dir / "04_sliced_by_metadata.csv")
    oov = meta[meta["axis"] == "oov_bucket"].copy()
    oov_order = ["0% OOV", "1-15% OOV", "15-30% OOV", ">30% OOV"]
    oov["group"] = pd.Categorical(oov["group"], categories=oov_order, ordered=True)
    oov = oov.sort_values("group")

    ev = meta[meta["axis"] == "audio_event"].sort_values("wer", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    style_figure(fig, "3. Dampak Kata OOV & Kejadian Audio (Noise/Truncated/Unclear) terhadap WER")

    # Left: OOV bucket
    x1 = np.arange(len(oov))
    bars1 = ax1.bar(x1, oov["wer"] * 100, color=[GREEN, BLUE, AMBER, RED], width=0.56)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([f"{r.group}\n(n={int(r.utterances)})" for r in oov.itertuples(index=False)])
    for bar, r in zip(bars1, oov.itertuples(index=False)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f"{r.wer*100:.1f}%",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color=INK,
        )
    ax1.set_ylim(0, oov["wer"].max() * 100 * 1.2)
    p_oov = oov["sig_p_value"].iloc[0]
    style_axis(ax1, f"A. WER berdasarkan Proporsi Kata OOV (p={p_oov:.2e})", ylabel="WER (%)", grid_axis="y")

    # Right: Audio event
    y2 = np.arange(len(ev))
    colors2 = [GREEN if g == "NONE" else ORANGE for g in ev["group"]]
    bars2 = ax2.barh(y2, ev["wer"] * 100, color=colors2, height=0.6)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([f"{r.group} (n={int(r.utterances)})" for r in ev.itertuples(index=False)])
    for bar, r in zip(bars2, ev.itertuples(index=False)):
        ax2.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{r.wer*100:.1f}%",
            va="center",
            fontsize=8.5,
            color=INK,
        )
    ax2.set_xlim(0, ev["wer"].max() * 100 * 1.24)
    p_ev = ev["sig_p_value"].iloc[0]
    style_axis(ax2, f"B. WER berdasarkan Kualitas/Event Audio (p={p_ev:.3f})", xlabel="WER (%)", grid_axis="x")

    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(fig_dir / "03_oov_and_audio_factors.png", dpi=180)
    plt.close(fig)


def plot_04_model_size_tradeoff(tables_dir: Path, fig_dir: Path) -> None:
    ms = pd.read_csv(tables_dir / "02_fold1_model_size_comparison.csv")
    b5 = ms[ms["beam_size"] == 5].copy()
    b1 = ms[ms["beam_size"] == 1].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    style_figure(fig, "4. Perbandingan Ukuran Model pada Fold 1 Test (WER, CER, & Efisiensi)")

    x = np.arange(len(b5))
    w = 0.28
    ax1.bar(x - w, b1["wer"] * 100, width=w, color=SLATE, alpha=0.75, label="WER (beam=1)")
    ax1.bar(x, b5["wer"] * 100, width=w, color=BLUE, label="WER (beam=5)")
    ax1.bar(x + w, b5["cer"] * 100, width=w, color=GREEN, label="CER (beam=5)")
    for i, (w1, w5, c5) in enumerate(zip(b1["wer"] * 100, b5["wer"] * 100, b5["cer"] * 100)):
        ax1.text(i - w, w1 + 0.9, f"{w1:.1f}", ha="center", fontsize=8, color=INK_SECONDARY)
        ax1.text(i, w5 + 0.9, f"{w5:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=INK)
        ax1.text(i + w, c5 + 0.9, f"{c5:.1f}%", ha="center", fontsize=8, color=GREEN)
    ax1.set_xticks(x)
    ax1.set_xticklabels(b5["model"], fontsize=8.5)
    ax1.set_ylim(0, max(b1["wer"].max(), b5["wer"].max()) * 100 * 1.22)
    style_axis(ax1, "A. Akurasi: Base vs Small vs Medium (LoRA)", ylabel="Error Rate (%)", grid_axis="y")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Right: VRAM vs WER scatter (beam=5)
    colors = [AMBER, BLUE, RED]
    for r, col in zip(b5.itertuples(index=False), colors):
        ax2.scatter(
            r.peak_vram_mb,
            r.wer * 100,
            s=max(120, r.runtime_seconds * 0.45),
            color=col,
            alpha=0.88,
            edgecolors=INK,
            linewidths=0.8,
        )
        ax2.annotate(
            f"{r.model}\nWER={r.wer*100:.1f}%, {r.peak_vram_mb:.0f} MB\n({r.runtime_seconds:.0f}s)",
            (r.peak_vram_mb, r.wer * 100),
            textcoords="offset points",
            xytext=(0, -34 if r.wer > 0.42 else 14),
            ha="center",
            fontsize=8,
            color=INK,
        )
    ax2.set_xlim(0, b5["peak_vram_mb"].max() * 1.25)
    ax2.set_ylim(25, b5["wer"].max() * 100 * 1.18)
    style_axis(ax2, "B. Trade-off Akurasi vs Peak VRAM (ukuran titik = runtime)", xlabel="Peak GPU VRAM (MB)", ylabel="Test WER beam=5 (%)", grid_axis="y")
    ax2.grid(axis="x", color=GRID, linewidth=0.8)

    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(fig_dir / "04_model_size_tradeoff_fold1.png", dpi=180)
    plt.close(fig)


def plot_05_predictive_drivers(tables_dir: Path, fig_dir: Path) -> None:
    coef = pd.read_csv(tables_dir / "09_predictive_wer_model.csv").iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    style_figure(fig, "5. Analisis Prediktif: Faktor Penentu WER Ujaran (Standardized Beta & 95% CI)")

    y = np.arange(len(coef))
    for i, r in enumerate(coef.itertuples(index=False)):
        col = (RED if r.beta_std > 0 else GREEN) if r.significant_p05 else MUTED
        ax.plot([r.beta_std_ci95_low, r.beta_std_ci95_high], [i, i], color=col, linewidth=2.2)
        ax.scatter([r.beta_std], [i], color=col, s=55, zorder=3)
        star = "***" if r.p_value < 0.001 else ("**" if r.p_value < 0.01 else ("*" if r.p_value < 0.05 else "ns"))
        ax.text(
            max(r.beta_std_ci95_high, r.beta_std) + 0.02,
            i,
            f"{r.marginal_effect_pp:+.1f} pp ({star})",
            va="center",
            fontsize=8,
            color=INK if r.significant_p05 else MUTED,
        )

    ax.axvline(0, color=INK, linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.label}" for r in coef.itertuples(index=False)])
    xmin = min(-0.25, coef["beta_std_ci95_low"].min() - 0.05)
    xmax = coef["beta_std_ci95_high"].max() + 0.25
    ax.set_xlim(xmin, xmax)
    style_axis(
        ax,
        "Koefisien Regresi Terstandarisasi (+ = menaikkan WER, - = menurunkan WER)",
        xlabel="Standardized Beta (95% Confidence Interval)",
        grid_axis="x",
    )

    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(fig_dir / "05_predictive_wer_drivers.png", dpi=180)
    plt.close(fig)


def plot_06_prescriptive_impact(tables_dir: Path, fig_dir: Path) -> None:
    pres = pd.read_csv(tables_dir / "10_prescriptive_counterfactuals.csv").copy()
    pres["abs_gain"] = pres["estimated_delta_wer_pp"].abs()
    pres = pres.sort_values("abs_gain", ascending=True)

    fig, ax = plt.subplots(figsize=(13.2, 5.4))
    style_figure(fig, "6. Analisis Preskriptif: Estimasi Penurunan WER per Intervensi (pp)")

    y = np.arange(len(pres))
    colors = []
    for p in pres["priority"]:
        if p.startswith("P0"):
            colors.append(GREEN)
        elif p.startswith("P1"):
            colors.append(BLUE)
        elif p.startswith("P2"):
            colors.append(AMBER)
        else:
            colors.append(SLATE)

    bars = ax.barh(y, pres["abs_gain"], color=colors, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels([f"[{r.priority}] {r.intervention}" for r in pres.itertuples(index=False)], fontsize=8.5)
    for bar, r in zip(bars, pres.itertuples(index=False)):
        ax.text(
            bar.get_width() + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"{r.estimated_delta_wer_pp:+.2f} pp ({r.effort})",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=INK,
        )
    ax.set_xlim(0, pres["abs_gain"].max() * 1.55)
    style_axis(
        ax,
        "Prioritas Aksi & Estimasi Reduksi WER (Baseline 5-Fold beam=5)",
        xlabel="Estimasi Penurunan WER (percentage points)",
        grid_axis="x",
    )

    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(fig_dir / "06_prescriptive_impact_waterfall.png", dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot error analysis figures.")
    parser.add_argument("--eval-dir", default="results/evaluation")
    args = parser.parse_args(argv)

    eval_dir = REPO_ROOT / args.eval_dir
    tables_dir = eval_dir / "tables"
    fig_dir = eval_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_01_error_taxonomy(tables_dir, fig_dir)
    plot_02_speaker_and_dialect(tables_dir, fig_dir)
    plot_03_oov_and_audio_factors(tables_dir, fig_dir)
    plot_04_model_size_tradeoff(tables_dir, fig_dir)
    plot_05_predictive_drivers(tables_dir, fig_dir)
    plot_06_prescriptive_impact(tables_dir, fig_dir)

    print(f"Generated 6 figures in {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
