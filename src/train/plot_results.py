#!/usr/bin/env python
"""Create figures from the fine-tuning experiment results."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

# Validated categorical palette (first four slots).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
GROUP_ORDER = ["learning_rate", "epochs", "freeze", "language"]
GROUP_LABELS = {
    "learning_rate": "Learning rate",
    "epochs": "Epoch budget",
    "freeze": "Encoder frozen",
    "language": "Language token",
}
GROUP_COLORS = {
    "learning_rate": "#2a78d6",
    "epochs": "#eb6834",
    "freeze": "#1baf7a",
    "language": "#eda100",
}
LINE_STYLES = ["-", "--", "-."]
MARKERS = ["o", "s", "^"]


def resolve_dir(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def style_axis(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, color=INK_SECONDARY, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8, linestyle="-")
    ax.grid(axis="x", visible=False)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS)


def style_figure(fig: plt.Figure, title: str) -> None:
    fig.patch.set_facecolor(SURFACE)
    fig.suptitle(title, x=0.02, y=0.98, ha="left", color=INK, fontsize=14, fontweight="bold")
    fig.text(
        0.02,
        0.01,
        "Values are also available in results/finetuning/metrics/.",
        color=MUTED,
        fontsize=8,
    )


def load_log(run_dir: str) -> pd.DataFrame | None:
    path = resolve_dir(run_dir) / "log_history.csv"
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None


def order_group_runs(group: str, runs: pd.DataFrame) -> pd.DataFrame:
    if group == "learning_rate" and "learning_rate" in runs:
        return runs.sort_values("learning_rate")
    if group == "epochs" and "num_train_epochs" in runs:
        return runs.sort_values("num_train_epochs")
    return runs.sort_values("run_name")


def plot_metric_by_group(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    out_path: Path,
    title: str,
    ylabel: str,
) -> None:
    groups = [g for g in GROUP_ORDER if g in set(df["experiment_group"].dropna())]
    if not groups:
        return
    ncols = 2
    nrows = int(np.ceil(len(groups) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.0 * nrows), squeeze=False)
    for idx, group in enumerate(groups):
        ax = axes[idx // ncols][idx % ncols]
        group_runs = order_group_runs(group, df[df["experiment_group"] == group])
        color = GROUP_COLORS[group]
        drew = 0
        for line_idx, (_, row) in enumerate(group_runs.iterrows()):
            log = load_log(row["run_dir"])
            if log is None or x_col not in log or y_col not in log:
                continue
            points = log[[x_col, y_col]].dropna()
            if points.empty:
                continue
            ax.plot(
                points[x_col],
                points[y_col],
                color=color,
                linewidth=1.8,
                linestyle=LINE_STYLES[line_idx % len(LINE_STYLES)],
                marker=MARKERS[line_idx % len(MARKERS)],
                markersize=4.5,
                markevery=max(1, len(points) // 8),
                label=row["run_name"],
            )
            drew += 1
        style_axis(ax, GROUP_LABELS[group], "Step", ylabel)
        if drew > 1:
            ax.legend(frameon=False, fontsize=7, labelcolor=INK_SECONDARY, loc="best")
        elif drew == 0:
            ax.text(
                0.5,
                0.5,
                "No data",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=MUTED,
                fontsize=9,
            )
    for idx in range(len(groups), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)
    style_figure(fig, title)
    fig.tight_layout(rect=[0.02, 0.04, 0.98, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_best_val_wer(df: pd.DataFrame, out_path: Path) -> None:
    if df.empty or df["best_val_wer"].isna().all():
        return
    data = df.dropna(subset=["best_val_wer"]).copy()
    data = data.sort_values("best_val_wer", ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(3.5, 0.55 * len(data) + 1.5)))
    colors = [GROUP_COLORS.get(g, "#2a78d6") for g in data["experiment_group"]]
    y = np.arange(len(data))
    ax.barh(y, data["best_val_wer"], color=colors, height=0.58)
    ax.set_yticks(y, data["run_name"])
    ax.invert_yaxis()
    for yi, value in zip(y, data["best_val_wer"]):
        ax.text(
            value + 0.005,
            yi,
            f"{value:.4f}",
            va="center",
            ha="left",
            fontsize=7,
            color=INK_SECONDARY,
        )
    style_axis(ax, "", "WER", "")
    ax.set_xlim(0, max(0.05, float(data["best_val_wer"].max()) * 1.3))
    handles = [
        plt.Line2D([0], [0], color=GROUP_COLORS[g], linewidth=4, label=GROUP_LABELS[g])
        for g in GROUP_ORDER
        if g in set(data["experiment_group"])
    ]
    if handles:
        ax.legend(handles=handles, frameon=False, fontsize=7, loc="upper right")
    style_figure(fig, "Fold 1: best validation WER")
    fig.tight_layout(rect=[0.02, 0.04, 0.98, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_cv(df: pd.DataFrame, out_path: Path) -> None:
    if df.empty or df["test_wer"].isna().all():
        return
    data = df.dropna(subset=["test_wer"]).copy()
    folds = sorted(data["fold"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    metrics = [("wer", "WER"), ("cer", "CER")]
    x = np.arange(len(folds))
    width = 0.34
    for ax, (metric, label) in zip(axes, metrics):
        val = [
            data.loc[data["fold"] == f, f"best_val_{metric}"].mean()
            if not data.loc[data["fold"] == f, f"best_val_{metric}"].empty
            else np.nan
            for f in folds
        ]
        test = [
            data.loc[data["fold"] == f, f"test_{metric}"].mean()
            if not data.loc[data["fold"] == f, f"test_{metric}"].empty
            else np.nan
            for f in folds
        ]
        ax.bar(x - width / 2, val, width, color="#2a78d6", label="Validation")
        ax.bar(x + width / 2, test, width, color="#eb6834", label="Locked test")
        for offset, values in [(-width / 2, val), (width / 2, test)]:
            for xi, value in zip(x + offset, values):
                if np.isfinite(value):
                    ax.text(
                        xi,
                        value + 0.005,
                        f"{value:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        color=INK_SECONDARY,
                    )
        ax.set_xticks(x, [f"Fold {f}" for f in folds])
        style_axis(ax, label, "", label)
        ax.set_ylim(0, max(0.05, np.nanmax(np.r_[val, test]) * 1.22))
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_SECONDARY)
    style_figure(fig, "Cross-validation: folds 2-5")
    fig.tight_layout(rect=[0.02, 0.04, 0.98, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_decoding(df: pd.DataFrame, out_path: Path) -> None:
    if df.empty or "beam_size" not in df:
        return
    data = df[df["split"] == "test"].copy()
    if data.empty:
        return
    folds = sorted(data["fold"].unique())
    x = np.arange(len(folds))
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, (col, label) in zip(axes, [("wer", "WER"), ("cer", "CER")]):
        greedy = [
            data.loc[(data["fold"] == f) & (data["beam_size"] == 1), col].mean()
            for f in folds
        ]
        beam = [
            data.loc[(data["fold"] == f) & (data["beam_size"] == 5), col].mean()
            for f in folds
        ]
        ax.bar(x - width / 2, greedy, width, color="#2a78d6", label="Greedy")
        ax.bar(x + width / 2, beam, width, color="#eb6834", label="Beam-5")
        for offset, values in [(-width / 2, greedy), (width / 2, beam)]:
            for xi, value in zip(x + offset, values):
                if np.isfinite(value):
                    ax.text(
                        xi,
                        value + 0.005,
                        f"{value:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        color=INK_SECONDARY,
                    )
        ax.set_xticks(x, [f"Fold {f}" for f in folds])
        style_axis(ax, label, "", label)
        ax.set_ylim(0, max(0.05, np.nanmax(np.r_[greedy, beam]) * 1.22))
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_SECONDARY)
    style_figure(fig, "Test-set decoding: greedy vs beam-5")
    fig.tight_layout(rect=[0.02, 0.04, 0.98, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", "--results_dir", dest="results_dir",
        default=str(REPO_ROOT / "results" / "finetuning"),
    )
    args = parser.parse_args()
    results_dir = resolve_dir(args.results_dir)
    figures_dir = results_dir / "figures"
    fold1_path = results_dir / "metrics" / "fold1_experiments.csv"
    cv_path = results_dir / "metrics" / "cv_folds.csv"
    decoding_path = results_dir / "metrics" / "decoding_comparison.csv"

    if not fold1_path.exists():
        print(f"No fold-1 summary found: {fold1_path}")
        return 1
    fold1 = pd.read_csv(fold1_path)
    if "run_dir" not in fold1:
        raise ValueError("fold1_experiments.csv must contain a run_dir column")

    plot_metric_by_group(
        fold1,
        "step",
        "loss",
        figures_dir / "fold1_train_loss_by_group.png",
        "Fold 1: training loss",
        "Training loss",
    )
    plot_metric_by_group(
        fold1,
        "step",
        "eval_loss",
        figures_dir / "fold1_val_loss_by_group.png",
        "Fold 1: validation loss",
        "Validation loss",
    )
    plot_metric_by_group(
        fold1,
        "step",
        "eval_wer",
        figures_dir / "fold1_val_wer_by_group.png",
        "Fold 1: validation WER",
        "WER",
    )
    plot_metric_by_group(
        fold1,
        "step",
        "eval_cer",
        figures_dir / "fold1_val_cer_by_group.png",
        "Fold 1: validation CER",
        "CER",
    )
    plot_best_val_wer(fold1, figures_dir / "fold1_best_val_wer.png")

    if cv_path.exists():
        cv = pd.read_csv(cv_path)
        plot_cv(cv, figures_dir / "cv_folds.png")
    if decoding_path.exists():
        decoding = pd.read_csv(decoding_path)
        plot_decoding(decoding, figures_dir / "decoding_comparison.png")

    print(f"Figures written to {figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
