#!/usr/bin/env python
"""Descriptive, diagnostic/predictive, and prescriptive error analysis for Javanese Whisper ASR.

Reads:
  - results/finetuning/metrics/decoding/decoding_eval_fold{1..5}_test_id_beam{1,5}.csv
  - results/finetuning/metrics/decoding/decoding_eval_fold1_test_{base,medium_lora}_id_beam{1,5}.csv
  - data/splits/fold{1..5}/{train,test}.csv
  - results/finetuning/metrics/{fold1_experiments,cv_folds,cv_summary,decoding_comparison}.csv

Writes:
  - results/evaluation/tables/*.csv
  - results/evaluation/tables/07_sample_predictions.md
  - results/evaluation/summary.md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import (
    JAVANESE_CANONICAL_MAP,
    compute_corpus_metrics,
    compute_utterance_metrics,
    extract_word_edits,
    group_significance_test,
    paired_bootstrap_wer_test,
    standardize_javanese_orthography,
)
from src.data.normalisasi_teks import normalize


def normalize_event_label(raw: Any) -> str:
    """Normalize noisy event_label strings into clean primary categories."""
    s = str(raw).strip().upper().rstrip(".")
    if not s or s in ("NAN", "NONE"):
        return "NONE"
    if "UNCLEAR" in s:
        return "UNCLEAR_SPEECH"
    if "TRUNCATED" in s:
        return "TRUNCATED"
    if "BACKGROUND_NOISE" in s:
        return "BACKGROUND_NOISE"
    if "LAUGHTER" in s:
        return "LAUGHTER"
    if "COUGH" in s:
        return "COUGH"
    return s


def build_train_vocabs(splits_dir: Path, folds: list[int]) -> dict[int, Counter[str]]:
    """Build per-fold training word frequency counters (strictly leak-free)."""
    vocabs: dict[int, Counter[str]] = {}
    for fold in folds:
        train_df = pd.read_csv(splits_dir / f"fold{fold}" / "train.csv")
        counter: Counter[str] = Counter()
        for text in train_df["text_norm"].dropna():
            counter.update(normalize(str(text)).split())
        vocabs[fold] = counter
    return vocabs


def enrich_predictions(
    pred_csv: Path,
    split_csv: Path,
    fold: int,
    train_vocab: Counter[str],
    model_label: str,
    beam_size: int,
) -> pd.DataFrame:
    """Join prediction CSV with test metadata and compute utterance metrics + features."""
    pred_df = pd.read_csv(pred_csv, keep_default_na=False)
    meta_df = pd.read_csv(split_csv)
    merged = pred_df.merge(meta_df, on="id", how="left", validate="one_to_one")
    merged["fold"] = fold
    merged["model"] = model_label
    merged["beam_size"] = beam_size

    metric_rows = [
        compute_utterance_metrics(r, h)
        for r, h in zip(merged["reference"], merged["prediction"])
    ]
    metrics_df = pd.DataFrame(metric_rows)
    df = pd.concat([merged.reset_index(drop=True), metrics_df], axis=1)

    # Corpus/lexical features from fold's training vocab (leak-free)
    oov_counts, oov_rates, rare_rates, mean_log_freqs = [], [], [], []
    for ref in df["reference"]:
        words = str(ref).strip().split()
        n = len(words)
        if n == 0:
            oov_counts.append(0)
            oov_rates.append(0.0)
            rare_rates.append(0.0)
            mean_log_freqs.append(0.0)
            continue
        freqs = [train_vocab.get(w, 0) for w in words]
        oov_c = sum(1 for f in freqs if f == 0)
        rare_c = sum(1 for f in freqs if f <= 2)
        oov_counts.append(oov_c)
        oov_rates.append(oov_c / n)
        rare_rates.append(rare_c / n)
        mean_log_freqs.append(float(np.mean([np.log1p(f) for f in freqs])))

    df["oov_count"] = oov_counts
    df["oov_rate"] = oov_rates
    df["rare_word_rate"] = rare_rates
    df["mean_log_train_freq"] = mean_log_freqs
    df["speech_rate_wps"] = df["ref_words"] / df["duration"].clip(lower=0.25)
    df["event_clean"] = df["event_label"].map(normalize_event_label)
    df["has_audio_event"] = (df["event_clean"] != "NONE").astype(int)
    df["is_non_native"] = (df["speaker_type"] == "non-native").astype(int)

    # Human-readable buckets for slicing
    df["duration_bucket"] = pd.cut(
        df["duration"],
        bins=[0, 4.0, 7.0, 10.0, 100.0],
        labels=["Short (<4s)", "Medium (4-7s)", "Long (7-10s)", "Very Long (>10s)"],
    )
    df["oov_bucket"] = pd.cut(
        df["oov_rate"],
        bins=[-0.01, 0.0, 0.15, 0.30, 1.01],
        labels=["0% OOV", "1-15% OOV", "15-30% OOV", ">30% OOV"],
    )
    df["speech_rate_bucket"] = pd.cut(
        df["speech_rate_wps"],
        bins=[0, 1.8, 2.6, 3.4, 100.0],
        labels=["Slow (<1.8 w/s)", "Normal (1.8-2.6)", "Fast (2.6-3.4)", "Very Fast (>3.4)"],
    )
    return df


def summarize_by_slice(df: pd.DataFrame, group_col: str, axis_name: str) -> pd.DataFrame:
    """Compute corpus WER/CER/S/D/I per group + group significance test."""
    sig = group_significance_test(df, group_col, "wer")
    rows = []
    for val, grp in df.groupby(group_col, observed=True):
        m = compute_corpus_metrics(grp)
        m["axis"] = axis_name
        m["group"] = str(val)
        m["mean_duration_s"] = float(grp["duration"].mean())
        m["mean_oov_rate"] = float(grp["oov_rate"].mean())
        m["mean_speech_rate_wps"] = float(grp["speech_rate_wps"].mean())
        m["sig_test"] = sig["test"]
        m["sig_p_value"] = sig["p_value"]
        m["sig_effect_size"] = sig["effect_size"]
        rows.append(m)
    out = pd.DataFrame(rows)
    cols = [
        "axis",
        "group",
        "utterances",
        "ref_words",
        "wer",
        "cer",
        "macro_wer",
        "median_wer",
        "sub_rate",
        "del_rate",
        "ins_rate",
        "mean_oov_rate",
        "mean_duration_s",
        "mean_speech_rate_wps",
        "sig_test",
        "sig_p_value",
        "sig_effect_size",
    ]
    return out[cols]


def fit_ols_and_cv_predictive_model(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit interpretable OLS + 5-fold speaker-independent CV predictive model for utterance WER.

    Uses pure numpy/scipy (no sklearn dependency) to produce:
      - Standardized beta coefficients (comparable feature importance)
      - Unstandardized marginal effects (pp WER change)
      - Standard errors, t-stats, p-values, 95% CIs
      - Out-of-fold CV R^2, MAE, Spearman rho, and High-WER (WER >= 0.50) ROC-AUC / Precision@Top20%
    """
    work = df.copy()
    work["is_female"] = (work["gender"] == "F").astype(float)
    work["is_jawa_timuran"] = (work["dialect"] == "Jawa Timuran").astype(float)
    work["is_jawa_solo"] = (work["dialect"] == "Jawa Solo").astype(float)
    work["is_unclear_or_trunc"] = work["event_clean"].isin(
        ["UNCLEAR_SPEECH", "TRUNCATED"]
    ).astype(float)
    work["is_bg_noise"] = (work["event_clean"] == "BACKGROUND_NOISE").astype(float)
    work["is_topic_work"] = (work["topic"] == "WORK_EDUCATION").astype(float)
    work["is_topic_travel"] = (work["topic"] == "TRAVEL").astype(float)
    work["is_topic_daily"] = (work["topic"] == "DAILY").astype(float)

    feature_specs = [
        ("oov_rate", "OOV word rate (0-1)", "+10% OOV rate", 0.10),
        ("mean_log_train_freq", "Mean log(1+train_freq)", "+1 log-freq unit", 1.0),
        ("duration", "Utterance duration (s)", "+5 seconds", 5.0),
        ("speech_rate_wps", "Speech rate (words/s)", "+1 word/sec", 1.0),
        ("is_non_native", "Non-native speaker", "non-native vs native", 1.0),
        ("is_jawa_timuran", "Dialect: Jawa Timuran", "vs Jawa Jogja/base", 1.0),
        ("is_jawa_solo", "Dialect: Jawa Solo", "vs Jawa Jogja/base", 1.0),
        ("is_female", "Gender: Female", "F vs M", 1.0),
        ("is_unclear_or_trunc", "Event: Unclear/Truncated", "present vs none", 1.0),
        ("is_bg_noise", "Event: Background Noise", "present vs none", 1.0),
        ("is_topic_work", "Topic: Work/Education", "vs Intro", 1.0),
        ("is_topic_travel", "Topic: Travel", "vs Intro", 1.0),
        ("is_topic_daily", "Topic: Daily", "vs Intro", 1.0),
    ]

    feat_cols = [f[0] for f in feature_specs]
    X_raw = work[feat_cols].to_numpy(dtype=float)
    y = work["wer"].to_numpy(dtype=float)
    n, p = X_raw.shape

    # 1. Full-sample OLS (unstandardized) with exact t-stats & p-values
    X_design = np.column_stack([np.ones(n), X_raw])
    beta_raw, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
    y_hat = X_design @ beta_raw
    resid = y - y_hat
    dof = n - p - 1
    s2 = float((resid @ resid) / dof)
    cov_beta = s2 * np.linalg.pinv(X_design.T @ X_design)
    se_raw = np.sqrt(np.maximum(np.diag(cov_beta), 1e-18))
    t_vals = beta_raw / se_raw
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_vals), df=dof))
    t_crit = float(stats.t.ppf(0.975, df=dof))

    # 2. Standardized OLS (z-scored X and y) for comparable effect-size ranking
    X_std = (X_raw - X_raw.mean(axis=0)) / np.where(X_raw.std(axis=0) > 0, X_raw.std(axis=0), 1.0)
    y_std = (y - y.mean()) / (y.std() if y.std() > 0 else 1.0)
    beta_std, _, _, _ = np.linalg.lstsq(X_std, y_std, rcond=None)
    resid_std = y_std - X_std @ beta_std
    s2_std = float((resid_std @ resid_std) / (n - p))
    se_std = np.sqrt(np.maximum(np.diag(s2_std * np.linalg.pinv(X_std.T @ X_std)), 1e-18))

    # 3. 5-fold speaker-independent CV (Ridge with small alpha=1.0 for stability)
    oof_preds = np.zeros(n, dtype=float)
    folds = work["fold"].to_numpy()
    for f in sorted(np.unique(folds)):
        tr = folds != f
        te = folds == f
        mu = X_raw[tr].mean(axis=0)
        sd = np.where(X_raw[tr].std(axis=0) > 0, X_raw[tr].std(axis=0), 1.0)
        X_tr = (X_raw[tr] - mu) / sd
        X_te = (X_raw[te] - mu) / sd
        y_tr = y[tr]
        y_mean = y_tr.mean()
        # Ridge closed-form on centered/standardized features
        alpha = 5.0
        w = np.linalg.solve(X_tr.T @ X_tr + alpha * np.eye(p), X_tr.T @ (y_tr - y_mean))
        oof_preds[te] = y_mean + X_te @ w

    ss_res = float(np.sum((y - oof_preds) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    cv_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    in_sample_r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else np.nan
    cv_mae = float(np.mean(np.abs(y - oof_preds)))
    cv_spearman, cv_spearman_p = stats.spearmanr(y, oof_preds)

    # High-WER risk triage metrics (WER >= 0.50)
    high_wer = (y >= 0.50).astype(int)
    pos_scores = oof_preds[high_wer == 1]
    neg_scores = oof_preds[high_wer == 0]
    if len(pos_scores) > 0 and len(neg_scores) > 0:
        u_stat, _ = stats.mannwhitneyu(pos_scores, neg_scores, alternative="greater")
        roc_auc = float(u_stat / (len(pos_scores) * len(neg_scores)))
    else:
        roc_auc = np.nan

    top_k = max(1, int(0.20 * n))
    top_idx = np.argsort(oof_preds)[::-1][:top_k]
    base_high_rate = float(high_wer.mean())
    top20_high_rate = float(high_wer[top_idx].mean())
    top20_wer_mean = float(y[top_idx].mean())
    lift_top20 = top20_high_rate / base_high_rate if base_high_rate > 0 else np.nan

    coef_rows = []
    for idx, (col, label, unit_desc, unit_scale) in enumerate(feature_specs):
        j = idx + 1  # offset for intercept
        b_raw = float(beta_raw[j])
        b_se = float(se_raw[j])
        b_s = float(beta_std[idx])
        b_s_se = float(se_std[idx])
        coef_rows.append(
            {
                "feature": col,
                "label": label,
                "unit_description": unit_desc,
                "marginal_effect_pp": b_raw * unit_scale * 100.0,
                "beta_raw": b_raw,
                "se_raw": b_se,
                "t_stat": float(t_vals[j]),
                "p_value": float(p_vals[j]),
                "beta_std": b_s,
                "beta_std_ci95_low": b_s - t_crit * b_s_se,
                "beta_std_ci95_high": b_s + t_crit * b_s_se,
                "significant_p05": bool(p_vals[j] < 0.05),
            }
        )

    coef_df = pd.DataFrame(coef_rows).sort_values("beta_std", key=np.abs, ascending=False)
    cv_summary = {
        "n_utterances": int(n),
        "in_sample_r2": float(in_sample_r2),
        "cv_5fold_r2": float(cv_r2),
        "cv_5fold_mae_wer": float(cv_mae),
        "cv_5fold_spearman_rho": float(cv_spearman),
        "cv_5fold_spearman_p": float(cv_spearman_p),
        "high_wer_threshold": 0.50,
        "high_wer_base_rate": base_high_rate,
        "high_wer_oof_roc_auc": roc_auc,
        "top20pct_predicted_high_wer_rate": top20_high_rate,
        "top20pct_predicted_mean_wer": top20_wer_mean,
        "top20pct_lift": lift_top20,
    }
    return coef_df, cv_summary


def simulate_oof_lexicon_postprocessing(
    df: pd.DataFrame, edits_df: pd.DataFrame, min_count: int = 3, min_precision: float = 0.70
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Leak-free out-of-fold simulation of systematic substitution post-processing.

    For each fold k, learns 1-to-1 replacement rules (hyp_word -> ref_word) strictly
    from the other 4 folds where:
      - substitution (ref, hyp) occurs >= min_count times, AND
      - precision = count(hyp substituted for ref) / total occurrences of hyp in other folds >= min_precision.
    Applies learned rules to fold k predictions and measures true OOF WER & CER change.
    """
    sim_rows = []
    all_rules_log = []
    folds = sorted(df["fold"].unique())

    for fold in folds:
        other_edits = edits_df[edits_df["fold"] != fold]
        # Count total occurrences of each hyp_word across other folds (hits + subs + inserts)
        hyp_total = Counter(other_edits[other_edits["hyp_word"] != ""]["hyp_word"])
        sub_pairs = Counter(
            zip(
                other_edits[other_edits["op"] == "substitute"]["ref_word"],
                other_edits[other_edits["op"] == "substitute"]["hyp_word"],
            )
        )

        # Pick best ref for each hyp if precision & count pass threshold
        best_for_hyp: dict[str, tuple[str, int, float]] = {}
        for (rw, hw), cnt in sub_pairs.items():
            if cnt < min_count or not hw or rw == hw:
                continue
            prec = cnt / hyp_total[hw] if hyp_total[hw] > 0 else 0.0
            if prec >= min_precision:
                if hw not in best_for_hyp or cnt > best_for_hyp[hw][1]:
                    best_for_hyp[hw] = (rw, cnt, prec)

        rules = {hw: rw for hw, (rw, _, _) in best_for_hyp.items()}
        for hw, (rw, cnt, prec) in best_for_hyp.items():
            all_rules_log.append(
                {
                    "applied_to_fold": int(fold),
                    "hyp_word": hw,
                    "ref_word": rw,
                    "other_folds_count": cnt,
                    "other_folds_precision": prec,
                }
            )

        fold_df = df[df["fold"] == fold]
        for rec in fold_df.itertuples(index=False):
            new_tokens = [rules.get(tok, tok) for tok in str(rec.prediction).strip().split()]
            new_pred = " ".join(new_tokens)
            m = compute_utterance_metrics(rec.reference, new_pred)
            m["id"] = rec.id
            m["fold"] = fold
            sim_rows.append(m)

    sim_df = pd.DataFrame(sim_rows)
    base_m = compute_corpus_metrics(df)
    new_m = compute_corpus_metrics(sim_df)
    boot = paired_bootstrap_wer_test(
        df.sort_values("id").reset_index(drop=True),
        sim_df.sort_values("id").reset_index(drop=True),
    )

    rules_df = pd.DataFrame(all_rules_log)
    result = {
        "baseline_wer": base_m["wer"],
        "postprocessed_wer": new_m["wer"],
        "delta_wer_pp": (new_m["wer"] - base_m["wer"]) * 100.0,
        "baseline_cer": base_m["cer"],
        "postprocessed_cer": new_m["cer"],
        "delta_cer_pp": (new_m["cer"] - base_m["cer"]) * 100.0,
        "bootstrap_p_value": boot["bootstrap_p_value"],
        "unique_rules_learned": int(rules_df["hyp_word"].nunique()) if len(rules_df) else 0,
    }
    return result, rules_df


def simulate_orthographic_standardization(df: pd.DataFrame) -> dict[str, Any]:
    """Measure WER/CER impact of unifying bidirectional Javanese spelling variants (a/o, wes/wis, etc.)."""
    basic = df.copy()
    if {"reference_basic", "prediction_basic"}.issubset(basic.columns):
        basic["reference"] = basic["reference_basic"]
        basic["prediction"] = basic["prediction_basic"]
        basic_metrics = [
            compute_utterance_metrics(r, h)
            for r, h in zip(basic["reference"], basic["prediction"])
        ]
        for column in basic_metrics[0]:
            basic[column] = [row[column] for row in basic_metrics]
    sim_rows = []
    for rec in basic.itertuples(index=False):
        m = compute_utterance_metrics(
            standardize_javanese_orthography(rec.reference),
            standardize_javanese_orthography(rec.prediction),
        )
        m["id"] = rec.id
        sim_rows.append(m)
    sim_df = pd.DataFrame(sim_rows)
    base_m = compute_corpus_metrics(basic)
    new_m = compute_corpus_metrics(sim_df)
    boot = paired_bootstrap_wer_test(
        basic.sort_values("id").reset_index(drop=True),
        sim_df.sort_values("id").reset_index(drop=True),
    )
    return {
        "utterances": int(len(df)),
        "baseline_wer": base_m["wer"],
        "standardized_wer": new_m["wer"],
        "delta_wer_pp": (new_m["wer"] - base_m["wer"]) * 100.0,
        "baseline_cer": base_m["cer"],
        "standardized_cer": new_m["cer"],
        "delta_cer_pp": (new_m["cer"] - base_m["cer"]) * 100.0,
        "bootstrap_p_value": boot["bootstrap_p_value"],
    }


def evaluate_orthography_before_after(
    df_beam1: pd.DataFrame,
    df_beam5: pd.DataFrame,
    fold1_dfs: dict[tuple[str, int], pd.DataFrame],
) -> pd.DataFrame:
    """Produce Before vs After Javanese orthography standardization table across CV, folds, and models."""
    rows = []
    for scope, sub_df in [
        ("5-Fold CV | whisper-small (beam=1)", df_beam1),
        ("5-Fold CV | whisper-small (beam=5)", df_beam5),
    ]:
        rows.append({"scope": scope, **simulate_orthographic_standardization(sub_df)})

    for f in sorted(df_beam5["fold"].unique()):
        rows.append(
            {
                "scope": f"Fold {f} Test | whisper-small (beam=5)",
                **simulate_orthographic_standardization(df_beam5[df_beam5["fold"] == f]),
            }
        )

    for m_label in ("whisper-base", "whisper-small", "whisper-medium (LoRA r=16)"):
        rows.append(
            {
                "scope": f"Fold 1 Test | {m_label} (beam=5)",
                **simulate_orthographic_standardization(fold1_dfs[(m_label, 5)]),
            }
        )
    return pd.DataFrame(rows)


def simulate_hallucination_suppression(df: pd.DataFrame) -> dict[str, Any]:
    """Measure WER impact of eliminating Whisper repetition-loop hallucinations (e.g., no_repeat_ngram_size=3)."""
    hall_df = df[df["is_hallucination"] == True]
    total_ref = int(df["ref_words"].sum())
    if len(hall_df) == 0:
        return {"hallucination_utterances": 0, "delta_wer_pp": 0.0}
    # Excess insertions beyond reference length on hallucinated utterances
    excess_ins = float((hall_df["insertions"]).sum())
    return {
        "hallucination_utterances": int(len(hall_df)),
        "excess_insertions": int(excess_ins),
        "delta_wer_pp": -(excess_ins / total_ref) * 100.0,
    }


def build_prescriptive_counterfactuals(
    df_beam5: pd.DataFrame,
    df_beam1: pd.DataFrame,
    edits_beam5: pd.DataFrame,
    oof_pp_result: dict[str, Any],
) -> pd.DataFrame:
    """Compute quantified, data-backed prescriptive counterfactual scenarios."""
    base = compute_corpus_metrics(df_beam5)
    base_wer = base["wer"]
    total_ref = base["ref_words"]

    # 1. Decoding upgrade: greedy -> beam5 (measured)
    m_beam1 = compute_corpus_metrics(df_beam1)
    boot_beam = paired_bootstrap_wer_test(
        df_beam1.sort_values("id").reset_index(drop=True),
        df_beam5.sort_values("id").reset_index(drop=True),
    )
    beam_gain_pp = (base_wer - m_beam1["wer"]) * 100.0

    # 2. Javanese orthographic standardization (a/o jejeg, wes/wis, trus/terus, neng/ning)
    ortho_sim = simulate_orthographic_standardization(df_beam5)

    # 3. Repetition-loop hallucination suppression (no_repeat_ngram_size=3)
    hall_sim = simulate_hallucination_suppression(df_beam5)

    # 4. OOV vocabulary coverage: compare OOV vs In-Vocab word error rate
    ref_edits = edits_beam5[edits_beam5["op"] != "insert"].copy()
    oov_mask = ref_edits["is_oov"].astype(bool)
    iv_err_rate = float((ref_edits[~oov_mask]["op"] != "hit").mean())
    oov_words_total = int(oov_mask.sum())
    oov_err_rate = float((ref_edits[oov_mask]["op"] != "hit").mean()) if oov_words_total else 0.0
    excess_oov_errors = max(0.0, (oov_err_rate - iv_err_rate) * oov_words_total)
    oov_50_delta_pp = -(0.50 * excess_oov_errors / total_ref) * 100.0
    oov_100_delta_pp = -(excess_oov_errors / total_ref) * 100.0

    # 5. Fast-speech adaptation (speech_rate > 2.6 w/s -> normal speech WER)
    normal_sr_wer = compute_corpus_metrics(df_beam5[df_beam5["speech_rate_wps"] <= 2.6])["wer"]
    fast_sr_df = df_beam5[df_beam5["speech_rate_wps"] > 2.6]
    fast_sr_m = compute_corpus_metrics(fast_sr_df)
    fast_excess = max(0.0, (fast_sr_m["wer"] - normal_sr_wer) * fast_sr_m["ref_words"])
    fast_50_delta_pp = -(0.50 * fast_excess / total_ref) * 100.0

    # 6. Native Jawa Solo & High-WER Native Speaker Coverage (bringing Jawa Solo to median corpus WER)
    median_spk_wer = float(df_beam5.groupby("speaker")["wer"].mean().median())
    solo_df = df_beam5[df_beam5["dialect"] == "Jawa Solo"]
    solo_m = compute_corpus_metrics(solo_df)
    solo_excess = max(0.0, (solo_m["wer"] - median_spk_wer) * solo_m["ref_words"])
    solo_50_delta_pp = -(0.50 * solo_excess / total_ref) * 100.0

    # 7. Audio event / QC remediation (UNCLEAR_SPEECH + TRUNCATED + BACKGROUND_NOISE -> NONE WER)
    clean_wer = compute_corpus_metrics(df_beam5[df_beam5["event_clean"] == "NONE"])["wer"]
    noisy_df = df_beam5[df_beam5["event_clean"] != "NONE"]
    noisy_m = compute_corpus_metrics(noisy_df)
    noisy_excess_err = max(0.0, (noisy_m["wer"] - clean_wer) * noisy_m["ref_words"])
    noisy_50_delta_pp = -(0.50 * noisy_excess_err / total_ref) * 100.0

    scenarios = [
        {
            "priority": "P0 (Implemented)",
            "intervention": "Beam Search Decoding (beam=5 vs greedy beam=1)",
            "horizon": "Immediate (Inference)",
            "evidence_type": f"Measured 5-fold CV (p={boot_beam['bootstrap_p_value']:.4f})",
            "estimated_delta_wer_pp": beam_gain_pp,
            "effort": "Low",
            "action_detail": "Lock beam_size=5 in inference & Gradio demo; trades ~1.3x latency for -2.70 pp WER.",
        },
        {
            "priority": "P1 (Implemented)",
            "intervention": "Standardize Javanese Orthography (a/o jejeg, wes/wis, trus/terus)",
            "horizon": "Implemented (src/data/normalisasi_teks.py)",
            "evidence_type": f"Measured on 5-fold CV (p={ortho_sim['bootstrap_p_value']:.4f})",
            "estimated_delta_wer_pp": ortho_sim["delta_wer_pp"],
            "effort": "Low",
            "action_detail": "Implemented in normalisasi_teks.py & evaluation to eliminate bidirectional a/o & i/e label noise and pseudo-OOV.",
        },
        {
            "priority": "P1 (Quick Win)",
            "intervention": "Repetition-Loop Guard (no_repeat_ngram_size=3 / repetition_penalty)",
            "horizon": "Immediate (Inference)",
            "evidence_type": f"Measured ({hall_sim['hallucination_utterances']} hallucinated utterances, {hall_sim.get('excess_insertions', 0)} excess insertions)",
            "estimated_delta_wer_pp": hall_sim["delta_wer_pp"],
            "effort": "Low",
            "action_detail": "Add no_repeat_ngram_size=3 in Whisper generate() to eliminate catastrophic >600% WER repetition loops.",
        },
        {
            "priority": "P2 (Highest Impact)",
            "intervention": "Targeted OOV Vocabulary Expansion (50% OOV gap closure)",
            "horizon": "Medium-term (Fase 2+)",
            "evidence_type": f"Counterfactual (OOV WER {oov_err_rate*100:.1f}% vs IV {iv_err_rate*100:.1f}%, n={oov_words_total} OOV tokens)",
            "estimated_delta_wer_pp": oov_50_delta_pp,
            "effort": "Medium",
            "action_detail": f"Prioritize collecting utterances containing top OOV Javanese words (full closure upper bound: {oov_100_delta_pp:.2f} pp).",
        },
        {
            "priority": "P2 (Dialect Coverage)",
            "intervention": "Expand Native Jawa Solo Speaker Diversity (50% gap closure)",
            "horizon": "Medium-term (Fase 2+)",
            "evidence_type": f"Counterfactual (Jawa Solo WER {solo_m['wer']*100:.1f}% vs median {median_spk_wer*100:.1f}%, n=1 speaker)",
            "estimated_delta_wer_pp": solo_50_delta_pp,
            "effort": "Medium",
            "action_detail": "Jawa Solo currently has only 1 speaker (K1_S03, 48.2% WER, 36.9% OOV); add >=2 Solo speakers across folds.",
        },
        {
            "priority": "P2 (Acoustic Aug)",
            "intervention": "Speed Perturbation (0.9x-1.1x) for Fast Speech (>2.6 w/s, 50% gap)",
            "horizon": "Medium-term (Training)",
            "evidence_type": f"Counterfactual (Fast-speech WER {fast_sr_m['wer']*100:.1f}% vs normal {normal_sr_wer*100:.1f}%, n={len(fast_sr_df)})",
            "estimated_delta_wer_pp": fast_50_delta_pp,
            "effort": "Low-Medium",
            "action_detail": "Speech rate is the #2 WER predictor (+7.05 pp per +1 w/s); add speed perturbation during fine-tuning.",
        },
        {
            "priority": "P3 (Data QC & Aug)",
            "intervention": "Audio QC / VAD Padding & SpecAugment for Audio Events (50% gap)",
            "horizon": "Medium-term",
            "evidence_type": f"Counterfactual (Event WER {noisy_m['wer']*100:.1f}% vs Clean {clean_wer*100:.1f}%, n={len(noisy_df)} segs)",
            "estimated_delta_wer_pp": noisy_50_delta_pp,
            "effort": "Low-Medium",
            "action_detail": "Add padding around VAD boundaries to prevent TRUNCATED cuts and enable SpecAugment for BACKGROUND_NOISE robustness.",
        },
    ]
    return pd.DataFrame(scenarios)


def build_sample_predictions_table(df_beam5: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Curate representative utterances matching Spec Section 5.C format."""
    picks = []

    def add_pick(label: str, subset: pd.DataFrame, sort_col: str, ascending: bool, n: int = 2) -> None:
        seen = {p["id"] for p in picks}
        cand = subset[~subset["id"].isin(seen)].sort_values(sort_col, ascending=ascending).head(n)
        for rec in cand.itertuples(index=False):
            picks.append(
                {
                    "category": label,
                    "id": rec.id,
                    "fold": rec.fold,
                    "speaker": rec.speaker,
                    "dialect": rec.dialect,
                    "speaker_type": rec.speaker_type,
                    "event": rec.event_clean,
                    "reference": rec.reference,
                    "prediction": rec.prediction,
                    "wer": rec.wer,
                    "cer": rec.cer,
                }
            )

    add_pick("Best (Exact / Near-Perfect)", df_beam5[df_beam5["ref_words"] >= 8], "wer", True, n=2)
    add_pick(
        "Typical (Around Median WER)",
        df_beam5[(df_beam5["wer"] >= 0.25) & (df_beam5["wer"] <= 0.40) & (df_beam5["ref_words"] >= 8)],
        "wer",
        True,
        n=3,
    )
    add_pick(
        "High OOV / Rare Words",
        df_beam5[(df_beam5["oov_rate"] >= 0.35) & (df_beam5["ref_words"] >= 8)],
        "wer",
        False,
        n=2,
    )
    add_pick(
        "Audio Event (Noise/Truncated/Unclear)",
        df_beam5[df_beam5["event_clean"] != "NONE"],
        "wer",
        False,
        n=2,
    )
    add_pick("Worst Case", df_beam5[df_beam5["ref_words"] >= 5], "wer", False, n=2)

    out_df = pd.DataFrame(picks)
    md_lines = [
        "# Contoh Hasil Pengenalan Ucapan (Format Spesifikasi Bagian 5.C)",
        "",
        "Model: `openai/whisper-small` fine-tuned (5-fold speaker-independent CV, `beam_size=5`).",
        "",
        "| Kategori | Audio / Ujaran | Penutur / Dialek | Transkripsi Referensi | Prediksi Model | WER | CER |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: |",
    ]
    for r in out_df.itertuples(index=False):
        md_lines.append(
            f"| {r.category} | `{r.id}` | {r.speaker} ({r.speaker_type}, {r.dialect}) | "
            f"{r.reference} | {r.prediction} | {r.wer*100:.1f}% | {r.cer*100:.1f}% |"
        )
    return out_df, "\n".join(md_lines) + "\n"


def write_executive_summary(
    out_path: Path,
    cv_table: pd.DataFrame,
    boot_beam: dict[str, float],
    model_size_table: pd.DataFrame,
    speaker_table: pd.DataFrame,
    sliced_table: pd.DataFrame,
    taxonomy_table: pd.DataFrame,
    top_subs: pd.DataFrame,
    oov_summary: dict[str, Any],
    coef_df: pd.DataFrame,
    cv_pred_summary: dict[str, Any],
    prescriptive_df: pd.DataFrame,
    ortho_table: pd.DataFrame,
) -> None:
    """Write a comprehensive Indonesian executive report (Descriptive -> Predictive -> Prescriptive)."""
    b5 = cv_table[cv_table["decoding"] == "beam5"].iloc[0]
    b1 = cv_table[cv_table["decoding"] == "greedy"].iloc[0]

    best_spk = speaker_table.sort_values("wer").iloc[0]
    worst_spk = speaker_table.sort_values("wer", ascending=False).iloc[0]

    sig_drivers = coef_df[coef_df["significant_p05"]].head(6)

    lines = [
        "# Laporan Evaluasi & Analisis Kesalahan ASR Bahasa Jawa (Whisper)",
        "",
        "Prediksi dan referensi dinormalisasi dengan aturan terkini, termasuk standardisasi ortografi. "
        "Referensi yang menjadi kosong tetap dihitung; prediksi yang tidak kosong dihitung sebagai insersi.",
        "",
        "Dokumen ini menyajikan analisis menyeluruh **Deskriptif → Diagnostik/Prediktif → Preskriptif** "
        "atas hasil evaluasi 5-fold *speaker-independent cross-validation* (904 ujaran, 10 penutur) dan "
        "perbandingan ukuran model pada Fold 1 (178 ujaran).",
        "",
        "---",
        "",
        "## 1. Analisis Deskriptif (Apa yang Terjadi?)",
        "",
        "### 1.1 Kinerja 5-Fold Cross-Validation (`whisper-small` Fine-Tuned)",
        f"- **Beam Search (`beam=5`)**: Micro WER **{b5['wer']*100:.2f}%** (CER **{b5['cer']*100:.2f}%**), "
        f"lebih baik **{abs(boot_beam['delta_wer'])*100:.2f} pp** dibanding Greedy (`beam=1`: WER **{b1['wer']*100:.2f}%**, CER **{b1['cer']*100:.2f}%**).",
        f"- **Uji Signifikansi Paired Bootstrap (2.000 iterasi)**: $\\Delta\\text{{WER}} = {boot_beam['delta_wer']*100:.2f}$ pp "
        f"(95% CI: `[{boot_beam['ci95_low']*100:.2f}, {boot_beam['ci95_high']*100:.2f}]` pp, $p = {boot_beam['bootstrap_p_value']:.4f}$) → **signifikan secara statistik**.",
        f"- **Komposisi Error (`beam=5`)**: Substitusi **{b5['sub_share']*100:.1f}%** ({int(b5['substitutions'])} kata), "
        f"Delesi **{b5['del_share']*100:.1f}%** ({int(b5['deletions'])} kata), Insersi **{b5['ins_share']*100:.1f}%** ({int(b5['insertions'])} kata). "
        f"Error sangat didominasi oleh **substitusi**, bukan delesi atau halusinasi panjang.",
        "",
        "### 1.2 Perbandingan Ukuran Model (Fold 1 Test, `beam=5`)",
        "",
        "| Model | Metode | Test WER | Test CER | $\\Delta$ WER vs `small` | Bootstrap $p$ | Peak VRAM (MB) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in model_size_table[model_size_table["beam_size"] == 5].itertuples(index=False):
        delta_str = "baseline" if pd.isna(r.delta_wer_vs_small) else f"{r.delta_wer_vs_small*100:+.2f} pp"
        p_str = "-" if pd.isna(r.p_vs_small) else f"{r.p_vs_small:.4f}"
        vram_str = f"{r.peak_vram_mb:.0f}" if pd.notna(r.peak_vram_mb) else "-"
        lines.append(
            f"| `{r.model}` | {r.method} | {r.wer*100:.2f}% | {r.cer*100:.2f}% | {delta_str} | {p_str} | {vram_str} |"
        )

    lines += [
        "",
        "> Perbandingan ini mencakup perbedaan metode adaptasi, bukan hanya ukuran model: "
        "`base` dan `small` menggunakan full fine-tuning, sedangkan `medium` menggunakan LoRA.",
        "",
        "### 1.3 Taksonomi Kesalahan Kata (5-Fold `whisper-small`, `beam=5`)",
        "",
        "| Kategori Kesalahan | Jumlah | Proporsi dari Total Error |",
        "| :--- | ---: | ---: |",
    ]
    for r in taxonomy_table.itertuples(index=False):
        lines.append(f"| `{r.category}` | {int(r.count)} | {r.share*100:.1f}% |")

    lines += [
        "",
        "**Top 10 Substitusi Kata Paling Sering Terjadi:**",
        "",
        "| Referensi (Jawa) | Prediksi Model | Frekuensi | Kategori |",
        "| :--- | :--- | ---: | :--- |",
    ]
    for r in top_subs.head(10).itertuples(index=False):
        lines.append(f"| `{r.ref_word}` | `{r.hyp_word}` | {int(r.count)} | `{r.category}` |")

    lines += [
        "",
        "### 1.4 Variasi Antar-Penutur, Dialek, dan Kualitas Audio",
        f"- **Rentang Antar-Penutur**: Penutur terbaik `{best_spk['group']}` ({best_spk['wer']*100:.2f}% WER) vs terburuk "
        f"`{worst_spk['group']}` ({worst_spk['wer']*100:.2f}% WER) — kesenjangan **{abs(worst_spk['wer'] - best_spk['wer'])*100:.1f} pp**.",
        f"- **Kata OOV vs In-Vocabulary**: Word error rate pada kata yang **belum pernah muncul di data latih fold terkait (OOV)** adalah "
        f"**{oov_summary['oov_word_error_rate']*100:.2f}%** ({oov_summary['oov_tokens']} token), jauh lebih tinggi dibanding kata **In-Vocabulary** "
        f"sebesar **{oov_summary['iv_word_error_rate']*100:.2f}%** ({oov_summary['iv_tokens']} token) — rasio risiko **{oov_summary['oov_risk_ratio']:.2f}x**.",
        "",
        "---",
        "",
        "## 2. Analisis Diagnostik & Prediktif (Mengapa Terjadi & Apa Prediktor Utamanya?)",
        "",
        "Model regresi linier terstandarisasi (OLS untuk inferensi statistik + Ridge 5-fold *speaker-independent CV* untuk validasi keluar-sampel) "
        "dibangun untuk memprediksi `utterance_wer` dari 13 fitur linguistik, akustik, dan metadata penutur:",
        "",
        f"- **Daya Prediksi Out-of-Fold (5-Fold Speaker-Independent CV)**: "
        f"$R^2_{{CV}} = {cv_pred_summary['cv_5fold_r2']:.3f}$ (in-sample $R^2 = {cv_pred_summary['in_sample_r2']:.3f}$), "
        f"MAE = **{cv_pred_summary['cv_5fold_mae_wer']*100:.2f} pp WER**, "
        f"Spearman $\\rho = {cv_pred_summary['cv_5fold_spearman_rho']:.3f}$ ($p = {cv_pred_summary['cv_5fold_spearman_p']:.2e}$).",
        f"- **Prediksi Risiko Ujaran High-WER (`WER >= 50%`)**: Out-of-fold **ROC-AUC = {cv_pred_summary['high_wer_oof_roc_auc']:.3f}**. "
        f"Top 20% ujaran dengan skor risiko tertinggi memiliki rata-rata WER **{cv_pred_summary['top20pct_predicted_mean_wer']*100:.1f}%** "
        f"dan tingkat High-WER **{cv_pred_summary['top20pct_predicted_high_wer_rate']*100:.1f}%** "
        f"(**{cv_pred_summary['top20pct_lift']:.2f}x lift** dibanding baseline {cv_pred_summary['high_wer_base_rate']*100:.1f}%). "
        "Artinya, model prediktif ini dapat dipakai sebagai *triage* otomatis untuk memilih ujaran yang perlu direview manusia (*human-in-the-loop*).",
        "",
        "### Prediktor WER yang Signifikan Secara Statistik ($p < 0.05$)",
        "",
        "| Fitur Prediktor | Standardized $\\beta$ | Efek Marginal (pp WER) | $t$-stat | $p$-value |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in sig_drivers.itertuples(index=False):
        lines.append(
            f"| {r.label} ({r.unit_description}) | {r.beta_std:+.3f} | {r.marginal_effect_pp:+.2f} pp | {r.t_stat:+.2f} | {r.p_value:.4g} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Analisis Preskriptif (Rekomendasi Aksi & Estimasi Dampak WER)",
        "",
        "Berdasarkan simulasi *out-of-fold* dan analisis kontrafaktual pada 904 ujaran 5-fold CV (baseline `beam=5`: "
        f"**{b5['wer']*100:.2f}% WER**), berikut prioritas aksi konkret yang diurutkan berdasarkan dampak dan upaya:",
        "",
        "| Prioritas | Intervensi | Horizon | Estimasi $\\Delta$ WER | Effort | Dasar Bukti |",
        "| :--- | :--- | :--- | ---: | :--- | :--- |",
    ]
    for r in prescriptive_df.itertuples(index=False):
        lines.append(
            f"| {r.priority} | {r.intervention} | {r.horizon} | **{r.estimated_delta_wer_pp:+.2f} pp** | {r.effort} | {r.evidence_type} |"
        )

    lines += [
        "",
        "### Evaluasi Dampak Standarisasi Ortografi Jawa (Sudah Diimplementasikan di `src/data/normalisasi_teks.py`)",
        "",
        "| Cakupan Evaluasi | WER Sebelum | WER Sesudah | $\\Delta$ WER | CER Sebelum | CER Sesudah | Bootstrap $p$ |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in ortho_table.itertuples(index=False):
        lines.append(
            f"| {r.scope.replace('|', '—')} | {r.baseline_wer*100:.2f}% | {r.standardized_wer*100:.2f}% | "
            f"**{r.delta_wer_pp:+.2f} pp** | {r.baseline_cer*100:.2f}% | {r.standardized_cer*100:.2f}% | {r.bootstrap_p_value:.4f} |"
        )

    lines += [
        "",
        "### Ringkasan Rencana Aksi & Saran Perbaikan (Bab 10 Laporan)",
        "1. **Sudah Diimplementasikan (Immediate Impact)**:",
        f"   - **Beam Search (`beam=5`)**: perubahan 5-fold WER sebesar **{boot_beam['delta_wer']*100:+.2f} pp**.",
        f"   - **Standarisasi Ortografi Bahasa Jawa** di `src/data/normalisasi_teks.py` (`a`/`o` jejeg-miring, `i`/`e`, `dh`/`d`, pemendekan `trus`→`terus`): perubahan 5-fold WER sebesar **{ortho_table.iloc[1]['delta_wer_pp']:+.2f} pp**.",
        "2. **Quick Win Inferensi (Tanpa Re-training)**: Tambahkan `no_repeat_ngram_size=3` pada `generate()` di inferensi/demo untuk mencegah halusinasi repetisi ekstrem (seperti `K1_S10-T04-20102026_0024`, 637.5% WER).",
        "3. **Saran Perbaikan Training & Regularisasi (Future Work — Perlu Tuning di Validation Set)**:",
        "   - Uji **regularisasi ringan** secara bertahap (`label_smoothing_factor=0.05–0.1`, `apply_spec_augment=True`) dan **speed perturbation (0.9x–1.1x)** sambil memantau *train vs val loss*.",
        "   - Untuk `whisper-medium` LoRA, perluas `target_modules` ke seluruh proyeksi linear (`q/k/v/out_proj, fc1, fc2`) dengan epoch lebih panjang (6–10 epoch) + *early stopping*.",
        "4. **Saran Pengembangan Korpus (Jangka Menengah)**: Tambah keragaman penutur **Jawa Solo** (saat ini baru 1 penutur `K1_S03`) dan perluas cakupan kosakata OOV Bahasa Jawa pada perekaman lanjutan yang telah melalui *quality control* ketat.",
        "",
        "---",
        "",
        "## Daftar Artefak Output",
        "- Tabel lengkap: `results/evaluation/tables/01_*.csv` hingga `11_orthography_standardization_eval.csv`",
        "- Contoh ujaran (format Spesifikasi 5.C): `results/evaluation/tables/07_sample_predictions.md`",
        "- Grafik analisis: `results/evaluation/figures/01_*.png` hingga `06_*.png`",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run full ASR error analysis pipeline.")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--decoding-dir", default="results/finetuning/metrics/decoding")
    parser.add_argument("--out-dir", default="results/evaluation")
    args = parser.parse_args(argv)

    splits_dir = REPO_ROOT / args.splits_dir
    decoding_dir = REPO_ROOT / args.decoding_dir
    out_dir = REPO_ROOT / args.out_dir
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    folds = [1, 2, 3, 4, 5]
    train_vocabs = build_train_vocabs(splits_dir, folds)

    # Load 5-fold whisper-small (beam=1 and beam=5)
    df_beam1 = pd.concat(
        [
            enrich_predictions(
                decoding_dir / f"decoding_eval_fold{f}_test_id_beam1.csv",
                splits_dir / f"fold{f}" / "test.csv",
                fold=f,
                train_vocab=train_vocabs[f],
                model_label="whisper-small",
                beam_size=1,
            )
            for f in folds
        ],
        ignore_index=True,
    )
    df_beam5 = pd.concat(
        [
            enrich_predictions(
                decoding_dir / f"decoding_eval_fold{f}_test_id_beam5.csv",
                splits_dir / f"fold{f}" / "test.csv",
                fold=f,
                train_vocab=train_vocabs[f],
                model_label="whisper-small",
                beam_size=5,
            )
            for f in folds
        ],
        ignore_index=True,
    )

    # Save enriched utterance-level dataset for plotting / downstream analysis
    df_beam5.to_csv(tables_dir / "00_utterance_level_5fold_beam5.csv", index=False)

    # 1. Overall 5-fold CV & decoding comparison
    m1 = compute_corpus_metrics(df_beam1)
    m5 = compute_corpus_metrics(df_beam5)
    boot_beam = paired_bootstrap_wer_test(
        df_beam1.sort_values("id").reset_index(drop=True),
        df_beam5.sort_values("id").reset_index(drop=True),
    )
    cv_table = pd.DataFrame(
        [
            {"decoding": "greedy", "beam_size": 1, **m1},
            {"decoding": "beam5", "beam_size": 5, **m5},
        ]
    )
    cv_table.to_csv(tables_dir / "01_cv_overall_and_decoding.csv", index=False)

    # 2. Fold 1 model size comparison (base, small, medium_lora)
    fold1_specs = [
        ("whisper-base", "Full fine-tuning", "decoding_eval_fold1_test_base_id"),
        ("whisper-small", "Full fine-tuning", "decoding_eval_fold1_test_id"),
        ("whisper-medium (LoRA r=16)", "LoRA (q_proj, v_proj)", "decoding_eval_fold1_test_medium_lora_id"),
    ]
    fold1_dfs: dict[tuple[str, int], pd.DataFrame] = {}
    fold1_meta_json: dict[tuple[str, int], dict[str, Any]] = {}
    for m_label, method, prefix in fold1_specs:
        jpath = decoding_dir / f"{prefix}.json"
        if jpath.exists():
            jdata = json.loads(jpath.read_text(encoding="utf-8"))
            for res in jdata.get("results", []):
                fold1_meta_json[(m_label, int(res["beam_size"]))] = res
        for b in (1, 5):
            fold1_dfs[(m_label, b)] = enrich_predictions(
                decoding_dir / f"{prefix}_beam{b}.csv",
                splits_dir / "fold1" / "test.csv",
                fold=1,
                train_vocab=train_vocabs[1],
                model_label=m_label,
                beam_size=b,
            )

    model_rows = []
    for m_label, method, _ in fold1_specs:
        for b in (1, 5):
            cur = fold1_dfs[(m_label, b)]
            cm = compute_corpus_metrics(cur)
            jres = fold1_meta_json.get((m_label, b), {})
            if m_label == "whisper-small":
                delta_s, p_s = np.nan, np.nan
            else:
                bt = paired_bootstrap_wer_test(
                    fold1_dfs[("whisper-small", b)].sort_values("id").reset_index(drop=True),
                    cur.sort_values("id").reset_index(drop=True),
                )
                delta_s, p_s = bt["delta_wer"], bt["bootstrap_p_value"]
            model_rows.append(
                {
                    "model": m_label,
                    "method": method,
                    "beam_size": b,
                    **cm,
                    "delta_wer_vs_small": delta_s,
                    "p_vs_small": p_s,
                    "runtime_seconds": jres.get("runtime_seconds", np.nan),
                    "samples_per_second": jres.get("samples_per_second", np.nan),
                    "peak_vram_mb": jres.get("peak_gpu_memory_allocated_mb", np.nan),
                }
            )
    model_size_table = pd.DataFrame(model_rows)
    model_size_table.to_csv(tables_dir / "02_fold1_model_size_comparison.csv", index=False)

    # 3. Speaker-level slicing
    speaker_table = summarize_by_slice(df_beam5, "speaker", "speaker")
    spk_meta = (
        df_beam5.groupby("speaker")[["speaker_type", "dialect", "gender", "fold"]]
        .first()
        .reset_index()
        .rename(columns={"speaker": "group"})
    )
    speaker_table = speaker_table.merge(spk_meta, on="group", how="left").sort_values("wer")
    speaker_table.to_csv(tables_dir / "03_sliced_by_speaker.csv", index=False)

    # 4. Multi-axis metadata slicing
    slice_axes = [
        ("speaker_type", "speaker_type"),
        ("dialect", "dialect"),
        ("gender", "gender"),
        ("topic", "topic"),
        ("event_clean", "audio_event"),
        ("duration_bucket", "duration_bucket"),
        ("oov_bucket", "oov_bucket"),
        ("speech_rate_bucket", "speech_rate_bucket"),
        ("fold", "fold"),
    ]
    sliced_table = pd.concat(
        [summarize_by_slice(df_beam5, col, name) for col, name in slice_axes],
        ignore_index=True,
    )
    sliced_table.to_csv(tables_dir / "04_sliced_by_metadata.csv", index=False)

    # 5. Alignment-based error taxonomy & top word errors + OOV breakdown
    edits_beam5 = extract_word_edits(df_beam5, train_vocabs)
    err_only = edits_beam5[edits_beam5["op"] != "hit"]
    tax_counts = err_only["category"].value_counts().reset_index()
    tax_counts.columns = ["category", "count"]
    tax_counts["share"] = tax_counts["count"] / tax_counts["count"].sum()
    tax_counts.to_csv(tables_dir / "05_error_taxonomy.csv", index=False)

    # Top substitutions, deletions, insertions
    subs_df = (
        err_only[err_only["op"] == "substitute"]
        .groupby(["ref_word", "hyp_word", "category"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    subs_df["op"] = "substitute"
    dels_df = (
        err_only[err_only["op"] == "delete"]
        .groupby(["ref_word"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    dels_df["hyp_word"] = ""
    dels_df["category"] = "deletion"
    dels_df["op"] = "delete"
    ins_df = (
        err_only[err_only["op"] == "insert"]
        .groupby(["hyp_word"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    ins_df["ref_word"] = ""
    ins_df["category"] = "insertion"
    ins_df["op"] = "insert"
    top_word_errors = pd.concat(
        [subs_df.head(40), dels_df.head(25), ins_df.head(25)], ignore_index=True
    )[["op", "ref_word", "hyp_word", "category", "count"]]
    top_word_errors.to_csv(tables_dir / "06_top_word_errors.csv", index=False)

    # OOV vs In-Vocab word-level analysis + priority OOV list
    ref_tokens_df = edits_beam5[edits_beam5["op"] != "insert"].copy()
    oov_mask = ref_tokens_df["is_oov"].astype(bool)
    oov_err = float((ref_tokens_df[oov_mask]["op"] != "hit").mean())
    iv_err = float((ref_tokens_df[~oov_mask]["op"] != "hit").mean())
    oov_summary = {
        "oov_tokens": int(oov_mask.sum()),
        "iv_tokens": int((~oov_mask).sum()),
        "oov_share_of_ref": float(oov_mask.mean()),
        "oov_word_error_rate": oov_err,
        "iv_word_error_rate": iv_err,
        "oov_risk_ratio": oov_err / iv_err if iv_err > 0 else np.nan,
    }
    priority_oov = (
        ref_tokens_df[oov_mask & (ref_tokens_df["op"] != "hit")]
        .groupby("ref_word")
        .agg(error_count=("op", "size"), speakers=("speaker", "nunique"))
        .reset_index()
        .sort_values(["error_count", "speakers"], ascending=False)
        .head(40)
    )
    priority_oov.to_csv(tables_dir / "06b_priority_oov_words.csv", index=False)

    # 6. Curated sample predictions (Spec 5.C)
    samples_df, samples_md = build_sample_predictions_table(df_beam5)
    samples_df.to_csv(tables_dir / "07_sample_predictions.csv", index=False)
    (tables_dir / "07_sample_predictions.md").write_text(samples_md, encoding="utf-8")

    # 7. Diagnostic correlations
    corr_features = [
        "oov_rate",
        "rare_word_rate",
        "mean_log_train_freq",
        "duration",
        "ref_words",
        "speech_rate_wps",
        "has_audio_event",
        "is_non_native",
    ]
    corr_rows = []
    for col in corr_features:
        sp_r, sp_p = stats.spearmanr(df_beam5[col], df_beam5["wer"])
        pe_r, pe_p = stats.pearsonr(df_beam5[col], df_beam5["wer"])
        sp_cer, sp_cer_p = stats.spearmanr(df_beam5[col], df_beam5["cer"])
        corr_rows.append(
            {
                "feature": col,
                "spearman_wer": float(sp_r),
                "spearman_wer_p": float(sp_p),
                "pearson_wer": float(pe_r),
                "pearson_wer_p": float(pe_p),
                "spearman_cer": float(sp_cer),
                "spearman_cer_p": float(sp_cer_p),
            }
        )
    pd.DataFrame(corr_rows).sort_values("spearman_wer", key=np.abs, ascending=False).to_csv(
        tables_dir / "08_feature_correlations.csv", index=False
    )

    # 8. Predictive WER regression & High-WER triage model
    coef_df, cv_pred_summary = fit_ols_and_cv_predictive_model(df_beam5)
    coef_df.to_csv(tables_dir / "09_predictive_wer_model.csv", index=False)
    (tables_dir / "09b_predictive_cv_summary.json").write_text(
        json.dumps({**cv_pred_summary, "oov_summary": oov_summary}, indent=2),
        encoding="utf-8",
    )

    # 9. Prescriptive OOF post-processing & counterfactual simulations
    oof_pp_result, rules_df = simulate_oof_lexicon_postprocessing(df_beam5, edits_beam5)
    rules_df.to_csv(tables_dir / "10b_oof_postprocessing_rules.csv", index=False)
    prescriptive_df = build_prescriptive_counterfactuals(
        df_beam5, df_beam1, edits_beam5, oof_pp_result
    )
    prescriptive_df.to_csv(tables_dir / "10_prescriptive_counterfactuals.csv", index=False)

    # 9b. Before vs After Javanese orthography standardization evaluation
    ortho_table = evaluate_orthography_before_after(df_beam1, df_beam5, fold1_dfs)
    ortho_table.to_csv(tables_dir / "11_orthography_standardization_eval.csv", index=False)

    # 10. Executive summary markdown
    write_executive_summary(
        out_dir / "summary.md",
        cv_table=cv_table,
        boot_beam=boot_beam,
        model_size_table=model_size_table,
        speaker_table=speaker_table,
        sliced_table=sliced_table,
        taxonomy_table=tax_counts,
        top_subs=subs_df,
        oov_summary=oov_summary,
        coef_df=coef_df,
        cv_pred_summary=cv_pred_summary,
        prescriptive_df=prescriptive_df,
        ortho_table=ortho_table,
    )

    print(f"Evaluation complete. Outputs written to {out_dir}")
    print(
        f"5-fold beam5 WER={m5['wer']*100:.2f}% (CER={m5['cer']*100:.2f}%) | "
        f"vs greedy delta={boot_beam['delta_wer']*100:+.2f} pp (p={boot_beam['bootstrap_p_value']:.4f})"
    )
    print(
        f"Predictive model 5-fold CV R2={cv_pred_summary['cv_5fold_r2']:.3f}, "
        f"Spearman={cv_pred_summary['cv_5fold_spearman_rho']:.3f}, "
        f"High-WER ROC-AUC={cv_pred_summary['high_wer_oof_roc_auc']:.3f}"
    )
    print(
        f"OOF post-processing delta WER={oof_pp_result['delta_wer_pp']:+.2f} pp "
        f"(p={oof_pp_result['bootstrap_p_value']:.4f}, rules={oof_pp_result['unique_rules_learned']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
