"""Core ASR evaluation metrics, alignment-based error taxonomy, and statistical tests."""
from __future__ import annotations

from collections import Counter
from typing import Any

import jiwer
import numpy as np
import pandas as pd
from scipy import stats

from src.data.normalisasi_teks import (
    JAVANESE_ORTHOGRAPHY_MAP as JAVANESE_CANONICAL_MAP,
    standardize_javanese_orthography,
)

# Common Javanese -> Indonesian lexical/orthographic interference pairs.
# Keys are normalized Javanese reference tokens; values are Indonesian forms
# Whisper frequently hallucinates/substitutes when decoding with language='id'.
INDONESIAN_INTERFERENCE_PAIRS: set[tuple[str, str]] = {
    ("lair", "lahir"),
    ("dadi", "jadi"),
    ("lan", "dan"),
    ("ing", "di"),
    ("karo", "dengan"),
    ("ora", "tidak"),
    ("nanging", "tetapi"),
    ("nanging", "tapi"),
    ("utawa", "atau"),
    ("ana", "ada"),
    ("kowe", "kamu"),
    ("wong", "orang"),
    ("dhewe", "dewe"),
    ("dhewe", "sendiri"),
    ("dheweke", "dia"),
    ("akeh", "banyak"),
    ("saka", "dari"),
    ("marang", "kepada"),
    ("kanggo", "untuk"),
    ("sing", "yang"),
    ("iku", "itu"),
    ("iki", "ini"),
    ("kui", "itu"),
    ("kuwi", "itu"),
    ("bisa", "bisa"),
    ("iso", "bisa"),
    ("isa", "bisa"),
    ("yaiku", "yaitu"),
    ("amarga", "karena"),
    ("merga", "karena"),
    ("dina", "hari"),
    ("taun", "tahun"),
    ("omah", "rumah"),
    ("kanca", "teman"),
    ("kanca", "kanco"),
    ("gawe", "buat"),
    ("nggawe", "buat"),
    ("mangan", "makan"),
    ("turu", "tidur"),
    ("lunga", "pergi"),
    ("teka", "datang"),
    ("weruh", "tahu"),
    ("ngerti", "mengerti"),
    ("pengin", "ingin"),
    ("pengen", "ingin"),
    ("kepingin", "ingin"),
    ("saiki", "sekarang"),
    ("biyen", "dulu"),
    ("sesuk", "besok"),
    ("wingi", "kemarin"),
    ("saben", "setiap"),
    ("kabeh", "semua"),
    ("mung", "hanya"),
    ("bae", "saja"),
    ("wae", "saja"),
    ("uga", "juga"),
    ("isih", "masih"),
    ("wis", "sudah"),
    ("durung", "belum"),
    ("arep", "akan"),
    ("lagi", "sedang"),
    ("banget", "sangat"),
    ("luwih", "lebih"),
    ("paling", "paling"),
    ("apik", "bagus"),
    ("elek", "jelek"),
    ("gedhe", "besar"),
    ("cilik", "kecil"),
    ("dawa", "panjang"),
    ("cendhak", "pendek"),
    ("anyar", "baru"),
    ("lawas", "lama"),
    ("seneng", "senang"),
    ("susah", "susah"),
    ("gampang", "mudah"),
    ("angel", "sulit"),
    ("bener", "benar"),
    ("salah", "salah"),
    ("jeneng", "nama"),
    ("jenenge", "namanya"),
    ("jenengku", "namaku"),
    ("basa", "bahasa"),
    ("jawa", "jawa"),
    ("kutha", "kota"),
    ("desa", "desa"),
    ("dalan", "jalan"),
    ("banyu", "air"),
    ("geni", "api"),
    ("panganan", "makanan"),
    ("wedang", "minuman"),
    ("dhuwit", "duit"),
    ("dhuwit", "uang"),
    ("duwit", "duit"),
    ("rega", "harga"),
    ("regane", "harganya"),
    ("wektu", "waktu"),
    ("papan", "tempat"),
    ("panggonan", "tempat"),
    ("kerja", "kerja"),
    ("nyambut", "kerja"),
    ("sinau", "belajar"),
    ("mulih", "pulang"),
    ("mangkat", "berangkat"),
    ("mlebu", "masuk"),
    ("metu", "keluar"),
    ("tuku", "beli"),
    ("adol", "jual"),
    ("nonton", "menonton"),
    ("krungu", "dengar"),
    ("ndelok", "lihat"),
    ("ndeleng", "lihat"),
    ("ngomong", "bicara"),
    ("omong", "bicara"),
    ("takon", "tanya"),
    ("wangsulan", "jawaban"),
    ("carane", "caranya"),
    ("rasane", "rasanya"),
    ("hasile", "hasilnya"),
    ("awale", "awalnya"),
    ("akhire", "akhirnya"),
    ("biasane", "biasanya"),
    ("soale", "soalnya"),
    ("pokoke", "pokoknya"),
    ("kayane", "kayaknya"),
    ("kayake", "kayaknya"),
}


def levenshtein_distance(a: str, b: str) -> int:
    """Compute character-level Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def normalized_edit_distance(a: str, b: str) -> float:
    denom = max(len(a), len(b), 1)
    return levenshtein_distance(a, b) / denom


def is_indonesian_orthographic_shift(ref: str, hyp: str) -> bool:
    """Detect systematic Javanese -> Indonesian orthographic/morphological shifts."""
    if (ref, hyp) in INDONESIAN_INTERFERENCE_PAIRS:
        return True
    # Javanese 'dh'/'th' retroflexes dropped to Indonesian 'd'/'t'
    if ref.replace("dh", "d").replace("th", "t") == hyp and ref != hyp:
        return True
    # Javanese suffix '-e'/'-ne' replaced with Indonesian '-nya'
    if (ref.endswith("ne") and hyp == ref[:-2] + "nya") or (
        ref.endswith("e") and hyp == ref[:-1] + "nya"
    ):
        return True
    # Javanese 'o' <-> 'a' vowel alternation on exact stem (e.g. 'kula' vs 'kulo', 'ana' vs 'ono')
    # Handled separately under phonetic_orthographic_near unless explicit pair above.
    # Indonesian 'h' inserted into Javanese root (e.g., lair->lahir, taun->tahun, paam->paham)
    if hyp.replace("h", "") == ref and len(hyp) == len(ref) + 1:
        return True
    return False


def detect_repetition_hallucination(text: str, min_repeats: int = 3) -> bool:
    """Detect Whisper-style n-gram repetition loops in hypothesis text."""
    tokens = text.split()
    if len(tokens) < min_repeats * 2:
        return False
    for n in (1, 2, 3):
        run = 1
        for i in range(n, len(tokens) - n + 1, n):
            if tokens[i : i + n] == tokens[i - n : i]:
                run += 1
                if run >= min_repeats:
                    return True
            else:
                run = 1
    return False


def compute_utterance_metrics(ref: str, hyp: str) -> dict[str, Any]:
    """Compute utterance-level WER, CER, S/D/I counts, and diagnostics."""
    ref_clean = str(ref).strip()
    hyp_clean = str(hyp).strip()

    ref_words_list = ref_clean.split()
    hyp_words_list = hyp_clean.split()
    n_ref = len(ref_words_list)
    n_hyp = len(hyp_words_list)

    if n_ref == 0:
        return {
            "ref_words": 0,
            "hyp_words": n_hyp,
            "hits": 0,
            "substitutions": 0,
            "deletions": 0,
            "insertions": n_hyp,
            "wer": float(n_hyp > 0),
            "cer": float(len(hyp_clean) > 0),
            "char_hits": 0,
            "char_substitutions": 0,
            "char_deletions": 0,
            "char_insertions": len(hyp_clean),
            "ref_chars": 0,
            "length_ratio": np.nan,
            "is_hallucination": detect_repetition_hallucination(hyp_clean),
        }

    w_out = jiwer.process_words(ref_clean, hyp_clean)
    c_out = jiwer.process_characters(ref_clean, hyp_clean)

    return {
        "ref_words": n_ref,
        "hyp_words": n_hyp,
        "hits": int(w_out.hits),
        "substitutions": int(w_out.substitutions),
        "deletions": int(w_out.deletions),
        "insertions": int(w_out.insertions),
        "wer": float(w_out.wer),
        "cer": float(c_out.cer),
        "char_hits": int(c_out.hits),
        "char_substitutions": int(c_out.substitutions),
        "char_deletions": int(c_out.deletions),
        "char_insertions": int(c_out.insertions),
        "ref_chars": int(c_out.hits + c_out.substitutions + c_out.deletions),
        "length_ratio": n_hyp / n_ref,
        "is_hallucination": detect_repetition_hallucination(hyp_clean),
    }


def compute_corpus_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute micro-averaged corpus WER/CER and S/D/I breakdown from utterance table."""
    total_ref_words = int(df["ref_words"].sum())
    total_subs = int(df["substitutions"].sum())
    total_dels = int(df["deletions"].sum())
    total_ins = int(df["insertions"].sum())
    total_errors = total_subs + total_dels + total_ins

    total_ref_chars = int(df["ref_chars"].sum())
    total_char_errors = int(
        df["char_substitutions"].sum()
        + df["char_deletions"].sum()
        + df["char_insertions"].sum()
    )

    wer = total_errors / total_ref_words if total_ref_words > 0 else np.nan
    cer = total_char_errors / total_ref_chars if total_ref_chars > 0 else np.nan

    return {
        "utterances": int(len(df)),
        "ref_words": total_ref_words,
        "wer": float(wer),
        "cer": float(cer),
        "macro_wer": float(df["wer"].mean()) if len(df) else np.nan,
        "median_wer": float(df["wer"].median()) if len(df) else np.nan,
        "iqr_wer": float(df["wer"].quantile(0.75) - df["wer"].quantile(0.25))
        if len(df)
        else np.nan,
        "substitutions": total_subs,
        "deletions": total_dels,
        "insertions": total_ins,
        "total_errors": total_errors,
        "sub_rate": total_subs / total_ref_words if total_ref_words > 0 else np.nan,
        "del_rate": total_dels / total_ref_words if total_ref_words > 0 else np.nan,
        "ins_rate": total_ins / total_ref_words if total_ref_words > 0 else np.nan,
        "sub_share": total_subs / total_errors if total_errors > 0 else 0.0,
        "del_share": total_dels / total_errors if total_errors > 0 else 0.0,
        "ins_share": total_ins / total_errors if total_errors > 0 else 0.0,
        "hallucination_count": int(df["is_hallucination"].sum())
        if "is_hallucination" in df
        else 0,
    }


def is_javanese_orthographic_variant(ref: str, hyp: str) -> bool:
    """Detect bidirectional Javanese spelling variants (a/o jejeg, i/e, dh/d, trus/terus)."""
    if ref == hyp:
        return False
    if JAVANESE_CANONICAL_MAP.get(ref, ref) == JAVANESE_CANONICAL_MAP.get(hyp, hyp):
        return True
    # General a <-> o jejeg-miring alternation on identical consonant skeleton (len >= 3)
    if len(ref) == len(hyp) and len(ref) >= 3:
        if ref.replace("o", "a") == hyp.replace("o", "a"):
            return True
    # Retroflex dh/d and th/t alternation
    if ref.replace("dh", "d").replace("th", "t") == hyp.replace("dh", "d").replace("th", "t"):
        return True
    return False


def classify_word_error(
    op: str,
    ref_word: str,
    hyp_word: str,
    ref_span: list[str] | None = None,
    hyp_span: list[str] | None = None,
) -> str:
    """Categorize a word-level alignment error into the Javanese ASR error taxonomy."""
    if op == "delete":
        return "deletion"
    if op == "insert":
        return "insertion"

    # Check word boundary split/merge when multi-token alignment chunk exists
    if ref_span and hyp_span and (len(ref_span) > 1 or len(hyp_span) > 1):
        if "".join(ref_span) == "".join(hyp_span):
            return "word_boundary_split_merge"

    if is_javanese_orthographic_variant(ref_word, hyp_word):
        return "javanese_orthographic_variant"

    if is_indonesian_orthographic_shift(ref_word, hyp_word):
        return "indonesian_interference"

    ned = normalized_edit_distance(ref_word, hyp_word)
    ed = levenshtein_distance(ref_word, hyp_word)
    if ned <= 0.35 or (len(ref_word) >= 4 and ed <= 2 and ned <= 0.5):
        return "phonetic_orthographic_near"

    return "lexical_substitution"


def extract_word_edits(
    df: pd.DataFrame,
    train_vocab_by_fold: dict[int, Counter[str]] | None = None,
) -> pd.DataFrame:
    """Extract all word-level alignment events (hit/substitute/delete/insert) with taxonomy."""
    rows: list[dict[str, Any]] = []
    for rec in df.itertuples(index=False):
        ref_clean = str(rec.reference).strip()
        hyp_clean = str(rec.prediction).strip()
        if not ref_clean:
            continue
        w_out = jiwer.process_words(ref_clean, hyp_clean)
        ref_tokens = w_out.references[0]
        hyp_tokens = w_out.hypotheses[0]
        fold = int(getattr(rec, "fold", 1))
        vocab = train_vocab_by_fold.get(fold, Counter()) if train_vocab_by_fold else Counter()

        for chunk in w_out.alignments[0]:
            op = chunk.type
            r_span = ref_tokens[chunk.ref_start_idx : chunk.ref_end_idx]
            h_span = hyp_tokens[chunk.hyp_start_idx : chunk.hyp_end_idx]

            if op == "equal":
                for rw, hw in zip(r_span, h_span):
                    tf = vocab.get(rw, 0)
                    rows.append(
                        {
                            "id": rec.id,
                            "fold": fold,
                            "speaker": getattr(rec, "speaker", ""),
                            "op": "hit",
                            "ref_word": rw,
                            "hyp_word": hw,
                            "category": "correct",
                            "train_freq": tf,
                            "is_oov": tf == 0,
                        }
                    )
            elif op == "substitute":
                # Check if whole chunk is a word boundary split/merge
                is_boundary = (
                    (len(r_span) > 1 or len(h_span) > 1)
                    and "".join(r_span) == "".join(h_span)
                )
                for rw, hw in zip(r_span, h_span):
                    tf = vocab.get(rw, 0)
                    cat = (
                        "word_boundary_split_merge"
                        if is_boundary
                        else classify_word_error("substitute", rw, hw, r_span, h_span)
                    )
                    rows.append(
                        {
                            "id": rec.id,
                            "fold": fold,
                            "speaker": getattr(rec, "speaker", ""),
                            "op": "substitute",
                            "ref_word": rw,
                            "hyp_word": hw,
                            "category": cat,
                            "train_freq": tf,
                            "is_oov": tf == 0,
                        }
                    )
            elif op == "delete":
                for rw in r_span:
                    tf = vocab.get(rw, 0)
                    rows.append(
                        {
                            "id": rec.id,
                            "fold": fold,
                            "speaker": getattr(rec, "speaker", ""),
                            "op": "delete",
                            "ref_word": rw,
                            "hyp_word": "",
                            "category": "deletion",
                            "train_freq": tf,
                            "is_oov": tf == 0,
                        }
                    )
            elif op == "insert":
                for hw in h_span:
                    rows.append(
                        {
                            "id": rec.id,
                            "fold": fold,
                            "speaker": getattr(rec, "speaker", ""),
                            "op": "insert",
                            "ref_word": "",
                            "hyp_word": hw,
                            "category": "insertion",
                            "train_freq": np.nan,
                            "is_oov": np.nan,
                        }
                    )
    return pd.DataFrame(rows)


def paired_bootstrap_wer_test(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap significance test for corpus-level WER difference (B - A).

    df_a and df_b must be aligned on the exact same utterances (same order/id)
    and contain columns: ref_words, substitutions, deletions, insertions.
    """
    assert len(df_a) == len(df_b), "Paired bootstrap requires equal-length aligned DataFrames"
    n = len(df_a)
    ref_w = df_a["ref_words"].to_numpy(dtype=float)
    err_a = (df_a["substitutions"] + df_a["deletions"] + df_a["insertions"]).to_numpy(dtype=float)
    err_b = (df_b["substitutions"] + df_b["deletions"] + df_b["insertions"]).to_numpy(dtype=float)

    wer_a = float(err_a.sum() / ref_w.sum())
    wer_b = float(err_b.sum() / ref_w.sum())
    observed_diff = wer_b - wer_a

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_ref = ref_w[idx].sum(axis=1)
    boot_diff = (err_b[idx].sum(axis=1) - err_a[idx].sum(axis=1)) / boot_ref

    ci_low, ci_high = np.percentile(boot_diff, [2.5, 97.5])
    # Two-sided bootstrap p-value under H0: diff == 0
    p_pos = float(np.mean(boot_diff >= 0.0))
    p_neg = float(np.mean(boot_diff <= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_pos, p_neg)))

    # Also compute Wilcoxon signed-rank on utterance WER
    u_diff = df_b["wer"].to_numpy() - df_a["wer"].to_numpy()
    nonzero = u_diff[u_diff != 0]
    if len(nonzero) >= 5:
        w_stat, w_p = stats.wilcoxon(nonzero)
    else:
        w_stat, w_p = np.nan, np.nan

    return {
        "wer_a": wer_a,
        "wer_b": wer_b,
        "delta_wer": observed_diff,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "bootstrap_p_value": p_val,
        "wilcoxon_stat": float(w_stat) if not np.isnan(w_stat) else np.nan,
        "wilcoxon_p_value": float(w_p) if not np.isnan(w_p) else np.nan,
    }


def group_significance_test(
    df: pd.DataFrame, group_col: str, value_col: str = "wer"
) -> dict[str, Any]:
    """Run Mann-Whitney U (2 groups) or Kruskal-Wallis (>2 groups) on utterance metric."""
    groups = [
        grp[value_col].dropna().to_numpy()
        for _, grp in df.groupby(group_col, observed=True)
        if len(grp[value_col].dropna()) >= 2
    ]
    k = len(groups)
    n = sum(len(g) for g in groups)
    if k < 2:
        return {"test": "insufficient_groups", "stat": np.nan, "p_value": np.nan, "effect_size": np.nan}
    if k == 2:
        stat, p_val = stats.mannwhitneyu(groups[0], groups[1], alternative="two-sided")
        # Rank-biserial correlation r = 1 - 2U / (n1*n2)
        n1, n2 = len(groups[0]), len(groups[1])
        effect = abs(1.0 - (2.0 * stat) / (n1 * n2))
        return {"test": "Mann-Whitney U", "stat": float(stat), "p_value": float(p_val), "effect_size": float(effect)}
    stat, p_val = stats.kruskal(*groups)
    # Epsilon-squared effect size for Kruskal-Wallis
    eps2 = max(0.0, (stat - k + 1) / (n - k)) if n > k else np.nan
    return {"test": "Kruskal-Wallis", "stat": float(stat), "p_value": float(p_val), "effect_size": float(eps2)}
