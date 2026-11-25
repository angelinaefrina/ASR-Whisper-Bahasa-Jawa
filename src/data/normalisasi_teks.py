"""Melakukan normalisasi teks untuk training dan evaluation"""
import re
import unicodedata

DROP_TAGS = ("[NAMA]", "[UNCLEAR]")
FILLER_PATTERN = re.compile(r"e{2,}|eh+|h*m{2,}|a+h")  # sengaja tidak mencakup "e" tunggal


def should_drop(raw_text: str) -> bool:
    """True kalau segmen harus dikeluarkan dari data."""
    return any(tag in raw_text for tag in DROP_TAGS)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("é", "e").replace("è", "e")
    text = re.sub(r"-?\[truncated\]", "", text)  # per-[TRUNCATED] -> per
    text = text.replace("-", " ")                 # bocah-bocah -> bocah bocah
    text = re.sub(r"[^\w\s]", " ", text)          # hapus tanda baca
    words = [w for w in text.split() if not FILLER_PATTERN.fullmatch(w)]
    return " ".join(words)


if __name__ == "__main__":
    examples = [
        "Halo, jenengku [NAMA], nanging biasane aku diparani [NAMA]",
        '"Kak, iki per-[TRUNCATED] iki perjalanane isih adoh?"',
        "Kita lak foto-foto ngono toh, ngobrol.",
        "Eee, aku, aku durung ngerti.",
        "Kuwi engko output e jurnal Q1, Q2.",
    ]
    for ex in examples:
        print(f"{'DROP' if should_drop(ex) else 'OK  '} | {ex}\n       -> {normalize(ex)}")