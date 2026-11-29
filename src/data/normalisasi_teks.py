"""Melakukan normalisasi teks dan standarisasi ortografi Bahasa Jawa untuk training & evaluasi."""
import re
import unicodedata

DROP_TAGS = ("[NAMA]", "[UNCLEAR]")
FILLER_PATTERN = re.compile(r"e{2,}m*|eh+|h*m{2,}|a+h")  # sengaja tidak mencakup "e" tunggal

# Kamus kanonikalisasi varian ejaan Bahasa Jawa yang muncul dua arah di korpus
# (mengacu pada ejaan baku Bahasa Jawa: vokal 'a' jejeg, 'i'/'e', 'dh', dan bentuk baku).
JAVANESE_ORTHOGRAPHY_MAP: dict[str, str] = {
    # Alternasi vokal 'o' (fonetik/kolokial) -> 'a' jejeg (baku)
    "yo": "ya",
    "ugo": "uga",
    "ono": "ana",
    "amargo": "amarga",
    "seko": "saka",
    "utowo": "utawa",
    "dino": "dina",
    "mugo": "muga",
    "konco": "kanca",
    "biso": "bisa",
    "iso": "isa",
    "naliko": "nalika",
    "opo": "apa",
    "sopo": "sapa",
    "kulo": "kula",
    "jowo": "jawa",
    "bosone": "basane",
    "rodo": "rada",
    "howo": "hawa",
    "keno": "kena",
    "koyo": "kaya",
    "koyok": "kaya",
    # Alternasi vokal 'e'/'i' kolokial -> baku
    "wes": "wis",
    "neng": "ning",
    "pengen": "pengin",
    "seh": "sih",
    # Pemendekan / varian ejaan sehari-hari -> bentuk baku
    "trus": "terus",
    "teros": "terus",
    "sakwise": "sawise",
    "crita": "cerita",
    "crito": "cerita",
    "duwe": "nduwe",
    "ki": "iki",
    "kui": "kuwi",
    "bae": "wae",
    # Konsonan retrofleks 'dh'
    "dewe": "dhewe",
    "kadang": "kadhang",
}


def should_drop(raw_text: str) -> bool:
    """True kalau segmen harus dikeluarkan dari data."""
    return any(tag in raw_text for tag in DROP_TAGS)


def standardize_javanese_orthography(text: str) -> str:
    """Seragamkan varian ejaan Bahasa Jawa (a/o jejeg, i/e, dh/d, pemendekan) ke bentuk baku."""
    tokens = str(text).strip().split()
    return " ".join(JAVANESE_ORTHOGRAPHY_MAP.get(tok, tok) for tok in tokens)


def normalize(text: str, standardize_orthography: bool = True) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("é", "e").replace("è", "e")
    text = re.sub(r"-?\[truncated\]", "", text)  # per-[TRUNCATED] -> per
    text = text.replace("-", " ")                 # bocah-bocah -> bocah bocah
    text = re.sub(r"[^\w\s]", " ", text)          # hapus tanda baca
    words = [w for w in text.split() if not FILLER_PATTERN.fullmatch(w)]
    if standardize_orthography:
        words = [JAVANESE_ORTHOGRAPHY_MAP.get(w, w) for w in words]
    return " ".join(words)


if __name__ == "__main__":
    examples = [
        "Halo, jenengku [NAMA], nanging biasane aku diparani [NAMA]",
        '"Kak, iki per-[TRUNCATED] iki perjalanane isih adoh?"',
        "Kita lak foto-foto ngono toh, ngobrol.",
        "Eee, eem aku, aku durung ngerti.",
        "Yo wes trus ugo ono konco dewe neng kono.",
        "Kuwi engko output e jurnal Q1, Q2.",
    ]
    for ex in examples:
        print(f"{'DROP' if should_drop(ex) else 'OK  '} | {ex}\n       -> {normalize(ex)}")
