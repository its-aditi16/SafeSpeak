"""Spanish text preprocessing for SafeSpeak.

Two separate pipelines are provided:

* ``clean_for_tfidf``  - normalisation for the TF-IDF + Logistic Regression
  baseline (lower-cased, placeholders for URLs/mentions, emojis turned into
  Spanish word tokens).
* ``clean_for_beto``   - light normalisation for BETO. Case is kept (BETO is
  a *cased* model) and tokenisation is left to the BETO WordPiece tokenizer.

Design rules (see README):
* Stopwords are NOT removed: Spanish negations ("no", "nunca", "ni",
  "jamás", "tampoco") flip the meaning of a sentence.
* Punctuation that carries meaning (¿ ? ¡ ! , . ") is kept.
* Accented characters and ñ/ü are preserved (no ASCII folding).
* Emojis are converted to Spanish descriptions instead of being deleted.
"""
from __future__ import annotations

import html
import re
import unicodedata

try:  # emoji is optional at import time so the module never hard-fails
    import emoji as _emoji
except ImportError:  # pragma: no cover
    _emoji = None

# --------------------------------------------------------------------------
# Regular expressions
# --------------------------------------------------------------------------
_HTML_TAG = re.compile(r"<[^>]{1,200}>")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_MENTION = re.compile(r"(?<![\w@])@\w{1,30}")
_HASHTAG = re.compile(r"#(\w+)")
_CAMEL_SPLIT = re.compile(r"(?<=[a-záéíóúñü])(?=[A-ZÁÉÍÓÚÑÜ])|(?<=[A-Za-zÁÉÍÓÚÑÜáéíóúñü])(?=\d)")
_REPEATED_CHAR = re.compile(r"([^\W\d_])\1{2,}")    # letters only: aaaa -> aa (keeps 'rr', 'll', 'cc', 'ee'; numbers untouched)
_REPEATED_PUNCT = re.compile(r"([!¡?¿.,])\1{2,}")    # !!!!! -> !!
_LAUGHTER = re.compile(r"\b(?:[jJ][aAeEiI]){2,}[jJ]?\b")  # jajajaja / jejeje -> jaja
_WHITESPACE = re.compile(r"\s+")
_EMOJI_TOKEN = re.compile(r":([a-záéíóúñü0-9_\-&'’.]+):", re.IGNORECASE)

# Retweet prefix "RT @user:" carries no content
_RT_PREFIX = re.compile(r"^\s*RT\s+@\w+:?\s*")

URL_TOKEN = "URL"
USER_TOKEN = "@usuario"

SPANISH_NEGATIONS = frozenset(
    {"no", "ni", "nunca", "jamás", "jamas", "tampoco", "nadie", "nada", "ninguno", "ninguna", "sin"}
)


# --------------------------------------------------------------------------
# Shared building blocks
# --------------------------------------------------------------------------
def _ensure_str(text) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return text


def remove_html(text: str) -> str:
    """Unescape HTML entities (&amp; &lt; ...) and drop tags."""
    text = html.unescape(text)
    return _HTML_TAG.sub(" ", text)


def replace_urls(text: str, token: str = URL_TOKEN) -> str:
    return _URL.sub(f" {token} ", text)


def replace_mentions(text: str, token: str = USER_TOKEN) -> str:
    """Anonymise user mentions; the identity of a mentioned account should not drive the label."""
    return _MENTION.sub(f" {token} ", text)


def split_hashtags(text: str) -> str:
    """'#NoMásViolencia' -> 'No Más Violencia'. Hashtags often carry the stance of a tweet,
    so the words are kept while the '#' symbol is removed."""

    def _split(match: re.Match) -> str:
        body = match.group(1).replace("_", " ")
        return " " + _CAMEL_SPLIT.sub(" ", body) + " "

    return _HASHTAG.sub(_split, text)


def normalize_repetitions(text: str) -> str:
    """Elongated words ('holaaaaa', 'putaaaa') -> two characters; laughter -> 'jaja'.
    Two characters are kept because Spanish has legitimate doubles (rr, ll, cc, ee)."""
    text = _LAUGHTER.sub("jaja", text)
    text = _REPEATED_CHAR.sub(r"\1\1", text)
    text = _REPEATED_PUNCT.sub(r"\1\1", text)
    return text


def emojis_to_text(text: str, style: str = "words") -> str:
    """Convert emojis to Spanish descriptions instead of deleting them.

    style='words'  -> ' cara llorando de risa '      (BETO)
    style='token'  -> ' emoji_cara_llorando_de_risa ' (TF-IDF: one feature per emoji)
    """
    if _emoji is None:
        return text
    try:
        demojized = _emoji.demojize(text, language="es", delimiters=(":", ":"))
    except Exception:  # pragma: no cover - unknown language in old emoji versions
        demojized = _emoji.demojize(text, delimiters=(":", ":"))

    def _fmt(match: re.Match) -> str:
        name = match.group(1).strip("_").lower()
        if style == "token":
            return f" emoji_{name} "
        return " " + name.replace("_", " ") + " "

    return _EMOJI_TOKEN.sub(_fmt, demojized)


def normalize_unicode(text: str) -> str:
    """NFC composition keeps 'é' as a single code point (never strips accents)."""
    return unicodedata.normalize("NFC", text)


def normalize_whitespace(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def base_clean(text) -> str:
    """Steps shared by both pipelines."""
    text = _ensure_str(text)
    text = normalize_unicode(text)
    text = remove_html(text)
    text = _RT_PREFIX.sub("", text)
    text = replace_urls(text)
    text = replace_mentions(text)
    text = split_hashtags(text)
    text = normalize_repetitions(text)
    return text


# --------------------------------------------------------------------------
# Pipelines
# --------------------------------------------------------------------------
def clean_for_tfidf(text) -> str:
    """Normalisation for the bag-of-n-grams baseline.

    Lower-cases (TF-IDF is case-sensitive otherwise), keeps accents,
    negations and punctuation; emojis become single 'emoji_*' tokens.
    """
    text = base_clean(text)
    text = emojis_to_text(text, style="token")
    text = text.lower()
    return normalize_whitespace(text)


def clean_for_beto(text) -> str:
    """Light normalisation for BETO (cased). Tokenisation is done by the BETO tokenizer."""
    text = base_clean(text)
    text = emojis_to_text(text, style="words")
    return normalize_whitespace(text)


def normalize_for_dedup(text) -> str:
    """Aggressive key used ONLY to detect duplicates / near-duplicates across splits."""
    text = clean_for_tfidf(text)
    text = text.replace(USER_TOKEN, " ").replace(URL_TOKEN.lower(), " ")
    text = re.sub(r"[^\w\s]", " ", text)
    return normalize_whitespace(text)


def tfidf_tokenizer(text: str) -> list[str]:
    """Word tokenizer for TF-IDF that keeps @usuario, emoji_* tokens, words with accents,
    and the punctuation marks ¿ ? ¡ ! as their own tokens."""
    return re.findall(r"@usuario|emoji_[\wáéíóúñü\-&'’.]+|[\wáéíóúñü]+|[¿?¡!]", text)
