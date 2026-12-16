"""Handcrafted stylometric / linguistic features computed on the raw text."""

import string
from collections import Counter

import numpy as np
import pandas as pd
import spacy
from nltk.tokenize import sent_tokenize

from .data import TEXT_COL

# The parser and NER are not needed for POS tags / lemmas, so they are disabled
# to speed up processing.
_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    return _nlp


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def sentence_stats(text: str) -> dict:
    """Sentence count, mean and standard deviation of sentence length (in words)."""
    lengths = [len(s.split()) for s in sent_tokenize(text)]
    return {
        "sentence_count": len(lengths),
        "avg_sentence_length": float(np.mean(lengths)) if lengths else 0.0,
        "sentence_length_std": float(np.std(lengths)) if len(lengths) > 1 else 0.0,
    }


def lexical_stats(text: str) -> dict:
    """Vocabulary richness and word / character level statistics."""
    words = text.lower().split()
    raw_words = text.split()
    counts = Counter(words)
    return {
        "char_count": len(text),
        "word_count": len(raw_words),
        "lexical_diversity": _safe_div(len(set(words)), len(words)),
        "unique_words": len(set(words)),
        "hapax_ratio": _safe_div(sum(1 for v in counts.values() if v == 1), len(words)),
        "avg_word_length": float(np.mean([len(w) for w in raw_words])) if raw_words else 0.0,
        "long_word_ratio": float(np.mean([len(w) >= 7 for w in raw_words])) if raw_words else 0.0,
        "punct_ratio": sum(c in string.punctuation for c in text) / max(len(text), 1),
    }


def pos_stats(text: str) -> dict:
    """Adjective / adverb usage, computed with a single spaCy pass."""
    doc = _get_nlp()(text)
    alpha = [t for t in doc if t.is_alpha]
    adjectives = [t for t in doc if t.pos_ == "ADJ"]
    adverbs = [t for t in doc if t.pos_ == "ADV"]
    adj_lemmas = [t.lemma_.lower() for t in adjectives]
    adv_lemmas = [t.lemma_.lower() for t in adverbs]
    return {
        "adjective_count": len(adjectives),
        "adjective_ratio": _safe_div(sum(t.pos_ == "ADJ" for t in alpha), len(alpha)),
        "adverb_count": len(adverbs),
        "adverb_ratio": _safe_div(sum(t.pos_ == "ADV" for t in alpha), len(alpha)),
        "adj_adv_ratio": len(adjectives) / (len(adverbs) + 1),
        "adjective_diversity": _safe_div(len(set(adj_lemmas)), len(adj_lemmas)),
        "adverb_diversity": _safe_div(len(set(adv_lemmas)), len(adv_lemmas)),
    }


def text_features(text: str) -> dict:
    """All linguistic features for a single text."""
    text = str(text)
    return {**sentence_stats(text), **lexical_stats(text), **pos_stats(text)}


def add_text_features(df: pd.DataFrame, text_col: str = TEXT_COL) -> pd.DataFrame:
    """Return a copy of `df` with one column per linguistic feature."""
    feats = pd.DataFrame([text_features(t) for t in df[text_col]], index=df.index)
    return pd.concat([df.copy(), feats], axis=1)


LINGUISTIC_FEATURE_NAMES = [
    "char_count", "word_count", "sentence_count",
    "avg_sentence_length", "sentence_length_std",
    "adverb_diversity", "adjective_diversity",
    "lexical_diversity", "unique_words", "hapax_ratio",
    "adjective_count", "adjective_ratio", "adverb_count", "adverb_ratio", "adj_adv_ratio",
    "avg_word_length", "long_word_ratio", "punct_ratio",
]
