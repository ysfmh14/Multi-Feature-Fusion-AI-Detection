"""Block-level Binoculars scoring and document-level aggregation.

Each document is split into sentences, then into overlapping two-sentence
blocks. Every block receives a Binoculars score. The sequence of block scores
(its level, spread, transitions, streaks...) is summarised into features that
help distinguish Human, AI and mixed AI-Human documents: a mixed document shows
abrupt switches between low (AI-like) and high (human-like) scores.
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
from nltk.tokenize import sent_tokenize
from scipy.stats import skew
from tqdm import tqdm

from .data import TEXT_COL

# The block threshold is supplied at runtime. It must be calibrated for the
# dataset and observer/performer pair used in the current experiment.

BLOCK_FEATURE_NAMES = [
    "ai_mean", "ai_min", "spread", "p10", "p90", "ai_ratio", "entropy",
    "avg_delta", "transitions", "longest_ai_streak", "first_ai_position",
    "tail_mean", "volatility", "autocorr", "skewness",
]


def split_into_pairs(sentences: List[str]) -> List[str]:
    """Overlapping blocks of two consecutive sentences (a lone sentence stays as is)."""
    n = len(sentences)
    if n == 0:
        return []
    if n == 1:
        return [sentences[0]]
    return [sentences[i] + " " + sentences[i + 1] for i in range(n - 1)]


def compute_block_scores(text: str, bino) -> Tuple[List[str], np.ndarray]:
    """Binoculars score of each block (NaN if the model fails, e.g. out of memory)."""
    blocks = split_into_pairs(sent_tokenize(text))
    scores = []
    for block in blocks:
        try:
            score = bino.compute_score(block)
            if isinstance(score, (list, np.ndarray)):
                score = score[0]
            scores.append(float(score))
        except RuntimeError:
            scores.append(np.nan)
    return blocks, np.array(scores)


def score_entropy(scores: np.ndarray) -> float:
    """Shannon entropy of the 10-bin histogram of block scores."""
    hist, _ = np.histogram(scores, bins=10, density=True)
    hist = hist + 1e-9
    hist = hist / hist.sum()
    return float(-np.sum(hist * np.log(hist)))


def longest_ai_streak(scores: np.ndarray, block_threshold: float) -> int:
    """Longest run of consecutive AI-like blocks."""
    max_run = current = 0
    for is_ai in scores < block_threshold:
        current = current + 1 if is_ai else 0
        max_run = max(max_run, current)
    return max_run


def first_ai_position(scores: np.ndarray, block_threshold: float) -> float:
    """Relative position (0..1) of the first AI-like block; 1.0 if there is none."""
    idx = np.where(scores < block_threshold)[0]
    return 1.0 if len(idx) == 0 else idx[0] / len(scores)


def autocorr(scores: np.ndarray) -> float:
    """Lag-1 autocorrelation of the block score sequence."""
    return 0.0 if len(scores) < 2 else float(pd.Series(scores).autocorr())


def aggregate_block_scores(scores: np.ndarray, block_threshold: float) -> dict:
    """Summarise one document's block scores using its configured threshold."""
    if block_threshold is None or not np.isfinite(float(block_threshold)):
        raise ValueError("A finite block_threshold must be provided.")
    block_threshold = float(block_threshold)
    n = len(scores)
    if n == 0:
        raise ValueError("Cannot aggregate an empty block-score sequence.")
    mean, minimum = scores.mean(), scores.min()
    diffs = np.diff(scores) if n > 1 else np.array([])
    is_ai = (scores < block_threshold).astype(int)
    std = scores.std(ddof=1) if n > 1 else 0.0

    return {
        "ai_mean": 1 - mean,
        "ai_min": 1 - minimum,
        "spread": std,
        "p10": np.percentile(scores, 10),
        "p90": np.percentile(scores, 90),
        "ai_ratio": is_ai.mean(),
        "entropy": score_entropy(scores),
        "avg_delta": np.mean(np.abs(diffs)) if n > 1 else 0.0,
        "transitions": int(np.sum(np.diff(is_ai) != 0)),
        "longest_ai_streak": longest_ai_streak(scores, block_threshold),
        "first_ai_position": first_ai_position(scores, block_threshold),
        "tail_mean": np.mean(np.sort(scores)[: max(1, int(n * 0.2))]),  # lowest 20 %
        "volatility": np.std(diffs) if n > 1 else 0.0,
        "autocorr": autocorr(scores),
        "skewness": skew(scores),
    }


def build_block_features(
    df: pd.DataFrame,
    bino,
    text_col: str = TEXT_COL,
    verbose: bool = False,
    block_threshold: float = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Score every block of every document and aggregate per `text_id`.

    Returns:
        df_features: one row per document (block features + label + linguistic
            features already present in `df`).
        df_blocks: one row per block (text_id, block_id, block_text, score).
    """
    if block_threshold is None:
        raise ValueError("block_threshold must be provided for this dataset/model pair.")
    if not np.isfinite(float(block_threshold)):
        raise ValueError("block_threshold must be a finite number.")

    block_rows, feature_rows = [], []

    for text_id, text in tqdm(zip(df["text_id"], df[text_col]), total=len(df)):
        blocks, scores = compute_block_scores(str(text), bino)
        valid = ~np.isnan(scores)
        blocks, scores = np.array(blocks)[valid], scores[valid]
        if verbose:
            print(scores)
        if len(scores) == 0:
            continue  # no valid block: the document is dropped from the features

        for block_id, (block, score) in enumerate(zip(blocks, scores)):
            block_rows.append(
                {"text_id": text_id, "block_id": block_id, "block_text": block, "score": float(score)}
            )
        feature_rows.append({
            "text_id": text_id,
            **aggregate_block_scores(scores, block_threshold=float(block_threshold)),
        })

    df_blocks = pd.DataFrame(block_rows)
    df_features = pd.DataFrame(feature_rows)

    from .linguistic_features import LINGUISTIC_FEATURE_NAMES

    keep = ["text_id", "label"] + LINGUISTIC_FEATURE_NAMES
    df_features = df_features.merge(df[keep], on="text_id")
    df_features = df_features.replace([np.inf, -np.inf], np.nan).fillna(0)
    return df_features, df_blocks
