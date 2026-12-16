"""End-to-end pipeline: configurable Binoculars features -> Random Forest evaluation.

Example:
    python scripts/train.py --train data/train.xlsx --test data/test.xlsx \
        --dataset-name MedAID-ML --model-pair gemma3-4b --output-dir outputs
"""

import argparse
import hashlib
import json
import os
import sys

import nltk
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ai_text_detection.binoculars import Binoculars  # noqa: E402
from ai_text_detection.block_features import build_block_features  # noqa: E402
from ai_text_detection.classifier import (  # noqa: E402
    DEFAULT_SEEDS, PARAM_GRID, SMALL_PARAM_GRID,
    build_matrices, confusion_matrices_to_frame, evaluate_seeds,
)
from ai_text_detection.data import TEXT_COL, load_dataset  # noqa: E402
from ai_text_detection.linguistic_features import add_text_features  # noqa: E402


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_PAIR_CONFIG = os.path.join(REPO_ROOT, "configs", "model_pairs.json")
DEFAULT_THRESHOLD_CONFIG = os.path.join(REPO_ROOT, "configs", "binoculars_thresholds.json")


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_model_pair(args):
    """Resolve a named pair, with explicit observer/performer IDs taking priority."""
    pairs = load_json(args.model_pairs_config) if os.path.isfile(args.model_pairs_config) else {}
    pair = pairs.get("pairs", {}).get(args.model_pair, {}) if args.model_pair else {}

    observer = args.observer or pair.get("observer")
    performer = args.performer or pair.get("performer")
    if not observer or not performer:
        raise ValueError(
            "Model pair is incomplete. Use --model-pair with a configured alias, "
            "or provide both --observer and --performer."
        )
    return observer, performer


def resolve_thresholds(config_path, dataset_name, observer, performer,
                       threshold_override=None, block_threshold_override=None):
    """Load dataset/pair-specific thresholds; CLI overrides take precedence."""
    config = load_json(config_path)
    pair_key = f"{observer}||{performer}"
    try:
        pair_config = config["datasets"][dataset_name]["pairs"][pair_key]
    except KeyError:
        pair_config = {}

    threshold = threshold_override
    if threshold is None:
        threshold = pair_config.get("binoculars_threshold")

    block_threshold = block_threshold_override
    if block_threshold is None:
        block_threshold = pair_config.get("block_threshold")

    missing = []
    if threshold is None:
        missing.append("binoculars_threshold")
    if block_threshold is None:
        missing.append("block_threshold")
    if missing:
        raise ValueError(
            "Missing threshold(s): " + ", ".join(missing) + ". Configure them in "
            f"{config_path} for dataset '{dataset_name}' and pair '{pair_key}', "
            "or pass the corresponding command-line override(s)."
        )

    threshold, block_threshold = float(threshold), float(block_threshold)
    if not np.isfinite(threshold) or not np.isfinite(block_threshold):
        raise ValueError("Both thresholds must be finite numeric values.")
    return threshold, block_threshold


def _cache_key(dataset_name, observer, performer, threshold, block_threshold,
               max_tokens, df):
    """Build a cache identity that changes with data and experiment settings."""
    data_hash = hashlib.sha256(
        pd.util.hash_pandas_object(df[[TEXT_COL, "label"]], index=False).values.tobytes()
    ).hexdigest()[:12]
    payload = {
        "dataset": dataset_name,
        "observer": observer,
        "performer": performer,
        "binoculars_threshold": threshold,
        "block_threshold": block_threshold,
        "max_tokens": max_tokens,
        "data_hash": data_hash,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def get_features(df, split_name, bino, cache_dir, block_threshold,
                 cache_identity):
    """Compute/load document features in an experiment-specific cache folder."""
    experiment_cache = os.path.join(cache_dir, cache_identity) if cache_dir else None
    cache_path = (
        os.path.join(experiment_cache, f"features_{split_name}.csv")
        if experiment_cache else None
    )
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached {split_name} features from {cache_path}")
        return pd.read_csv(cache_path)

    df_features, df_blocks = build_block_features(
        df, bino, block_threshold=block_threshold
    )
    if experiment_cache:
        os.makedirs(experiment_cache, exist_ok=True)
        df_features.to_csv(cache_path, index=False)
        df_blocks.to_csv(
            os.path.join(experiment_cache, f"blocks_{split_name}.csv"), index=False
        )
    return df_features


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--train", required=True, help="Training CSV/XLSX with text and label columns.")
    parser.add_argument("--test", required=True, help="Test CSV/XLSX with text and label columns.")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--cache-dir", default="cache", help="Cache root; set to '' to disable caching.")
    parser.add_argument("--dataset-name", default=None,
                         help="Dataset key in the threshold JSON (defaults to the training filename stem).")
    parser.add_argument("--model-pair", default=None,
                         help="Optional alias from configs/model_pairs.json, e.g. falcon-7b or gemma3-4b.")
    parser.add_argument("--model-pairs-config", default=DEFAULT_PAIR_CONFIG)
    parser.add_argument("--observer", default=None, help="Observer model ID/path; overrides the pair alias.")
    parser.add_argument("--performer", default=None, help="Performer model ID/path; overrides the pair alias.")
    parser.add_argument("--threshold-config", default=DEFAULT_THRESHOLD_CONFIG)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override the dataset/pair Binoculars decision threshold.")
    parser.add_argument("--block-threshold", type=float, default=None,
                        help="Override the dataset/pair AI-like block threshold.")
    parser.add_argument("--max-tokens", type=int, default=512, help="Maximum tokens per block.")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--small-grid", action="store_true", help="Use a reduced hyperparameter grid.")
    args = parser.parse_args()

    dataset_name = args.dataset_name or os.path.splitext(os.path.basename(args.train))[0]
    observer, performer = resolve_model_pair(args)
    threshold, block_threshold = resolve_thresholds(
        args.threshold_config, dataset_name, observer, performer,
        threshold_override=args.threshold,
        block_threshold_override=args.block_threshold,
    )

    print(f"Dataset: {dataset_name}")
    print(f"Observer: {observer}")
    print(f"Performer: {performer}")
    print(f"Binoculars threshold: {threshold}")
    print(f"Block threshold: {block_threshold}")

    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

    df_train, df_test = load_dataset(args.train), load_dataset(args.test)
    print(f"Train: {len(df_train)} documents\n{df_train['label'].value_counts().sort_index()}")
    print(f"Test : {len(df_test)} documents\n{df_test['label'].value_counts().sort_index()}")

    df_train, df_test = add_text_features(df_train), add_text_features(df_test)

    bino = Binoculars(
        observer_name_or_path=observer,
        performer_name_or_path=performer,
        threshold=threshold,
        max_token_observed=args.max_tokens,
    )

    cache_identity = _cache_key(
        dataset_name, observer, performer, threshold, block_threshold,
        args.max_tokens, df_train,
    )
    # Include the test split in the identity too, so changed test data cannot
    # accidentally reuse an old cached test-feature file.
    test_hash = hashlib.sha256(
        pd.util.hash_pandas_object(df_test[[TEXT_COL, "label"]], index=False).values.tobytes()
    ).hexdigest()[:12]
    cache_identity = f"{cache_identity}_{test_hash}"

    feats_train = get_features(
        df_train, "train", bino, args.cache_dir, block_threshold, cache_identity
    )
    feats_test = get_features(
        df_test, "test", bino, args.cache_dir, block_threshold, cache_identity
    )

    x_train, x_test, y_train, y_test = build_matrices(
        df_train, df_test, feats_train, feats_test
    )
    results_df, cms = evaluate_seeds(
        x_train, y_train, x_test, y_test,
        seeds=args.seeds,
        param_grid=SMALL_PARAM_GRID if args.small_grid else PARAM_GRID,
    )

    print("\n" + "=" * 70 + "\nMEAN +/- STD over seeds\n" + "=" * 70)
    for col in results_df.columns.drop("seed"):
        print(f"{col:25s}: {results_df[col].mean():.4f} +/- {results_df[col].std():.4f}")

    os.makedirs(args.output_dir, exist_ok=True)
    results_df.to_csv(os.path.join(args.output_dir, "rf_multi_seed_results.csv"), index=False)
    confusion_matrices_to_frame(cms).to_csv(
        os.path.join(args.output_dir, "rf_test_confusion_matrices.csv"), index=False
    )
    print(f"\nSaved results to {args.output_dir}/")


if __name__ == "__main__":
    main()
