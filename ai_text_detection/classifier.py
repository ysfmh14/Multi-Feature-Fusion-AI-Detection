"""TF-IDF + numeric features -> Random Forest, with multi-seed evaluation."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .block_features import BLOCK_FEATURE_NAMES
from .data import CLASS_NAMES, TEXT_COL
from .linguistic_features import LINGUISTIC_FEATURE_NAMES

NUMERIC_FEATURE_NAMES = BLOCK_FEATURE_NAMES + LINGUISTIC_FEATURE_NAMES

PARAM_GRID = {
    "n_estimators": [100, 200, 500],
    "max_depth": [None, 5, 10, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"],
}

# Much cheaper grid for smoke tests / quick iterations.
SMALL_PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10],
    "max_features": ["sqrt"],
}

DEFAULT_SEEDS = [42, 52, 62, 72, 82]


def build_matrices(df_train, df_test, feats_train, feats_test):
    """Stack TF-IDF and numeric features.

    The TF-IDF vectoriser is fitted on the TRAIN split only and merely applied
    to the test split, which avoids any train/test leakage.
    """
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.95, lowercase=True)
    x_tfidf_train = tfidf.fit_transform(df_train[TEXT_COL].astype(str).tolist())
    x_tfidf_test = tfidf.transform(df_test[TEXT_COL].astype(str).tolist())

    # Re-align on the documents that survived block scoring (text_id == row index).
    x_tfidf_train = x_tfidf_train[feats_train["text_id"].values]
    x_tfidf_test = x_tfidf_test[feats_test["text_id"].values]

    x_train = hstack([x_tfidf_train, csr_matrix(feats_train[NUMERIC_FEATURE_NAMES].values)])
    x_test = hstack([x_tfidf_test, csr_matrix(feats_test[NUMERIC_FEATURE_NAMES].values)])
    return x_train, x_test, feats_train["label"].values, feats_test["label"].values


def evaluate_seeds(
    x_train, y_train, x_test, y_test,
    seeds: List[int] = DEFAULT_SEEDS,
    param_grid: dict = PARAM_GRID,
    cv_folds: int = 5,
) -> Tuple[pd.DataFrame, Dict[int, np.ndarray]]:
    """Grid-search a Random Forest by CV on train, then score it on test, per seed."""
    results, confusion_matrices = [], {}
    labels = list(range(len(CLASS_NAMES)))

    for seed in seeds:
        print("=" * 70, f"\nSeed = {seed}\n" + "=" * 70)

        grid = GridSearchCV(
            estimator=RandomForestClassifier(random_state=seed, n_jobs=-1),
            param_grid=param_grid,
            cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed),
            scoring="accuracy",
            n_jobs=-1,
        )
        grid.fit(x_train, y_train)  # CV on TRAIN only
        pred = grid.best_estimator_.predict(x_test)

        report = classification_report(
            y_test, pred, labels=labels, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        )
        row = {
            "seed": seed,
            "cv_accuracy": grid.best_score_,
            "test_accuracy": accuracy_score(y_test, pred),
            "weighted_f1": f1_score(y_test, pred, average="weighted"),
        }
        for metric, key in [("precision", "precision"), ("recall", "recall"), ("f1", "f1-score")]:
            for cls in CLASS_NAMES:
                row[f"{metric}_{cls.lower().replace('-', '_')}"] = report[cls][key]
            row[f"{metric}_macro"] = report["macro avg"][key]
        results.append(row)

        cm = confusion_matrix(y_test, pred, labels=labels)
        confusion_matrices[seed] = cm

        print(f"CV accuracy   : {row['cv_accuracy']:.4f}")
        print(f"Test accuracy : {row['test_accuracy']:.4f}")
        print(f"Macro F1      : {row['f1_macro']:.4f}")
        print("Confusion matrix (rows = true, columns = predicted):")
        print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES))

    return pd.DataFrame(results), confusion_matrices


def confusion_matrices_to_frame(confusion_matrices: Dict[int, np.ndarray]) -> pd.DataFrame:
    """Long-format table (seed, true_class, predicted_class, count)."""
    rows = [
        {"seed": seed, "true_class": CLASS_NAMES[t], "predicted_class": CLASS_NAMES[p], "count": cm[t, p]}
        for seed, cm in confusion_matrices.items()
        for t in range(len(CLASS_NAMES))
        for p in range(len(CLASS_NAMES))
    ]
    return pd.DataFrame(rows)
