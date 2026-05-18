"""Train, evaluate, and persist churn models."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    add_derived_features,
    build_preprocessor,
    split_features_target,
)

MODELS: dict[str, Any] = {
    "logistic_regression": LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced"),
    "random_forest": RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42),
    "gradient_boosting": GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42),
}

MODELS_DIR = Path(__file__).parent.parent / "models"


def train(csv_path: str = "data/churn_raw.csv") -> None:
    MODELS_DIR.mkdir(exist_ok=True)

    print("Loading data ...")
    df = pd.read_csv(csv_path)
    df = add_derived_features(df)

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print(f"Train: {len(X_train):,}  Test: {len(X_test):,}  Churn rate: {y.mean():.1%}\n")

    results: dict[str, dict] = {}
    best_auc, best_name, best_pipe = 0.0, "", None

    for name, clf in MODELS.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", clf),
        ])

        cv_aucs = cross_val_score(
            pipe, X_train, y_train,
            cv=StratifiedKFold(5, shuffle=True, random_state=42),
            scoring="roc_auc",
            n_jobs=-1,
        )

        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = pipe.predict(X_test)

        test_auc = roc_auc_score(y_test, y_prob)
        test_ap  = average_precision_score(y_test, y_prob)

        results[name] = {
            "cv_auc_mean": round(float(cv_aucs.mean()), 4),
            "cv_auc_std":  round(float(cv_aucs.std()), 4),
            "test_auc":    round(test_auc, 4),
            "test_ap":     round(test_ap, 4),
        }

        print(f"{name}")
        print(f"  CV AUC : {cv_aucs.mean():.4f} ± {cv_aucs.std():.4f}")
        print(f"  Test AUC: {test_auc:.4f}   AP: {test_ap:.4f}")
        print(classification_report(y_test, y_pred, target_names=["Stay", "Churn"], digits=3))

        with open(MODELS_DIR / f"{name}.pkl", "wb") as f:
            pickle.dump(pipe, f)

        if test_auc > best_auc:
            best_auc, best_name, best_pipe = test_auc, name, pipe

    # save best model alias
    with open(MODELS_DIR / "best_model.pkl", "wb") as f:
        pickle.dump(best_pipe, f)

    results["best_model"] = best_name
    (MODELS_DIR / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nBest model: {best_name}  (AUC {best_auc:.4f})")
    print(f"Saved to {MODELS_DIR}/")


if __name__ == "__main__":
    train()
