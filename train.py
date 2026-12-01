"""Train and compare two classifiers on the UCI Wine dataset (built into scikit-learn).

Task: given 13 chemical measurements of a wine, predict which of 3 grape cultivars it came from.

Steps: load data -> stratified train/test split -> pipeline (scale + model)
       -> 5-fold cross-validation on the training set -> pick the best model
       -> evaluate ONCE on the untouched test set -> save model + metrics.

Run:  python train.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
OUT = Path("artifacts")


def build_models():
    """Two candidate models. Scaling is inside the Pipeline so it is fit on training folds only."""
    return {
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]),
        "random_forest": Pipeline([
            ("scale", StandardScaler()),   # not needed by trees, kept so both pipelines look alike
            ("model", RandomForestClassifier(n_estimators=200, random_state=SEED)),
        ]),
    }


def train(out_dir: Path = OUT) -> dict:
    data = load_wine()
    X, y = data.data, data.target

    # stratify keeps the class proportions the same in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = {}
    models = build_models()
    for name, pipe in models.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        cv_scores[name] = {"mean": round(float(scores.mean()), 4), "std": round(float(scores.std()), 4)}
        print(f"{name:20s} CV accuracy = {scores.mean():.3f} +/- {scores.std():.3f}")

    best_name = max(cv_scores, key=lambda n: cv_scores[n]["mean"])
    best = models[best_name].fit(X_train, y_train)
    print(f"\nBest by cross-validation: {best_name}")

    # The test set is used exactly once, to report the final number
    pred = best.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print(f"Test accuracy: {acc:.3f}\n")
    print(classification_report(y_test, pred, target_names=data.target_names))
    cm = confusion_matrix(y_test, pred)
    print("Confusion matrix (rows = true, columns = predicted):")
    print(cm)

    out_dir.mkdir(exist_ok=True)
    joblib.dump({"model": best, "features": list(data.feature_names),
                 "classes": list(data.target_names)}, out_dir / "model.joblib")
    metrics = {
        "dataset": "UCI Wine (sklearn.datasets.load_wine)",
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "cv_accuracy": cv_scores, "best_model": best_name,
        "test_accuracy": round(float(acc), 4),
        "confusion_matrix": cm.tolist(),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved {out_dir/'model.joblib'} and {out_dir/'metrics.json'}")
    return metrics


if __name__ == "__main__":
    train()
