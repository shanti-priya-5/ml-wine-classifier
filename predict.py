"""Predict the cultivar of a wine from its 13 measurements.

Examples
  python predict.py --sample 0            # use row 0 of the dataset
  python predict.py --values 13.2,2.77,2.51,18.5,96.0,1.04,2.9,0.57,1.55,6.2,1.17,2.82,680
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_wine


def load(path: Path = Path("artifacts/model.joblib")):
    if not path.exists():
        raise SystemExit("No model found. Run `python train.py` first.")
    return joblib.load(path)


def predict(bundle, values):
    x = np.asarray(values, dtype=float).reshape(1, -1)
    if x.shape[1] != len(bundle["features"]):
        raise ValueError(f"Expected {len(bundle['features'])} values, got {x.shape[1]}")
    model = bundle["model"]
    proba = model.predict_proba(x)[0]
    idx = int(np.argmax(proba))
    return bundle["classes"][idx], float(proba[idx])


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--sample", type=int, help="row number of the built-in dataset")
    g.add_argument("--values", help="13 comma-separated numbers in the order of the feature list")
    args = p.parse_args()

    bundle = load()
    if args.sample is not None:
        data = load_wine()
        values, truth = data.data[args.sample], data.target_names[data.target[args.sample]]
        print(f"True class of row {args.sample}: {truth}")
    else:
        values = [float(v) for v in args.values.split(",")]
    label, confidence = predict(bundle, values)
    print(f"Predicted: {label} (confidence {confidence:.0%})")


if __name__ == "__main__":
    main()
