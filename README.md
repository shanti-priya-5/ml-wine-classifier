# Wine Cultivar Classifier (scikit-learn)

A small end-to-end **machine learning** project: train, evaluate and use a classifier that predicts which of three grape cultivars a wine comes from, using 13 chemical measurements.

**Data:** the UCI Wine dataset (178 samples, 13 numeric features, 3 classes), loaded with `sklearn.datasets.load_wine()`. It is a standard teaching dataset, small and well separated, so very high accuracy is normal and does not show the method would work on harder data.

## What it does
1. Stratified 75/25 train/test split.
2. Two candidate models, each inside a `Pipeline` with `StandardScaler`: Logistic Regression and Random Forest.
3. 5-fold stratified cross-validation on the training set to choose between them.
4. Trains the winner and evaluates it **once** on the held-out test set (accuracy, precision/recall/F1, confusion matrix).
5. Saves `artifacts/model.joblib` and `artifacts/metrics.json`; `predict.py` loads the model.

## Run it
```bash
pip install -r requirements.txt
python train.py
python predict.py --sample 0
python predict.py --values 13.2,2.77,2.51,18.5,96.0,1.04,2.9,0.57,1.55,6.2,1.17,2.82,680
pytest
```
Typical result: cross-validation accuracy about 0.98 for both models; test accuracy 0.96 to 1.00 depending on the split and library version.

## Limits
Tiny dataset, one split, no hyper-parameter tuning, no deployment. A next step would be a small Flask page that calls `predict.py`.
