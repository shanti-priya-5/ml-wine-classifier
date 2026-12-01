# Be ready to explain (ML project)

**What problem is this?** Supervised multi-class classification: inputs are 13 chemical measurements, output is one of 3 cultivars.

**Why a train/test split?** To measure performance on data the model has never seen. `stratify=y` keeps class proportions equal in both parts.

**Why cross-validation?** One split can be lucky. 5-fold CV trains and validates 5 times on different parts of the training data and averages. I used it to choose the model so the test set stays untouched.

**Why is the scaler inside a Pipeline?** So it is fitted only on the training part of each fold. Fitting it on all data first would leak information from validation/test data (data leakage).

**Why scale at all?** Logistic regression is sensitive to feature scale (e.g. proline is in the hundreds, hue below 2). Trees don't need it.

**Logistic regression vs random forest?** Logistic regression is a linear model that outputs class probabilities. A random forest averages many decision trees built on random subsets of data and features, which captures non-linear patterns.

**What are precision, recall, F1 and the confusion matrix?** Precision: of the wines predicted as class X, how many are X. Recall: of the real X wines, how many were found. F1: their harmonic mean. The confusion matrix shows true vs predicted counts per class.

**Why 100% test accuracy, is it suspicious?** The dataset is small (45 test rows) and classes are well separated. It shows the pipeline works, not that the model is perfect on real-world data. Different seeds can give 96 to 100%.

**What did you not do?** No hyper-parameter tuning, no external data, no deployment. The dataset comes with scikit-learn; I did not collect it.
