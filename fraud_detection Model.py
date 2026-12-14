import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Load data (keep the CSV in the same folder as this script)
df = pd.read_csv("bank_fraud_detection.csv")
print(df.shape, "Fraud rate:", df["is_fraud"].mean())

# transaction_id is only a row label, so it must not be a feature
X = df.drop(columns=["is_fraud", "transaction_id"])
y = df["is_fraud"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=50, stratify=y)

binary = ["location_mismatch", "international_transaction", "card_present", "device_change"]
text = ["merchant_category", "transaction_type"]
numeric = [c for c in X.columns if c not in binary + text]

# Impute and scale first; SMOTENC needs to know which columns are categorical
prepare = ColumnTransformer([
    ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric),
    ("categorical", SimpleImputer(strategy="most_frequent"), binary + text),
])
is_cat = list(range(len(numeric), len(numeric) + len(binary + text)))
encode = ColumnTransformer(
    [("onehot", OneHotEncoder(handle_unknown="ignore"), is_cat)], remainder="passthrough")

# Resampling sits inside the pipeline, so it only ever touches training folds
model = ImbPipeline([
    ("prepare", prepare),
    ("resample", "passthrough"),
    ("encode", encode),
    ("classifier", LogisticRegression()),
])
smote = SMOTENC(categorical_features=is_cat, random_state=50)
grid = []
for sampler, weight in [("passthrough", "balanced"), (smote, None)]:
    grid.append({"resample": [sampler],
                 "classifier": [LogisticRegression(max_iter=2000, class_weight=weight)],
                 "classifier__C": [0.01, 0.1, 1, 10]})
    grid.append({"resample": [sampler],
                 "classifier": [DecisionTreeClassifier(class_weight=weight, random_state=50)],
                 "classifier__max_depth": [2, 3, 5, 10],
                 "classifier__min_samples_leaf": [1, 25, 50]})

# Choose model and imbalance method by cross-validation on training data only
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=50)
search = GridSearchCV(model, grid, cv=cv, scoring="average_precision", n_jobs=-1)
search.fit(X_train, y_train)
print("Best parameters:", search.best_params_)
print("CV average precision:", search.best_score_)
best = search.best_estimator_

# Pick the threshold (best F1) from out-of-fold training predictions, not the test set
oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
precision, recall, thresholds = precision_recall_curve(y_train, oof)
f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
threshold = thresholds[np.argmax(f1[:-1])]
print("Threshold:", threshold)

# Final evaluation on the untouched test set
proba = best.predict_proba(X_test)[:, 1]
pred = (proba >= threshold).astype(int)
print("Accuracy:", accuracy_score(y_test, pred))
print("ROC-AUC:", roc_auc_score(y_test, proba))
print("Average precision:", average_precision_score(y_test, proba))
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, digits=3))

precision, recall, _ = precision_recall_curve(y_test, proba)
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.savefig("precision_recall_curve.png", dpi=150)
plt.show()
