# Banking Fraud Detection

Classifies fraudulent bank transactions in a highly imbalanced dataset
(10,000 transactions, 1.7% fraud).

## Method
- Stratified 80/20 train/test split
- Pipelines for imputation, scaling and one-hot encoding
- Compared logistic regression and decision trees
- Compared class weighting with SMOTENC (training folds only)
- Tuned with 5-fold GridSearchCV using average precision
- Decision threshold chosen from training data

Best model: logistic regression with class weighting.

## Test results
| Metric | Score |
|---|---|
| ROC-AUC | 0.74 |
| Average precision | 0.085 |
| Recall (fraud) | 0.29 |
| Precision (fraud) | 0.09 |

## Limitations
- Performance is weak: most fraud cases are missed and most alerts are false.
- The test set has only 34 fraud cases, so scores may vary a lot.
- Changes were made after seeing earlier test results, so scores may be optimistic.

## How to run
Place `bank_fraud_detection.csv` in the project folder, then:

```
pip install -r requirements.txt
python fraud_detection.py
```

## Data
Source: [Kaggle]
