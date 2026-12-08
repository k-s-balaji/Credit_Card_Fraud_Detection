# Credit Card Fraud Detection

A machine learning pipeline that detects fraudulent credit card transactions on a highly imbalanced dataset (492 frauds out of 284,807 transactions), with SMOTE for class balancing, hyperparameter tuning and SHAP explanations.

## Results

Evaluated on a held-out 20% test set (stratified split).

| Metric | Optimized Random Forest |
|---|---|
| PR-AUC | 0.8737 |
| ROC-AUC | 0.9699 |
| Fraud precision | 0.83 |
| Fraud recall | 0.84 |
| Fraud F1-score | 0.83 |

On the test set (56,962 transactions, 98 frauds), the model caught 82 of 98 frauds and raised 17 false alarms.

PR-AUC is the main metric because accuracy is misleading when only 0.17% of transactions are fraud.

## Approach

1. **Data:** Kaggle Credit Card Fraud Detection dataset (`Time`, `V1`-`V28`, `Amount`, `Class`).
2. **Preprocessing:** stratified 80/20 split; `Amount` and `Time` scaled with `StandardScaler` (fit on training data only).
3. **Class imbalance:** SMOTE applied to the training data only, so no synthetic samples leak into the test set.
4. **Models:** Logistic Regression and a baseline Random Forest, then a Random Forest tuned with `RandomizedSearchCV` (SMOTE inside the pipeline, scored on PR-AUC).
5. **Evaluation:** classification report, confusion matrix, ROC and precision-recall curves.
6. **Explainability:** feature importance and SHAP summary plot.
7. **Deployment-ready:** model, scaler and feature list saved with `joblib`, plus a `predict_fraud()` function.

## Setup

```bash
pip install -r requirements.txt
```

Download `creditcard.csv` from Kaggle ("Credit Card Fraud Detection") and place it in the project folder, then run:

```bash
python main.py
```

All graphs are saved as PNG files in the `plots/` folder, and the trained model is saved in `fraud_detection_model/`.

## Project structure

| File | Purpose |
|---|---|
| `config.py` | File paths and settings |
| `data_loader.py` | Load the data, check class balance, plot amounts |
| `preprocessing.py` | Train/test split, scaling, SMOTE |
| `models.py` | Logistic Regression, Random Forest, hyperparameter search |
| `evaluate.py` | Reports, confusion matrices, ROC / PR curves, model comparison |
| `explain.py` | Feature importance and SHAP |
| `predict.py` | Save the model and predict on a new transaction |
| `utils.py` | Helper that saves each graph as a PNG |
| `main.py` | Runs all the steps in order |

## Tech stack

Python, scikit-learn, imbalanced-learn, SHAP, pandas, NumPy, Matplotlib, Seaborn
