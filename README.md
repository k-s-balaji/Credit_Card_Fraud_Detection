# Credit Card Fraud Detection

A leak-free machine learning pipeline that detects fraudulent credit card transactions on a highly imbalanced dataset (492 frauds out of 284,807 transactions, 0.173%), comparing **class weighting vs. SMOTE** across **Logistic Regression, Random Forest, XGBoost, and LightGBM**, with out-of-fold threshold tuning and SHAP explanations.

## Results

### 1. Cross-Validation: Class Weighting vs. SMOTE (5-Fold Stratified CV)

Scaling (`ColumnTransformer` + `StandardScaler`) and SMOTE are fit **inside each CV fold** so no validation data leaks.

| Model | Weighted CV PR-AUC | SMOTE CV PR-AUC |
| --- | ---: | ---: |
| **Random Forest** | **0.8417 ± 0.0259** | 0.8402 ± 0.0209 |
| XGBoost | 0.8193 ± 0.0166 | 0.8297 ± 0.0322 |
| LightGBM | 0.6173 ± 0.1287 | 0.8097 ± 0.0477 |
| Logistic Regression | 0.7568 ± 0.0517 | 0.7532 ± 0.0497 |

Class weighting (`class_weight="balanced"`) outperformed SMOTE for **Random Forest** and **Logistic Regression** without generating synthetic samples, while SMOTE stabilized **LightGBM** and slightly improved **XGBoost**.

### 2. Test-Set Comparison (Default 0.50 Threshold)

Evaluated on a held-out 20% stratified test set (56,962 transactions, 98 frauds).

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest (SMOTE) | 0.9791 | 0.8603 | 0.8421 | 0.8163 | 0.8290 |
| **Random Forest (weighted)** | 0.9620 | 0.8554 | **0.9398** | 0.7959 | **0.8619** |
| XGBoost (weighted) | 0.9771 | 0.8528 | 0.5217 | 0.8571 | 0.6486 |
| XGBoost (SMOTE) | 0.9751 | 0.8288 | 0.2397 | 0.8878 | 0.3774 |
| LightGBM (SMOTE) | 0.9792 | 0.7911 | 0.4971 | 0.8878 | 0.6374 |
| Logistic Regression (SMOTE) | 0.9699 | 0.7249 | 0.0580 | 0.9184 | 0.1092 |
| Logistic Regression (weighted) | 0.9722 | 0.7159 | 0.0610 | 0.9184 | 0.1144 |
| LightGBM (weighted) | 0.8863 | 0.0654 | 0.0736 | 0.8163 | 0.1350 |

PR-AUC is the main metric because accuracy and ROC-AUC are misleading when only 0.173% of transactions are fraud (for example, Logistic Regression hits `0.97+` ROC-AUC yet only `~6%` precision at `0.50`).




### 3. Tuned Winning Model: Random Forest (weighted)

Tuned with `RandomizedSearchCV` (5-fold Stratified CV, 15 trials, PR-AUC scoring):
- **Best parameters:** `n_estimators=300`, `max_depth=None`, `max_features='sqrt'`, `min_samples_leaf=2`, `min_samples_split=4`
- **Best CV PR-AUC:** `0.8453`
- **Test PR-AUC:** `0.8671` | **Test ROC-AUC:** `0.9743`

| Threshold | Source | Precision | Recall | F1 | Frauds Caught (of 98) | False Alarms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `0.5000` | Default | **0.88** | 0.83 | **0.85** | 81 | **11** |
| `0.3795` | OOF max-F1 (`0.8470`) | 0.83 | **0.84** | 0.83 | **82** | 17 |




Lowering the cutoff from `0.50` to `0.3795` (selected strictly on out-of-fold training predictions) catches 1 additional fraud at the cost of 6 extra false alarms.

## Explainability

Top contributing features: `V14`, `V4`, `V12`, `V10`, `V17`, and `V11`.




## Approach

1. **Data:** Kaggle Credit Card Fraud Detection dataset (`Time`, `V1`–`V28`, `Amount`, `Class`), zero missing values.
2. **Preprocessing:** Stratified 80/20 split; `Amount` and `Time` scaled with `ColumnTransformer` + `StandardScaler` fit **inside** each CV pipeline to avoid fold leakage.
3. **Class imbalance:** Compared class weighting (`class_weight="balanced"`, `scale_pos_weight=577.29`) vs. SMOTE across 4 model families.
4. **Models & tuning:** Logistic Regression, Random Forest, XGBoost, and LightGBM evaluated with 5-fold Stratified K-Fold CV; winning pipeline tuned with `RandomizedSearchCV` scored on PR-AUC.
5. **Threshold tuning:** Out-of-fold (`cross_val_predict`) sweep to find the F1-optimal decision threshold without touching the test set.
6. **Explainability:** Feature importance (with linear coefficient fallback) and SHAP `TreeExplainer` summary plot.
7. **Deployment-ready:** Saves a single SMOTE-free inference bundle (`fraud_detection_model/fraud_pipeline.joblib`) containing the preprocessor, model, tuned threshold, and column order, plus `predict_fraud()`.

## Setup

```bash
pip install -r requirements.txt
```

Download `creditcard.csv` from Kaggle ("Credit Card Fraud Detection") and place it in the project folder, then run:

```bash
python main.py
```

All graphs are saved as PNG files in `plots/`, and the trained inference bundle is saved to `fraud_detection_model/fraud_pipeline.joblib`.

## Project structure

| File | Purpose |
| --- | --- |
| `config.py` | File paths, CV splits, search iterations, and model settings |
| `data_loader.py` | Load the data, check class balance, plot amounts |
| `preprocessing.py` | Stratified train/test split and `ColumnTransformer` preprocessor |
| `models.py` | Weighted vs. SMOTE pipelines (LR, RF, XGBoost, LightGBM), tuning, OOF threshold search |
| `evaluate.py` | Reports, confusion matrices, ROC / PR curves, threshold curve, model comparison |
| `explain.py` | Feature importance and multi-model SHAP summary plot |
| `predict.py` | Save/load the single `.joblib` inference bundle and predict on a new transaction |
| `utils.py` | Helper that saves each graph as a PNG |
| `main.py` | Runs all the steps in order |

## Tech stack

Python, scikit-learn, imbalanced-learn, XGBoost, LightGBM, SHAP, pandas, NumPy, SciPy, Matplotlib, Seaborn, joblib
