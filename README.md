# Credit Card Fraud Detection

A machine learning pipeline for detecting fraudulent transactions in highly imbalanced data, where only 492 of 284,807 transactions (0.173%) are fraud.

The project compares **class weighting** and **SMOTE** across Logistic Regression, Random Forest, XGBoost and LightGBM. It selects the decision threshold from out-of-fold predictions and explains model behaviour with SHAP.

## Highlights

The final model is a tuned, class-weighted Random Forest. On the held-out test set at the default threshold:

| PR-AUC | ROC-AUC | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.8671 | 0.9743 | 0.88 | 0.83 | 0.85 |

## Methodology

1. **Data:** Kaggle Credit Card Fraud Detection dataset (`Time`, `V1`–`V28`, `Amount`, `Class`) with no missing values.
2. **Split:** Stratified 80/20 train-test split.
3. **Preprocessing:** `Amount` and `Time` are standardised. The scaler and SMOTE are fitted inside each cross-validation fold to prevent data leakage.
4. **Class imbalance:** Class weighting (`class_weight="balanced"`, `scale_pos_weight=577.29`) is compared with SMOTE.
5. **Model selection:** 5-fold stratified cross-validation, followed by `RandomizedSearchCV` on the best model.
6. **Threshold selection:** Out-of-fold predictions are used to find the F1-optimal threshold without using the test set.
7. **Explainability:** Feature importance and SHAP summary plots.

**PR-AUC is the primary metric.** Accuracy and ROC-AUC can look strong on imbalanced data even when precision is poor.

## Results

### Cross-validation (PR-AUC)

| Model | Class weighting | SMOTE |
| --- | ---: | ---: |
| **Random Forest** | **0.8417 ± 0.0259** | 0.8402 ± 0.0209 |
| XGBoost | 0.8193 ± 0.0166 | 0.8297 ± 0.0322 |
| LightGBM | 0.6173 ± 0.1287 | 0.8097 ± 0.0477 |
| Logistic Regression | 0.7568 ± 0.0517 | 0.7532 ± 0.0497 |

Both methods performed similarly for Random Forest, XGBoost and Logistic Regression. SMOTE gave a clear improvement only for LightGBM.

### Test set (threshold 0.50, before tuning)

The test set contains 56,962 transactions, including 98 frauds.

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

![Model comparison](plots/model_comparison.png)

![ROC and precision-recall curves](plots/roc_pr_curves.png)

### Tuned model: Random Forest (weighted)

- **Search:** 15 trials, 5-fold stratified CV, PR-AUC scoring
- **Best parameters:** `n_estimators=300`, `max_depth=None`, `max_features='sqrt'`, `min_samples_leaf=2`, `min_samples_split=4`
- **Best CV PR-AUC:** 0.8453

| Threshold | Selection | Precision | Recall | F1 | Frauds caught (of 98) | False alarms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.5000 | Default | 0.88 | 0.83 | 0.85 | 81 | 11 |
| 0.3795 | Best out-of-fold F1 (0.8470) | 0.83 | 0.84 | 0.83 | 82 | 17 |

On the test set, the lower threshold catches one more fraud but adds six false alarms. The better choice depends on the relative cost of each error.

![Threshold tuning](plots/threshold_tuning.png)

![Confusion matrices](plots/confusion_matrices.png)

## Explainability

The most influential features are `V14`, `V4`, `V12`, `V10`, `V17` and `V11`. These are anonymised components, so they have no direct business interpretation.

![SHAP summary](plots/shap_summary.png)

## Getting started

1. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Download `creditcard.csv` from Kaggle ("Credit Card Fraud Detection") and place it in the project folder.

3. Run the pipeline:

   ```bash
   python main.py
   ```

Plots are saved to `plots/`. The inference bundle is saved to `fraud_detection_model/fraud_pipeline.joblib` and contains the preprocessor, model, tuned threshold and column order. Use `predict_fraud()` to score new transactions.

## Project structure

| File | Purpose |
| --- | --- |
| `config.py` | Paths, CV splits, search iterations and model settings |
| `data_loader.py` | Data loading, class balance check and amount plots |
| `preprocessing.py` | Train-test split and preprocessor |
| `models.py` | Model pipelines, tuning and threshold search |
| `evaluate.py` | Reports, confusion matrices, curves and model comparison |
| `explain.py` | Feature importance and SHAP plots |
| `predict.py` | Saving, loading and prediction |
| `utils.py` | Plot-saving helper |
| `main.py` | Runs the full pipeline |

## Tech stack

Python, pandas, NumPy, SciPy, scikit-learn, imbalanced-learn, XGBoost, LightGBM, SHAP, Matplotlib, Seaborn, joblib
