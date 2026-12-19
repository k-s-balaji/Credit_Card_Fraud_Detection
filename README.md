# Credit Card Fraud Detection

A machine learning pipeline for detecting fraudulent transactions in highly imbalanced data. After removing 1,081 duplicate rows, 473 of 283,726 transactions (0.167%) are fraud.

The project compares **class weighting** and **SMOTE** across Logistic Regression, Random Forest, XGBoost and LightGBM. It selects the decision threshold from out-of-fold predictions and explains model behaviour with SHAP.

## Highlights

The final model is a tuned Random Forest trained with SMOTE. On the held-out test set at the tuned threshold (0.5459):

| PR-AUC | ROC-AUC | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.8171 | 0.9684 | 0.91 | 0.75 | 0.82 |

The model caught 71 of 95 frauds and raised 7 false alarms among 56,651 legitimate transactions.

## Methodology

1. **Data:** Kaggle Credit Card Fraud Detection dataset (`Time`, `V1`–`V28`, `Amount`, `Class`) with no missing values.
2. **Duplicates:** 1,081 duplicate rows (19 of them fraud) are removed before splitting, so an identical transaction cannot appear in both the training and test sets.
3. **Split:** Stratified 80/20 train-test split.
4. **Preprocessing:** `Amount` and `Time` are standardised. The scaler and SMOTE are fitted inside each cross-validation fold to prevent data leakage.
5. **Class imbalance:** Class weighting (`class_weight="balanced"`, `scale_pos_weight=599.48`) is compared with SMOTE.
6. **Model selection:** 5-fold stratified cross-validation, followed by `RandomizedSearchCV` on the best model.
7. **Threshold selection:** Out-of-fold predictions are used to find the F1-optimal threshold without using the test set.
8. **Explainability:** Feature importance and SHAP summary plots.

**PR-AUC is the primary metric.** Accuracy and ROC-AUC can look strong on imbalanced data even when precision is poor.

## Results

### Cross-validation (PR-AUC)

| Model | Class weighting | SMOTE |
| --- | ---: | ---: |
| **Random Forest** | 0.8372 ± 0.0342 | **0.8385 ± 0.0293** |
| XGBoost | 0.8352 ± 0.0254 | 0.8242 ± 0.0303 |
| LightGBM | 0.6213 ± 0.0882 | 0.8028 ± 0.0392 |
| Logistic Regression | 0.7541 ± 0.0267 | 0.7523 ± 0.0273 |

Both methods performed similarly for Random Forest, XGBoost and Logistic Regression. SMOTE gave a clear improvement only for LightGBM.

### Test set (threshold 0.50, before tuning)

The test set contains 56,746 transactions, including 95 frauds.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest (weighted) | 0.9335 | 0.8108 | **0.9583** | 0.7263 | 0.8263 |
| **Random Forest (SMOTE)** | 0.9608 | 0.8104 | 0.9125 | 0.7684 | **0.8343** |
| XGBoost (weighted) | 0.9723 | 0.8069 | 0.6179 | 0.8000 | 0.6972 |
| XGBoost (SMOTE) | 0.9737 | 0.7947 | 0.2400 | 0.8211 | 0.3714 |
| LightGBM (SMOTE) | 0.9502 | 0.7789 | 0.5802 | 0.8000 | 0.6726 |
| Logistic Regression (SMOTE) | 0.9619 | 0.6769 | 0.0530 | 0.8737 | 0.1000 |
| Logistic Regression (weighted) | 0.9658 | 0.6719 | 0.0562 | 0.8737 | 0.1057 |
| LightGBM (weighted) | 0.8640 | 0.0858 | 0.1028 | 0.7684 | 0.1814 |

![Model comparison](plots/model_comparison.png)

![ROC and precision-recall curves](plots/roc_pr_curves.png)

### Tuned model: Random Forest (SMOTE)

- **Search:** 15 trials, 5-fold stratified CV, PR-AUC scoring
- **Best parameters:** `n_estimators=300`, `max_depth=None`, `max_features='sqrt'`, `min_samples_leaf=2`, `min_samples_split=4`
- **Best CV PR-AUC:** 0.8438 (0.8385 before tuning)
- **Test ROC-AUC / PR-AUC:** 0.9684 / 0.8171

| Threshold | Selection | Precision | Recall | F1 | Frauds caught (of 95) | False alarms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.5000 | Default | 0.90 | 0.76 | 0.82 | 72 | 8 |
| 0.5459 | Best out-of-fold F1 (0.8607) | 0.91 | 0.75 | 0.82 | 71 | 7 |

On the test set, the two thresholds perform almost identically. With only 95 frauds, one transaction changes recall by about one percentage point, so the difference is within noise.

![Threshold tuning](plots/threshold_tuning.png)

![Confusion matrices](plots/confusion_matrices.png)

## Explainability

The most influential features are `V14`, `V12`, `V10`, `V4`, `V17` and `V11`. These are anonymised components, so they have no direct business interpretation.

![SHAP summary](plots/shap_summary.png)

## Limitations

- Recall is 0.75, so about one in four frauds in the test set is missed.
- The test set has only 95 frauds, so small differences between models are not statistically meaningful.
- Tuning improved cross-validation PR-AUC only slightly (0.8385 to 0.8438).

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

The full run is slow on a low-end laptop because of the 75-fit tuning step. Lower `N_ITER` and `CV_SPLITS` in `config.py` for a faster, approximate run.

## Project structure

| File | Purpose |
| --- | --- |
| `config.py` | Paths, CV splits, search iterations and model settings |
| `data_loader.py` | Data loading, duplicate removal, class balance check and amount plots |
| `preprocessing.py` | Train-test split and preprocessor |
| `models.py` | Model pipelines, tuning and threshold search |
| `evaluate.py` | Reports, confusion matrices, curves and model comparison |
| `explain.py` | Feature importance and SHAP plots |
| `predict.py` | Saving, loading and prediction |
| `utils.py` | Plot-saving helper |
| `main.py` | Runs the full pipeline |

## Tech stack

Python, pandas, NumPy, SciPy, scikit-learn, imbalanced-learn, XGBoost, LightGBM, SHAP, Matplotlib, Seaborn, joblib