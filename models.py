"""Step 3: compare weighted vs SMOTE models (LR, RF, XGBoost, LightGBM), tune winner, and pick threshold."""
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform, loguniform
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict, RandomizedSearchCV
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from config import RANDOM_STATE, CV_SPLITS, N_ITER
from preprocessing import build_preprocessor


def get_cv():
    return StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def _make_pipeline(estimator, use_smote):
    """Build a leak-free pipeline with preprocessing inside every CV fold."""
    if use_smote:
        return ImbPipeline([
            ("prep", build_preprocessor()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("model", estimator),
        ])
    return SklearnPipeline([
        ("prep", build_preprocessor()),
        ("model", estimator),
    ])


def build_candidates(scale_pos_weight):
    """Return 8 candidate pipelines: 4 model families x (class weights vs SMOTE)."""
    return {
        "Logistic Regression (weighted)": _make_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
            use_smote=False,
        ),
        "Logistic Regression (SMOTE)": _make_pipeline(
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            use_smote=True,
        ),
        "Random Forest (weighted)": _make_pipeline(
            RandomForestClassifier(
                n_estimators=100, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
            ),
            use_smote=False,
        ),
        "Random Forest (SMOTE)": _make_pipeline(
            RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
            use_smote=True,
        ),
        "XGBoost (weighted)": _make_pipeline(
            XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            use_smote=False,
        ),
        "XGBoost (SMOTE)": _make_pipeline(
            XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                eval_metric="aucpr",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            use_smote=True,
        ),
        "LightGBM (weighted)": _make_pipeline(
            LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                scale_pos_weight=scale_pos_weight,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=-1,
            ),
            use_smote=False,
        ),
        "LightGBM (SMOTE)": _make_pipeline(
            LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=-1,
            ),
            use_smote=True,
        ),
    }


def evaluate_candidates_cv(candidates, X_train, y_train):
    """Score every candidate on PR-AUC using Stratified K-Fold CV."""
    cv = get_cv()
    rows = []
    for name, pipe in candidates.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=1)
        rows.append({
            "Model": name,
            "CV PR-AUC (mean)": round(scores.mean(), 4),
            "CV PR-AUC (std)": round(scores.std(), 4),
        })
        print(f"{name:32s} | CV PR-AUC: {scores.mean():.4f} +/- {scores.std():.4f}")

    summary = pd.DataFrame(rows).sort_values("CV PR-AUC (mean)", ascending=False).reset_index(drop=True)
    best_name = summary.loc[0, "Model"]
    print(f"\nTop CV model: {best_name}")
    return summary, best_name


def _param_grid_for(model_name):
    """Return a targeted hyperparameter distribution for the winning model family."""
    if model_name.startswith("Logistic Regression"):
        return {"model__C": loguniform(1e-3, 100)}
    if model_name.startswith("Random Forest"):
        return {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [8, 12, 16, 20, None],
            "model__min_samples_split": randint(2, 10),
            "model__min_samples_leaf": randint(1, 5),
            "model__max_features": ["sqrt", "log2"],
        }
    if model_name.startswith("XGBoost"):
        return {
            "model__n_estimators": [150, 250, 400],
            "model__max_depth": randint(3, 9),
            "model__learning_rate": uniform(0.01, 0.14),
            "model__subsample": uniform(0.7, 0.3),
            "model__colsample_bytree": uniform(0.7, 0.3),
            "model__min_child_weight": randint(1, 8),
        }
    # LightGBM
    return {
        "model__n_estimators": [150, 250, 400],
        "model__num_leaves": randint(15, 64),
        "model__max_depth": [-1, 5, 8, 12],
        "model__learning_rate": uniform(0.01, 0.14),
        "model__subsample": uniform(0.7, 0.3),
        "model__colsample_bytree": uniform(0.7, 0.3),
    }


def tune_best_model(best_name, best_pipeline, X_train, y_train):
    """Tune the winning pipeline with RandomizedSearchCV scored on PR-AUC."""
    search = RandomizedSearchCV(
        estimator=best_pipeline,
        param_distributions=_param_grid_for(best_name),
        n_iter=N_ITER,
        scoring="average_precision",
        cv=get_cv(),
        verbose=1,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    search.fit(X_train, y_train)
    print("\nBest parameters:", search.best_params_)
    print("Best CV PR-AUC:", round(search.best_score_, 4))
    return search.best_estimator_


def find_best_threshold(pipeline, X_train, y_train):
    """Pick the probability threshold that maximizes F1 on out-of-fold predictions."""
    oof_probs = cross_val_predict(
        pipeline, X_train, y_train, cv=get_cv(), method="predict_proba", n_jobs=1
    )[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_train, oof_probs)
    # precision_recall_curve returns one extra precision/recall point with no threshold
    p, r = precision[:-1], recall[:-1]
    f1_scores = np.where((p + r) > 0, 2 * (p * r) / (p + r), 0.0)

    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])
    print(
        f"\nTuned threshold (OOF max F1): {best_threshold:.4f} "
        f"| Precision: {p[best_idx]:.4f} | Recall: {r[best_idx]:.4f} | F1: {f1_scores[best_idx]:.4f}"
    )
    return best_threshold, oof_probs


def build_inference_pipeline(fitted_pipeline):
    """Return a clean sklearn Pipeline without SMOTE so serving doesn't need imbalanced-learn."""
    return SklearnPipeline([
        ("prep", fitted_pipeline.named_steps["prep"]),
        ("model", fitted_pipeline.named_steps["model"]),
    ])
