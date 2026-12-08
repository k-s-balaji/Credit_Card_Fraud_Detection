"""Step 3: train the models (baseline + tuned)."""
from scipy.stats import randint
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

from config import RANDOM_STATE


def train_baselines(X_res, y_res):
    lr_model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr_model.fit(X_res, y_res)

    rf_model = RandomForestClassifier(n_estimators=10, random_state=RANDOM_STATE, n_jobs=-1)
    rf_model.fit(X_res, y_res)
    print("Baseline models trained...")
    return lr_model, rf_model


def tune_random_forest(X_train_scaled, y_train):
    """Random search over Random Forest settings.
    SMOTE is inside the pipeline so it runs only on each training fold."""
    param_dist = {
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [8, 12, 16, 20, None],
        "model__min_samples_split": randint(2, 10),
        "model__min_samples_leaf": randint(1, 5),
        "model__max_features": ["sqrt", "log2"],
    }
    pipeline = Pipeline([
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dist,
        n_iter=3,                       # increase for a better search (slower)
        scoring="average_precision",    # PR-AUC suits imbalanced data
        cv=2,
        verbose=2,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    search.fit(X_train_scaled, y_train)
    print("Best parameters:", search.best_params_)
    print("Best CV PR-AUC:", round(search.best_score_, 4))
    return search.best_estimator_
