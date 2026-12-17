"""Step 5: understand WHY the model flags fraud."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from config import RANDOM_STATE
from utils import save_plot


def _get_feature_names(prep, fallback_columns):
    if hasattr(prep, "get_feature_names_out"):
        return list(prep.get_feature_names_out())
    return list(fallback_columns)


def feature_importance(fitted_pipeline, raw_columns):
    prep = fitted_pipeline.named_steps["prep"]
    model = fitted_pipeline.named_steps["model"]
    columns = _get_feature_names(prep, raw_columns)

    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
        title = "Top 15 important features"
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_[0])
        title = "Top 15 features by |coefficient|"
    else:
        print("Model does not expose feature importances; skipping bar plot.")
        return

    table = pd.DataFrame({"Feature": columns, "Importance": values})
    table = table.sort_values("Importance", ascending=False)
    print(table.head(15))

    plt.figure(figsize=(7, 5))
    sns.barplot(data=table.head(15), x="Importance", y="Feature")
    plt.title(title)
    plt.tight_layout()
    save_plot("feature_importance")


def shap_summary(fitted_pipeline, X_test, y_test):
    """SHAP shows how each feature pushes a prediction towards fraud or legitimate."""
    prep = fitted_pipeline.named_steps["prep"]
    model = fitted_pipeline.named_steps["model"]

    # all frauds + 400 random legitimate rows (keeps SHAP fast)
    X_sample = pd.concat([
        X_test[y_test == 1],
        X_test[y_test == 0].sample(400, random_state=RANDOM_STATE),
    ])
    feature_names = _get_feature_names(prep, X_test.columns)
    X_transformed = pd.DataFrame(prep.transform(X_sample), columns=feature_names)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_transformed)

    # Random Forest returns a list or 3D array; XGBoost/LightGBM return a 2D array
    if isinstance(shap_values, list):
        shap_fraud = shap_values[1]
    elif shap_values.ndim == 3:
        shap_fraud = shap_values[:, :, 1]
    else:
        shap_fraud = shap_values

    shap.summary_plot(shap_fraud, X_transformed, show=False)
    save_plot("shap_summary")
