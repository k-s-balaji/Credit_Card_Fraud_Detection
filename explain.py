"""Step 5: understand WHY the model flags fraud."""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from config import RANDOM_STATE
from utils import save_plot


def feature_importance(forest, columns):
    table = pd.DataFrame({"Feature": columns, "Importance": forest.feature_importances_})
    table = table.sort_values("Importance", ascending=False)
    print(table.head(15))

    plt.figure(figsize=(7, 5))
    sns.barplot(data=table.head(15), x="Importance", y="Feature")
    plt.title("Top 15 important features")
    plt.tight_layout()
    save_plot("feature_importance")


def shap_summary(forest, X_test_scaled, y_test):
    """SHAP shows how each feature pushes a prediction towards fraud or legitimate."""
    # all frauds + 400 random legitimate rows (keeps SHAP fast)
    X_shap = pd.concat([X_test_scaled[y_test == 1],
                        X_test_scaled[y_test == 0].sample(400, random_state=RANDOM_STATE)])
    explainer = shap.TreeExplainer(forest)
    shap_values = explainer.shap_values(X_shap)
    # different shap versions return different shapes; pick the "fraud" class
    shap_fraud = shap_values[1] if isinstance(shap_values, list) else shap_values[:, :, 1]
    shap.summary_plot(shap_fraud, X_shap, show=False)
    save_plot("shap_summary")
