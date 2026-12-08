"""Step 4: measure how good the models are."""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             average_precision_score, roc_curve, precision_recall_curve)
from utils import save_plot


def report(name, y_test, preds, probs):
    print("=====", name, "=====")
    print(classification_report(y_test, preds))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, preds))
    print("ROC-AUC:", round(roc_auc_score(y_test, probs), 4))
    print("PR-AUC: ", round(average_precision_score(y_test, probs), 4))
    print()


def plot_confusion_matrices(y_test, results):
    """results = {model name: predictions}"""
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    for ax, (name, preds) in zip(axes, results.items()):
        sns.heatmap(confusion_matrix(y_test, preds), annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    save_plot("confusion_matrices")


def plot_curves(y_test, models):
    """models = {model name: predicted fraud probabilities}"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, probs in models.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        precision, recall, _ = precision_recall_curve(y_test, probs)
        axes[0].plot(fpr, tpr, label=name)
        axes[1].plot(recall, precision, label=name)
    axes[0].plot([0, 1], [0, 1], "--", label="Random guess")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curve")
    axes[0].legend()
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curve")
    axes[1].legend()
    plt.tight_layout()
    save_plot("roc_pr_curves")


def compare_models(y_test, models):
    """Print and plot a table of ROC-AUC / PR-AUC for every model."""
    table = pd.DataFrame({
        "Model": list(models.keys()),
        "ROC-AUC": [roc_auc_score(y_test, p) for p in models.values()],
        "PR-AUC": [average_precision_score(y_test, p) for p in models.values()],
    }).round(4)
    print(table)
    table.set_index("Model").plot(kind="bar", figsize=(9, 5), rot=15)
    plt.title("Model comparison")
    plt.ylabel("Score")
    plt.tight_layout()
    save_plot("model_comparison")
