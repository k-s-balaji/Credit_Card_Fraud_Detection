"""Step 4: measure how good the models are."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    f1_score,
    precision_score,
    recall_score,
)
from utils import save_plot


def report(name, y_test, preds, probs, threshold=0.5):
    print(f"===== {name} (threshold = {threshold:.4f}) =====")
    print(classification_report(y_test, preds))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, preds))
    print("ROC-AUC:", round(roc_auc_score(y_test, probs), 4))
    print("PR-AUC: ", round(average_precision_score(y_test, probs), 4))
    print()


def plot_confusion_matrices(y_test, results):
    """results = {model name: predictions}"""
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    axes = [axes] if len(results) == 1 else list(axes)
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


def plot_threshold_curve(y_true, oof_probs, best_threshold):
    """Plot precision, recall, and F1 across probability thresholds."""
    precision, recall, thresholds = precision_recall_curve(y_true, oof_probs)
    p, r = precision[:-1], recall[:-1]
    f1 = np.where((p + r) > 0, 2 * (p * r) / (p + r), 0.0)

    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, p, label="Precision")
    plt.plot(thresholds, r, label="Recall")
    plt.plot(thresholds, f1, label="F1-score", linewidth=2)
    plt.axvline(best_threshold, color="red", linestyle="--", label=f"Best F1 threshold ({best_threshold:.3f})")
    plt.axvline(0.5, color="gray", linestyle=":", label="Default (0.50)")
    plt.xlabel("Decision threshold")
    plt.ylabel("Score")
    plt.title("Out-of-fold Precision / Recall / F1 vs. Threshold")
    plt.legend()
    plt.tight_layout()
    save_plot("threshold_tuning")


def compare_models(y_test, models, threshold=0.5):
    """Print and plot a comparison table of ROC-AUC, PR-AUC, and F1 at the given threshold."""
    rows = []
    for name, probs in models.items():
        preds = (probs >= threshold).astype(int)
        rows.append({
            "Model": name,
            "ROC-AUC": round(roc_auc_score(y_test, probs), 4),
            "PR-AUC": round(average_precision_score(y_test, probs), 4),
            "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
            "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
            "F1": round(f1_score(y_test, preds, zero_division=0), 4),
        })
    table = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False).reset_index(drop=True)
    print(table)
    table.set_index("Model")[["ROC-AUC", "PR-AUC", "F1"]].plot(kind="bar", figsize=(10, 5), rot=20)
    plt.title("Model comparison (weighted vs. SMOTE)")
    plt.ylabel("Score")
    plt.tight_layout()
    save_plot("model_comparison")
    return table
