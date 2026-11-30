import numpy as np
from sklearn.metrics import average_precision_score, roc_curve


def pr_auc(y_true, scores) -> float:
    return float(average_precision_score(y_true, scores))


def recall_at_fpr(y_true, scores, target_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(tpr[fpr <= target_fpr].max())


def evaluate(y_true, scores, target_fpr: float = 0.01) -> dict:
    return {
        "pr_auc": pr_auc(y_true, scores),
        "positive_rate": float(np.mean(y_true)),
        "recall_at_fpr": recall_at_fpr(y_true, scores, target_fpr),
    }


def format_metrics(name: str, m: dict, target_fpr: float = 0.01) -> str:
    return (
        f"{name:5s} PR-AUC={m['pr_auc']:.4f} (random={m['positive_rate']:.4f})  "
        f"recall@{target_fpr:.0%}FPR={m['recall_at_fpr']:.4f}"
    )