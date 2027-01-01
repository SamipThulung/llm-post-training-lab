"""Eight-class diagnostic evaluation, including invalid outputs."""
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

CLASSES = tuple(f"C{i}" for i in range(1, 9))
PREDICTION_LABELS = (*CLASSES, "INVALID")


def compute_evaluation_metrics(results):
    """Return the aggregate and tabular metrics expected by the GRPO pilot.

    The macro average is over C1–C8 only, while invalid predictions remain
    in the confusion matrix and count toward the full sample denominator.
    """
    if len(results) == 0:
        raise ValueError("Evaluation dataset is empty")

    truth = results["ground_truth"]
    if not truth.isin(CLASSES).all():
        raise ValueError("Ground truth must be one of C1–C8")

    raw_prediction = results["diagnostic_prediction"]
    prediction = raw_prediction.where(raw_prediction.isin(CLASSES), "INVALID")
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, prediction, labels=list(CLASSES), average=None, zero_division=0
    )
    per_class = pd.DataFrame({
        "class": CLASSES, "precision": precision, "recall": recall,
        "f1": f1, "support": support,
    })

    matrix = pd.crosstab(truth, prediction, rownames=["ground_truth"],
                         colnames=["prediction"]).reindex(
        index=CLASSES, columns=PREDICTION_LABELS, fill_value=0
    )
    counts = prediction.value_counts().reindex(PREDICTION_LABELS, fill_value=0)
    distribution = pd.DataFrame({
        "prediction": PREDICTION_LABELS,
        "count": counts.to_numpy(),
        "fraction": counts.to_numpy() / len(results),
    })
    metrics = {
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "invalid_prediction_fraction": float(counts["INVALID"] / len(results)),
        "num_predicted_classes": int((counts.loc[list(CLASSES)] > 0).sum()),
        "dominant_prediction_fraction": float(counts.max() / len(results)),
    }
    return {
        "metrics": metrics, "per_class_metrics": per_class,
        "confusion_matrix": matrix, "prediction_distribution": distribution,
    }
