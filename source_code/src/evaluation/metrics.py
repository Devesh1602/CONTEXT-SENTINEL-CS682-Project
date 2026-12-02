"""Classification metrics and validation-only operating-point selection."""
import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)


def classification_metrics(y_true, y_pred, scores=None):
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    if (y.ndim != 1 or pred.ndim != 1 or len(y) == 0 or
            len(y) != len(pred) or not np.isin(y, [0, 1]).all() or
            not np.isin(pred, [0, 1]).all()):
        raise ValueError("Invalid labels or predictions")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    result = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if tn + fp else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n_benign": int(tn + fp), "n_malicious": int(tp + fn),
    }
    if scores is not None:
        scores = np.asarray(scores, dtype=float)
        if len(scores) != len(y) or not np.isfinite(scores).all():
            raise ValueError("Invalid scores")
        if len(np.unique(y)) == 2:
            result["roc_auc"] = float(roc_auc_score(y, scores))
            result["average_precision"] = float(average_precision_score(y, scores))
        else:
            result["roc_auc"] = None
            result["average_precision"] = None
    return result


def select_threshold_at_fpr(y_true, malicious_scores, target_fpr):
    if not 0 < target_fpr < 1:
        raise ValueError("target_fpr must be between 0 and 1")
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(malicious_scores, dtype=float)
    if (y.ndim != 1 or scores.ndim != 1 or len(y) == 0 or
            len(y) != len(scores) or not np.isin(y, [0, 1]).all() or
            not np.isfinite(scores).all() or
            np.any((scores < 0) | (scores > 1))):
        raise ValueError("Invalid labels or scores")
    n_benign = int(np.sum(y == 0))
    n_malicious = int(np.sum(y == 1))
    if not n_benign or not n_malicious:
        raise ValueError("Both classes are required")

    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    valid = np.flatnonzero((fpr <= target_fpr) & np.isfinite(thresholds))
    if not len(valid):
        # Conservative threshold: no validation examples predicted malicious.
        threshold = float(np.nextafter(scores.max(), np.inf))
        predictions = scores >= threshold
        fp = int(np.sum(predictions & (y == 0)))
        tp = int(np.sum(predictions & (y == 1)))
        return {
            "threshold": threshold, "validation_fpr": fp / n_benign,
            "validation_recall": tp / n_malicious,
            "target_fpr": float(target_fpr),
            "validation_benign_examples": n_benign,
            "validation_malicious_examples": n_malicious,
            "validation_false_positives": fp,
            "warning": "No finite ROC threshold met the target; conservative no-positive threshold used.",
        }
    best = valid[np.argmax(tpr[valid])]
    threshold = float(thresholds[best])
    predictions = scores >= threshold
    fp = int(np.sum(predictions & (y == 0)))
    tp = int(np.sum(predictions & (y == 1)))
    return {
        "threshold": threshold,
        "validation_fpr": fp / n_benign,
        "validation_recall": tp / n_malicious,
        "target_fpr": float(target_fpr),
        "validation_benign_examples": n_benign,
        "validation_malicious_examples": n_malicious,
        "validation_false_positives": fp,
        "empirical_fpr_resolution": 1.0 / n_benign,
    }


def cluster_bootstrap_metric_intervals(
    rows, y_true, scores, threshold, cluster_key="context_id",
    n_bootstrap=1000, seed=42,
):
    """Percentile CIs from resampling context clusters, not individual rows.

    Every sampled cluster contributes all of its rows. Clusters are sampled
    with replacement, preserving within-context dependence. Returns null CIs
    when usable cluster metadata or both classes are unavailable.
    """
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(rows) != len(y) or len(y) != len(s):
        raise ValueError("Rows, labels, and scores must have equal lengths")
    clusters = {}
    for i, row in enumerate(rows):
        key = row.get(cluster_key)
        if key is None or str(key) == "":
            key = f"__missing_{i}"
        clusters.setdefault(str(key), []).append(i)
    keys = list(clusters)
    if len(keys) < 2:
        return {"cluster_key": cluster_key, "n_clusters": len(keys),
                "n_bootstrap": n_bootstrap, "warning": "Too few clusters for bootstrap.",
                "fpr_95ci": None, "recall_95ci": None, "f1_95ci": None}
    rng = np.random.default_rng(seed)
    samples = {"fpr": [], "recall": [], "f1": []}
    for _ in range(n_bootstrap):
        sampled_keys = rng.choice(keys, size=len(keys), replace=True)
        idx = np.concatenate([np.asarray(clusters[k], dtype=int) for k in sampled_keys])
        yy = y[idx]
        pred = (s[idx] >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(yy, pred, labels=[0, 1]).ravel()
        if tn + fp:
            samples["fpr"].append(fp / (tn + fp))
        if tp + fn:
            samples["recall"].append(tp / (tp + fn))
        samples["f1"].append(float(f1_score(yy, pred, zero_division=0)))
    result = {"cluster_key": cluster_key, "n_clusters": len(keys),
              "n_bootstrap": n_bootstrap}
    for metric, values in samples.items():
        result[f"{metric}_95ci"] = (
            [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
            if values else None
        )
    return result
