"""Metrics shared by every detector. Same threshold rule as the team's src/evaluation/metrics.py."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def confusion(y, s, thr):
    y = np.asarray(y); pred = np.asarray(s) >= thr
    tp = int(np.sum(pred & (y == 1))); fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1))); tn = int(np.sum(~pred & (y == 0)))
    return tp, fp, fn, tn


def prf(tp, fp, fn, tn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * p * r / (p + r) if (p + r) and not np.isnan(r) else 0.0
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    return {"precision": p, "recall": r, "f1": f1, "fpr": fpr,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def metrics_at(y, s, thr):
    m = prf(*confusion(y, s, thr)); m["threshold"] = float(thr); m["n"] = int(len(y))
    return m


def ranking_metrics(y, s):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return {"roc_auc": None, "average_precision": None}
    return {"roc_auc": float(roc_auc_score(y, s)), "average_precision": float(average_precision_score(y, s))}


def select_threshold_at_fpr(y, s, target_fpr):
    """Validation-only operating point: the threshold with FPR <= target that has the highest recall.
    Decision rule is score >= threshold. Identical logic to the DeBERTa evaluation code."""
    y = np.asarray(y, int); s = np.asarray(s, float)
    nb, nm = int((y == 0).sum()), int((y == 1).sum())
    if not nb or not nm:
        raise ValueError("Both classes required")
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    ok = np.flatnonzero((fpr <= target_fpr) & np.isfinite(thr))
    if not len(ok):
        t = float(np.nextafter(s.max(), np.inf))
        return {"threshold": t, "target_fpr": target_fpr, "warning": "no threshold met target"}
    b = ok[np.argmax(tpr[ok])]
    t = float(thr[b])
    m = metrics_at(y, s, t)
    return {"threshold": t, "target_fpr": target_fpr, "val_fpr": m["fpr"], "val_recall": m["recall"],
            "fpr_resolution": 1.0 / nb}


def oracle_recall_at_fpr(y, s, target_fpr):
    """DIAGNOSTIC ONLY: best achievable recall at FPR<=target when the threshold is picked on the same
    (test) data. Shows ranking quality, not a deployable operating point."""
    fpr, tpr, thr = roc_curve(np.asarray(y, int), np.asarray(s, float), drop_intermediate=False)
    ok = np.flatnonzero(fpr <= target_fpr)
    return float(tpr[ok].max()) if len(ok) else 0.0


def cluster_bootstrap(y, s, clusters, thr, n_boot=1000, seed=42):
    """95% percentile CIs, resampling whole context_id clusters (rows sharing a context are dependent)."""
    y = np.asarray(y); pred = (np.asarray(s) >= thr)
    keys, inv = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    K = len(keys)
    cnt = np.zeros((K, 4))
    np.add.at(cnt[:, 0], inv, (pred & (y == 1)))
    np.add.at(cnt[:, 1], inv, (pred & (y == 0)))
    np.add.at(cnt[:, 2], inv, (~pred & (y == 1)))
    np.add.at(cnt[:, 3], inv, (~pred & (y == 0)))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, K, size=(n_boot, K))
    tot = cnt[draws].sum(1)                                   # (n_boot, 4)
    tp, fp, fn, tn = tot.T
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = tp / (tp + fn); fpr = fp / (fp + tn)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    q = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
    return {"precision_ci": q(prec), "recall_ci": q(rec), "fpr_ci": q(fpr), "f1_ci": q(f1),
            "n_clusters": int(K), "n_boot": n_boot}
