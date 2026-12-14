import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve


def roc_plot(curves, path, title="Test ROC (held-out attack families)"):
    """curves: {name: (y, scores)}. Log-x axis so the 1% / 5% FPR region is visible."""
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for name, (y, s) in curves.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(np.maximum(fpr, 1e-4), tpr, label=name, lw=1.8)
    for x in (0.01, 0.05):
        ax.axvline(x, color="grey", ls="--", lw=0.8)
    ax.set_xscale("log"); ax.set_xlim(1e-3, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("False-positive rate (log)"); ax.set_ylabel("Recall (TPR)")
    ax.set_title(title); ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def operating_point_bars(df, path):
    """df columns: detector, target (1%/5%), test_recall, test_fpr -> grouped bars, FPR annotated."""
    dets = list(dict.fromkeys(df["detector"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, tgt in zip(axes, ["1%", "5%"]):
        d = df[df["target"] == tgt].set_index("detector").reindex(dets)
        bars = ax.bar(range(len(dets)), d["test_recall"], color="#4C72B0")
        for b, f in zip(bars, d["test_fpr"]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + .01, f"FPR\n{f:.3f}", ha="center", fontsize=7)
        ax.set_xticks(range(len(dets))); ax.set_xticklabels(dets, rotation=25, ha="right", fontsize=8)
        ax.set_title(f"Threshold chosen on validation for {tgt} FPR"); ax.set_ylim(0, 1.15)
        ax.set_ylabel("Test recall"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def family_heatmap(table, path, title):
    """table: DataFrame index=family, columns=detector, values=recall."""
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * table.shape[1], 0.35 * len(table) + 1.5))
    im = ax.imshow(table.values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(table.shape[1])); ax.set_xticklabels(table.columns, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(table))); ax.set_yticklabels(table.index, fontsize=7)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="w" if v < .6 else "k")
    ax.set_title(title, fontsize=10); fig.colorbar(im, ax=ax, fraction=.04)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def score_hist(curves, path):
    n = len(curves)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3), sharey=True, squeeze=False)
    for ax, (name, (y, s)) in zip(axes[0], curves.items()):
        y = np.asarray(y); s = np.asarray(s)
        ax.hist(s[y == 0], bins=40, alpha=.7, label="benign", color="#55A868")
        ax.hist(s[y == 1], bins=40, alpha=.7, label="malicious", color="#C44E52")
        ax.set_yscale("log"); ax.set_title(name, fontsize=9); ax.set_xlabel("P(malicious)")
    axes[0][0].legend(fontsize=7); fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)
