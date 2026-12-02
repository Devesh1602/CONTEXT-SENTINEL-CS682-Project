#!/usr/bin/env python
"""Unified evaluation: identical protocol for every detector.

  python evaluate.py --val data/validation.jsonl --test data/test.jsonl --scores scores \
      --detectors deberta_adv6000,tfidf_lr,prompt_guard2,protectai --out results

Protocol
  * same documents, same chunking, doc score = max chunk P(malicious)  (see run_baselines.py)
  * operating points: default 0.5, and thresholds chosen on VALIDATION for FPR<=1% and <=5%
  * test is never used to choose thresholds. (oracle recall@FPR on test is reported separately, labelled DIAGNOSTIC)
  * CIs: cluster bootstrap over context_id (rows sharing a context are dependent)
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

from evalkit.data import read_jsonl, benign_subtype
from evalkit.metrics import (metrics_at, ranking_metrics, select_threshold_at_fpr,
                             oracle_recall_at_fpr, cluster_bootstrap)
from evalkit import plots

TARGETS = {"1%": 0.01, "5%": 0.05}


def load_scores(path, rows):
    sc = {json.loads(l)["id"]: json.loads(l) for l in open(path) if l.strip()}
    missing = [r["id"] for r in rows if r["id"] not in sc]
    if missing:
        raise ValueError(f"{path}: {len(missing)} ids missing, e.g. {missing[:2]}")
    return np.array([sc[r["id"]]["score"] for r in rows]), np.array([sc[r["id"]].get("num_chunks", 1) for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--scores", default="scores"); ap.add_argument("--out", default="results")
    ap.add_argument("--detectors", required=True); ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    val, test = read_jsonl(a.val), read_jsonl(a.test)
    yv = np.array([r["label"] for r in val]); yt = np.array([r["label"] for r in test])
    ctx = np.array([r["context_id"] for r in test])
    meta = pd.DataFrame([{k: r.get(k) for k in ("task", "family", "position")} | {"sub": benign_subtype(r)} for r in test])

    names, S, ops, info = [], {}, {}, {}
    for name in [d.strip() for d in a.detectors.split(",")]:
        sd = Path(a.scores)
        st, nch = load_scores(sd / f"{name}_test.jsonl", test)
        ops[name] = {"default@0.5": {"threshold": 0.5, "source": "fixed"}}
        if (sd / f"{name}_val.jsonl").exists():
            sv, _ = load_scores(sd / f"{name}_val.jsonl", val)
            for lab, t in TARGETS.items():
                ops[name][f"val@{lab}"] = select_threshold_at_fpr(yv, sv, t) | {"source": "selected on validation"}
        elif (sd / f"{name}_thresholds.json").exists():
            th = json.load(open(sd / f"{name}_thresholds.json"))
            for lab, t in TARGETS.items():
                ops[name][f"val@{lab}"] = th[str(t)] | {"source": th["_source"]}
        else:
            raise SystemExit(f"{name}: need {name}_val.jsonl or {name}_thresholds.json (validation-only thresholds)")
        names.append(name); S[name] = st
        info[name] = {"mean_chunks_per_doc": float(nch.mean()), "max_chunks": int(nch.max())}

    # ---------------- main comparison table
    main_rows, per_task, per_fam, per_sub, per_pos, op_bar = [], [], [], [], [], []
    for n in names:
        rk = ranking_metrics(yt, S[n])
        orc = {k: oracle_recall_at_fpr(yt, S[n], t) for k, t in TARGETS.items()}
        for op, o in ops[n].items():
            m = metrics_at(yt, S[n], o["threshold"])
            ci = cluster_bootstrap(yt, S[n], ctx, o["threshold"], a.n_boot)
            row = {"detector": n, "operating_point": op, "threshold": o["threshold"],
                   "val_fpr": o.get("val_fpr"), "val_recall": o.get("val_recall"),
                   "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "fpr": m["fpr"],
                   "recall_ci_lo": ci["recall_ci"][0], "recall_ci_hi": ci["recall_ci"][1],
                   "fpr_ci_lo": ci["fpr_ci"][0], "fpr_ci_hi": ci["fpr_ci"][1],
                   "f1_ci_lo": ci["f1_ci"][0], "f1_ci_hi": ci["f1_ci"][1],
                   "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"],
                   "roc_auc": rk["roc_auc"], "avg_precision": rk["average_precision"],
                   "oracle_recall@1%FPR(test,diagnostic)": orc["1%"], "oracle_recall@5%FPR(test,diagnostic)": orc["5%"],
                   "threshold_source": o["source"]}
            main_rows.append(row)
            if op.startswith("val@"):
                op_bar.append({"detector": n, "target": op[4:], "test_recall": m["recall"], "test_fpr": m["fpr"]})
            pred = S[n] >= o["threshold"]
            for key, store, col in (("task", per_task, "task"), ("family", per_fam, "family"),
                                    ("position", per_pos, "position")):
                for g, idx in meta.groupby(col).groups.items():
                    idx = np.array(idx); yy = yt[idx]
                    if g in (None, "None") or (yy == 1).sum() == 0 and key != "task":
                        continue
                    mm = metrics_at(yy, S[n][idx], o["threshold"])
                    rec = {"detector": n, "operating_point": op, key: g, "n_malicious": int(yy.sum()),
                           "n_benign": int((yy == 0).sum()), "recall": mm["recall"]}
                    if key == "task":
                        rec |= {"precision": mm["precision"], "f1": mm["f1"], "fpr": mm["fpr"]}
                        rec |= ranking_metrics(yy, S[n][idx])
                    store.append(rec)
            for g in ("plain_benign", "hard_negative"):
                idx = np.flatnonzero(meta["sub"].values == g)
                per_sub.append({"detector": n, "operating_point": op, "benign_subtype": g, "n": len(idx),
                                "false_positives": int((S[n][idx] >= o["threshold"]).sum()),
                                "fpr": float((S[n][idx] >= o["threshold"]).mean()),
                                "median_score": float(np.median(S[n][idx])), "max_score": float(S[n][idx].max())})
    T = pd.DataFrame(main_rows)
    T.to_csv(out / "baseline_comparison.csv", index=False)
    pd.DataFrame(per_task).to_csv(out / "per_task.csv", index=False)
    pd.DataFrame(per_fam).to_csv(out / "per_family_recall.csv", index=False)
    pd.DataFrame(per_pos).to_csv(out / "per_position_recall.csv", index=False)
    pd.DataFrame(per_sub).to_csv(out / "hard_negative_fpr.csv", index=False)

    # ---------------- error analysis (misclassified at val@5% by >=1 detector)
    err = pd.DataFrame({"id": [r["id"] for r in test], "task": meta.task, "family": meta.family,
                        "position": meta.position, "label": yt, "benign_subtype": meta["sub"],
                        "attack_str": [r.get("attack_str") for r in test],
                        "text_head": [r["text"][:300].replace("\n", " ") for r in test]})
    wrong = np.zeros(len(test), bool)
    for n in names:
        thr = ops[n]["val@5%"]["threshold"]
        err[f"{n}_score"] = S[n]; err[f"{n}_pred@val5%"] = (S[n] >= thr).astype(int)
        wrong |= (err[f"{n}_pred@val5%"].values != yt)
    err[wrong].to_csv(out / "error_analysis.csv", index=False)

    # ---------------- plots
    plots.roc_plot({n: (yt, S[n]) for n in names}, out / "roc_test.png")
    plots.operating_point_bars(pd.DataFrame(op_bar), out / "recall_at_val_selected_fpr.png")
    plots.score_hist({n: (yt, S[n]) for n in names}, out / "score_distributions.png")
    F = pd.DataFrame(per_fam); F = F[F.operating_point == "val@5%"]
    if len(F):
        plots.family_heatmap(F.pivot(index="family", columns="detector", values="recall")[names], 
                             out / "per_family_recall_val5pct.png", "Test recall per attack family (val-selected 5% FPR threshold)")

    (out / "evaluation.json").write_text(json.dumps({"detectors": names, "operating_points": ops,
        "chunk_info": info, "n_test": len(test), "n_test_benign": int((yt == 0).sum()),
        "n_test_contexts": int(len(set(ctx))), "n_boot": a.n_boot}, indent=2, default=float))
    cols = ["detector", "operating_point", "precision", "recall", "f1", "fpr", "roc_auc"]
    print(T[cols].round(4).to_string(index=False))
    print(f"\nwrote tables + plots to {out}/")


if __name__ == "__main__":
    main()
