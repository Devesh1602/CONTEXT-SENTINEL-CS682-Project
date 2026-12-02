#!/usr/bin/env python
"""Convert Devesh's handoff outputs into the unified score-file format (no model needed).

  python import_deberta.py --preds handoff/evaluation_results/test_predictions.jsonl \
      --eval_json handoff/evaluation_results/evaluation.json --out scores --name deberta_adv6000
Optionally --val_preds <file with the same columns> if validation predictions are supplied.
Scores are the TEMPERATURE-CALIBRATED malicious probabilities; the validation-selected thresholds in
evaluation.json were chosen on those same calibrated scores, so they are used as-is.
"""
import argparse, json
from pathlib import Path
from evalkit.data import read_jsonl, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--preds", required=True); ap.add_argument("--eval_json")
ap.add_argument("--val_preds"); ap.add_argument("--out", default="scores")
ap.add_argument("--name", default="deberta_adv6000")
a = ap.parse_args()
conv = lambda rows: [{"id": r["id"], "score": r["malicious_probability_calibrated"],
                      "num_chunks": r.get("num_chunks", 1)} for r in rows]
out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
write_jsonl(out / f"{a.name}_test.jsonl", conv(read_jsonl(a.preds)))
if a.val_preds:
    write_jsonl(out / f"{a.name}_val.jsonl", conv(read_jsonl(a.val_preds)))
if a.eval_json:
    t = json.load(open(a.eval_json))["thresholds_selected_on_validation"]
    th = {k: {"threshold": v["threshold"], "val_fpr": v["validation_fpr"], "val_recall": v["validation_recall"],
              "target_fpr": float(k)} for k, v in t.items()}
    th["_source"] = "stored thresholds from evaluation.json (selected on validation by the DeBERTa workstream)"
    (out / f"{a.name}_thresholds.json").write_text(json.dumps(th, indent=2))
print("done")
