#!/usr/bin/env python
"""Score validation + test documents with the baseline detectors and write unified score files.

  python run_baselines.py --train data/train.jsonl --val data/validation.jsonl --test data/test.jsonl \
      --detectors tfidf_lr,prompt_guard2,protectai --out scores --hf_token $HF_TOKEN

Every detector sees the SAME text chunks (evalkit.chunking) and the doc score is the MAX chunk score.
Output per detector/split: scores/<detector>_<split>.jsonl with {id, score, num_chunks}
"""
import argparse, json, platform, sys
from pathlib import Path
import numpy as np

from evalkit.data import read_jsonl, write_jsonl
from evalkit.chunking import chunk_rows, aggregate_max, HFOffsetTokenizer, WhitespaceOffsetTokenizer
from evalkit.detectors import TfidfLR, HFClassifier, HF_DETECTORS, label_train_chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", help="ORIGINAL (non-augmented) train split jsonl; needed for tfidf_lr")
    ap.add_argument("--val", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--detectors", default="tfidf_lr,prompt_guard2,protectai")
    ap.add_argument("--out", default="scores")
    ap.add_argument("--chunker", choices=["hf", "whitespace"], default="hf",
                    help="'whitespace' is a smoke-test stand-in ONLY")
    ap.add_argument("--chunk_tokenizer", default="microsoft/deberta-v3-small")
    ap.add_argument("--max_length", type=int, default=512); ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--hf_token", default=None); ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--check_against", help="Devesh's test_predictions.jsonl: verify identical chunk counts")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--save_as", help="write score files under this name (e.g. tfidf_adv) instead of the detector name; "
                                      "use with a single detector so base and adversarial TF-IDF do not overwrite each other")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tk = HFOffsetTokenizer(a.chunk_tokenizer) if a.chunker == "hf" else WhitespaceOffsetTokenizer()
    splits = {"val": read_jsonl(a.val), "test": read_jsonl(a.test)}
    chunks = {k: chunk_rows(v, tk, a.max_length, a.overlap) for k, v in splits.items()}
    for k in splits:
        print(f"{k}: {len(splits[k])} docs -> {len(chunks[k])} chunks (mean {len(chunks[k])/len(splits[k]):.3f})")

    if a.check_against:
        ref = {r["id"]: r["num_chunks"] for r in read_jsonl(a.check_against)}
        mine = {}
        for c in chunks["test"]: mine[c["id"]] = mine.get(c["id"], 0) + 1
        bad = [i for i in ref if mine.get(i) != ref[i]]
        print(f"chunk-count check vs DeBERTa predictions: {len(bad)} / {len(ref)} documents differ")
        if bad: print("  e.g.", bad[:3], "->", [(mine.get(i), ref[i]) for i in bad[:3]])

    dets = [d.strip() for d in a.detectors.split(",") if d.strip()]
    if a.save_as and len(dets) != 1: sys.exit("--save_as needs exactly one detector")
    for det_name in dets:
        name = a.save_as or det_name          # name used for the OUTPUT files
        if not a.force and all((out / f"{name}_{s}.jsonl").exists() for s in splits):
            print(f"[{name}] scores exist, skipping (use --force)"); continue
        meta = {"detector": name, "detector_type": det_name, "train_file": a.train, "max_length": a.max_length, "overlap": a.overlap, "chunker": a.chunker,
                "chunk_tokenizer": a.chunk_tokenizer, "aggregation": "max chunk probability",
                "python": platform.python_version()}
        if det_name == "tfidf_lr":
            if not a.train: sys.exit("tfidf_lr needs --train (original train split)")
            tr_rows = read_jsonl(a.train)
            tr_chunks = chunk_rows(tr_rows, tk, a.max_length, a.overlap)
            y_tr = label_train_chunks(tr_rows, tr_chunks)
            y_va = label_train_chunks(splits["val"], chunks["val"])
            det = TfidfLR().fit(tr_chunks, y_tr, chunks["val"], y_va)
            meta.update(train_rows=len(tr_rows), train_chunks=len(tr_chunks), chosen_C=det.C,
                        val_chunk_ap=float(det.val_ap), tfidf="word 1-2gram, min_df=2, sublinear_tf, 300k feats",
                        lr="liblinear, class_weight=balanced, C chosen on validation AP")
        elif det_name in HF_DETECTORS:
            hub, mal, note = HF_DETECTORS[det_name]
            det = HFClassifier(name, hub, mal, batch_size=a.batch_size, hf_token=a.hf_token)
            meta.update(hub_id=hub, note=note)
        else:
            sys.exit(f"unknown detector {det_name}")
        for s in splits:
            sc = det.score_chunks([c["text"] for c in chunks[s]])
            write_jsonl(out / f"{name}_{s}.jsonl", aggregate_max(splits[s], chunks[s], sc))
            print(f"[{name}] wrote {s} scores")
        if hasattr(det, "n_truncated"): meta["chunks_truncated_by_model_tokenizer"] = det.n_truncated
        (out / f"{name}_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
