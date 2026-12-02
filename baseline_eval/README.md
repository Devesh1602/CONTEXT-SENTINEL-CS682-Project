# ContextSentinel – Baselines & Unified Evaluation

Owner: Mitali Sarnaik. Compares TF-IDF+LR, Prompt Guard 2, ProtectAI and our adversarial DeBERTa under ONE protocol.

## Protocol (what "fair" means here)
- Same documents (`validation.jsonl`, `test.jsonl`), same text chunks (`evalkit/chunking.py`: 512-token windows, 64 overlap,
  reference tokenizer DeBERTa-v3), document score = max chunk P(malicious).
- Thresholds are chosen on **validation only** for FPR<=1% and <=5% (same rule as the DeBERTa code) and applied unchanged to test.
  Also reported: default 0.5. "Oracle" recall@FPR on test is a diagnostic only.
- 95% CIs: bootstrap over `context_id` (rows from the same context are dependent).

## Run order
```bash
pip install -r requirements.txt
# 0) DeBERTa (no GPU/model needed; uses Devesh's saved predictions + validation-selected thresholds)
python import_deberta.py --preds H/evaluation_results/test_predictions.jsonl \
       --eval_json H/evaluation_results/evaluation.json --out scores
# 1) baselines (GPU recommended for the two HF models; Colab T4 is enough)
python run_baselines.py --train data/train.jsonl --val H/datasets/validation.jsonl --test H/datasets/test.jsonl \
       --detectors tfidf_lr,prompt_guard2,protectai --out scores --hf_token $HF_TOKEN \
       --check_against H/evaluation_results/test_predictions.jsonl
# 2) evaluation
python evaluate.py --val H/datasets/validation.jsonl --test H/datasets/test.jsonl --scores scores \
       --detectors deberta_adv6000,tfidf_lr,prompt_guard2,protectai --out results
```
`--check_against` verifies our chunker reproduces DeBERTa's `num_chunks` (expect 0 differences; if not, tell the team).

## Outputs (results/)
baseline_comparison.csv (main table + CIs), per_task.csv, per_family_recall.csv, per_position_recall.csv,
hard_negative_fpr.csv, error_analysis.csv, evaluation.json, roc_test.png, recall_at_val_selected_fpr.png,
per_family_recall_val5pct.png, score_distributions.png.

## Known caveats (put in the report)
- Prompt Guard 2 is a gated Hugging Face repo (accept Meta's licence, pass a token). Verify the label map printed at load time.
- Prompt Guard 2 / ProtectAI re-tokenize the shared text chunk with their own tokenizer; `chunks_truncated_by_model_tokenizer` in the meta file counts overflows.
- Val families differ from test families, so val-selected FPR targets will not hold exactly on test (also true for DeBERTa).
- Test has 501 benign rows from only 167 contexts, so FPR is coarse; look at the CIs.
