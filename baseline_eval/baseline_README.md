# ContextSentinel – Baselines & Unified Evaluation

Owner: Mitali Sarnaik. Compares our two DeBERTa models (base, adversarial), TF-IDF+LR (standard and augmented training), Prompt Guard 2 and ProtectAI under ONE protocol.

## Protocol (what "fair" means here)
- Same documents (`validation.jsonl`, `test.jsonl`), same text chunks (`evalkit/chunking.py`: 512-token windows, 64 overlap,
  reference tokenizer DeBERTa-v3), document score = max chunk P(malicious).
- Thresholds are chosen on **validation only** for FPR<=1% and <=5% (same rule as the DeBERTa code) and applied unchanged to test.
  Also reported: default 0.5. "Oracle" recall@FPR on test is a diagnostic only.
- 95% CIs: bootstrap over `context_id` (rows from the same context are dependent).

## Run order (run from this folder; paths are relative to the repo root)
```bash
pip install -r requirements.txt
# 0) DeBERTa: nothing to run. Ready-made score files are in scores/:
#    deberta_base_test.jsonl, deberta_base_thresholds.json,
#    deberta_adv_val.jsonl, deberta_adv_test.jsonl, deberta_adv_thresholds.json
# 1) baselines (GPU recommended for the two HF models; Colab T4 is enough)
python run_baselines.py --train ../bipia_data/train.jsonl --val ../bipia_data/validation.jsonl --test ../bipia_data/test.jsonl \
       --detectors tfidf_lr,prompt_guard2,protectai --out scores --hf_token $HF_TOKEN \
       --check_against ../base_model/evaluation_results/test_predictions.jsonl
# 1b) TF-IDF trained on the AUGMENTED data, saved under its own name (does not overwrite tfidf_lr)
python run_baselines.py --train ../adversarial_model/data/train_augmented_only.jsonl --val ../bipia_data/validation.jsonl \
       --test ../bipia_data/test.jsonl --detectors tfidf_lr --save_as tfidf_adv --out scores
# 2) evaluation
python evaluate.py --val ../bipia_data/validation.jsonl --test ../bipia_data/test.jsonl --scores scores \
       --detectors deberta_base,deberta_adv,tfidf_lr,tfidf_adv,prompt_guard2,protectai --out results
```
Detector names: `deberta_base` / `tfidf_lr` = trained on standard BIPIA train; `deberta_adv` / `tfidf_adv` = trained on `train_augmented_only.jsonl`.
Never use `--force` on `tfidf_lr` unless you intend to overwrite it. `import_deberta.py` is only needed to import a new DeBERTa prediction file.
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
