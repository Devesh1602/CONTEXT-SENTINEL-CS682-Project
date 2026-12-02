# ContextSentinel

**Adversarially Robust Detection of Indirect Prompt Injection in RAG Systems**

ContextSentinel is a neural detector that flags *indirect prompt injections*: malicious instructions hidden inside documents (emails, tables, code) that a Retrieval-Augmented Generation (RAG) system retrieves and passes to an LLM. We fine-tune `microsoft/deberta-v3-small` on the [Microsoft BIPIA](https://github.com/microsoft/BIPIA) benchmark with adversarial data augmentation. We then compare it with Meta Prompt Guard 2, ProtectAI's injection classifier, and a TF-IDF + Logistic Regression baseline on attack families **held out from training**.

> **Research question:** To what extent does adversarial data augmentation improve the generalization of neural prompt-injection detectors to unseen attack families at fixed false-positive rates?

Course project for **COMPSCI 682 – Neural Networks: A Modern Introduction**, University of Massachusetts Amherst (Fall 2026).

---

## Highlights

- **Detector:** DeBERTa-v3-small binary classifier (BENIGN / MALICIOUS), selected checkpoint at 6,000 optimizer steps (epoch 2).
- **Adversarial augmentation:** whitespace obfuscation, homoglyph substitution, zero-width character insertion, and case variation, plus benign *hard negatives*.
- **Long-document inference:** 512-token sliding windows with 64-token overlap. The document score is the **maximum** malicious probability across chunks.
- **Calibration:** temperature scaling fitted on validation only (T = 2.31).
- **Fair evaluation protocol:** every detector sees the same documents and chunks. Thresholds are picked on validation only, and 95% CIs come from a context-level cluster bootstrap.

## Results (held-out test set, 11,191 documents)

Thresholds were chosen on validation for a target FPR and then applied unchanged to test.

| Detector | ROC-AUC | Avg. Precision | Recall @ val-1% thr. | Test FPR @ val-1% thr. | F1 @ val-1% thr. |
|---|---|---|---|---|---|
| **DeBERTa-v3-small (adversarial, ours)** | **0.939** | **0.997** | **0.848** | 0.050 | **0.916** |
| TF-IDF + Logistic Regression | 0.826 | 0.989 | 0.418 | 0.062 | 0.589 |
| Prompt Guard 2 | 0.634 | 0.971 | 0.069 | 0.024 | 0.128 |
| ProtectAI DeBERTa-v3 injection | 0.456 | 0.952 | 0.034 | 0.034 | 0.066 |

At the default 0.5 threshold, the DeBERTa detector reaches precision 0.9995, recall 0.806 and FPR 0.008 (4 false positives out of 501 benign documents).

**Per task (DeBERTa, threshold 0.5):**

| Task | Recall | FPR | ROC-AUC |
|---|---|---|---|
| Email | 0.671 | 0.000 | 0.947 |
| Table | 0.776 | 0.004 | 0.964 |
| Code | 1.000 | 0.020 | 1.000 |

Full tables, confidence intervals, per-attack-family recall, hard-negative FPR and error analysis are in [`baseline_eval/results/`](baseline_eval/results/) and [`evaluation_results/evaluation.json`](evaluation_results/evaluation.json).

<p align="center">
  <img src="baseline_eval/results/roc_test.png" width="45%" alt="ROC curves on test"/>
  <img src="evaluation_results/test_reliability.png" width="45%" alt="Reliability diagram on test"/>
</p>

## Repository structure

```
ContextSentinel/
├── Neural_Networks_Project.ipynb   # End-to-end notebook: dataset build, chunking, augmentation, RAG pipeline, evaluation (Colab)
├── source_code/
│   ├── src/
│   │   ├── data/schema.py              # JSONL I/O
│   │   ├── models/deberta_detector.py  # Model loading + chunked inference
│   │   ├── training/train.py           # Training loop (class weighting, early stopping, resumable checkpoints)
│   │   ├── calibration/                # Temperature scaling + calibration metrics (ECE, Brier, NLL)
│   │   └── evaluation/                 # Metrics, threshold selection at fixed FPR, cluster bootstrap, reliability plot
│   └── scripts/calibrate_evaluate_resumable.py
├── baseline_eval/                  # Unified evaluation of DeBERTa vs. Prompt Guard 2, ProtectAI, TF-IDF+LR
│   ├── evalkit/                    # Shared chunker, detectors, metrics, plots
│   ├── run_baselines.py · evaluate.py · import_deberta.py
│   ├── scores/                     # Per-document scores for each detector
│   └── results/                    # Comparison tables (CSV) and plots
├── data/                           # BIPIA-derived dataset: base, train, validation, test (JSONL)
├── datasets/                       # Validation/test copies used by the evaluation package
├── model/                          # Tokenizer + config of the selected checkpoint (weights not in repo)
├── configuration/                  # Training config and training histories
├── evaluation_results/             # Calibrated test predictions, metrics, temperature scaler
└── documentation/                  # Handoff report and notes
```

## Data

The dataset is built from Microsoft's BIPIA benchmark (Email QA, Table QA and Code QA tasks). Each JSONL row is one document with fields including `text`, `label` (0 = benign, 1 = malicious), `task`, `family`, `attack_name`, `position`, `context_id` and `is_hard_negative`.

| Split | Rows | Benign | Malicious | Unique contexts |
|---|---|---|---|---|
| Train (adversarial) | 13,166 | 1,494 + 996 hard negatives | 5,836 original + 5,836 adversarial variants | – |
| Validation | 3,777 | 642 | 3,135 | 214 |
| Test (held-out families) | 11,191 | 501 | 10,690 | 167 |

## Getting started

```bash
git clone https://github.com/<your-username>/ContextSentinel.git
cd ContextSentinel
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Model weights

The trained weights (`model.safetensors`, about 570 MB) are **not stored in this repository** because they exceed GitHub's file size limit. `model/` holds only the tokenizer and config. To run inference, download the weights from <!-- TODO: add Hugging Face Hub / Google Drive link --> and put them in `model/`.

### Reproduce the baseline comparison

Run these from `baseline_eval/`. The DeBERTa step needs no GPU because it uses the saved predictions.

```bash
cd baseline_eval

# 0) Import DeBERTa's saved predictions and validation-selected thresholds
python import_deberta.py --preds ../evaluation_results/test_predictions.jsonl \
       --eval_json ../evaluation_results/evaluation.json --out scores

# 1) Baselines (GPU recommended; Prompt Guard 2 is gated, so accept Meta's licence on Hugging Face first)
python run_baselines.py --train ../data/train.jsonl --val ../data/validation.jsonl --test ../data/test.jsonl \
       --detectors tfidf_lr,prompt_guard2,protectai --out scores --hf_token $HF_TOKEN

# 2) Unified evaluation -> results/
python evaluate.py --val ../data/validation.jsonl --test ../data/test.jsonl --scores scores \
       --detectors deberta_adv6000,tfidf_lr,prompt_guard2,protectai --out results
```

### Train / calibrate the detector

Run these from `source_code/` so that the `src.*` imports resolve.

```bash
cd source_code
python -m src.training.train --train ../data/train.jsonl --validation ../data/validation.jsonl \
       --output-dir runs/deberta_adv --max-steps 6000

python -m scripts.calibrate_evaluate_resumable --checkpoint runs/deberta_adv/<checkpoint> \
       --validation ../data/validation.jsonl --test ../data/test.jsonl \
       --output-dir ../evaluation_results --cache-dir cache
```

### Notebook

`Neural_Networks_Project.ipynb` was written for Google Colab. It expects the project at `/content/drive/MyDrive/ContextSentinel_Mitali`, so change the `D` path variable to run it somewhere else.

## Limitations

- The selected model is the **6,000-step (epoch 2)** checkpoint. The weights from a later 9,165-step run were not available for evaluation.
- Validation-selected FPR targets **do not transfer exactly** to test: the 1% target gives about 5% test FPR because validation and test attack families differ.
- The character-level adversarial transformations measure robustness to *those* perturbations. They don't necessarily show generalization to genuinely new attack strategies.
- There is no size-matched non-adversarial control, so gains cannot be credited only to the transformations rather than to extra training data.
- The test set has 501 benign rows from just 167 independent contexts, so FPR estimates are coarse. Check the bootstrap CIs.

## Team

<!-- TODO: add team member names and GitHub profiles -->
- Devesh Singh – [@Devesh1602](https://github.com/Devesh1602)
- Mitali Sarnaik
- …

## Acknowledgements

- [BIPIA](https://github.com/microsoft/BIPIA) – Yi et al., *Benchmarking and Defending Against Indirect Prompt Injection Attacks on Large Language Models*.
- [DeBERTa-v3](https://huggingface.co/microsoft/deberta-v3-small) (Microsoft), [Prompt Guard 2](https://huggingface.co/meta-llama) (Meta), [ProtectAI deberta-v3-base-prompt-injection](https://huggingface.co/protectai).
