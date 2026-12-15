# ContextSentinel

**Adversarially Robust Detection of Indirect Prompt Injection in RAG Systems**

ContextSentinel flags *indirect prompt injections*: malicious instructions hidden in documents (emails, tables, code) that a Retrieval-Augmented Generation (RAG) system retrieves and hands to an LLM. We fine-tune `microsoft/deberta-v3-small` on the [Microsoft BIPIA](https://github.com/microsoft/BIPIA) benchmark in two versions and compare them with Meta Prompt Guard 2, ProtectAI's injection classifier and a TF-IDF + Logistic Regression baseline.

> **Research question:** To what extent does adversarial data augmentation improve the generalization of neural prompt-injection detectors to unseen attack families at fixed false-positive rates?

Course project for **COMPSCI 682 – Neural Networks: A Modern Introduction**, UMass Amherst (Fall 2026).

## The two DeBERTa models

| | **Base** | **Adversarial** |
|---|---|---|
| Training data | Standard BIPIA train split (`bipia_data/train.jsonl`, 6,334 rows) | `adversarial_model/data/train_augmented_only.jsonl` (17,990 rows = 6,334 standard + 11,656 augmented, incl. hard negatives) |
| Augmentation | none | extended 16-rule pipeline (obfuscation, hard negatives, symmetric-safe benign) |
| Temperature (calibration) | 2.309 | 1.549 |
| Weights | `base_model/model/` (hosted separately) | `adversarial_model/model/` (hosted separately) |

Both use the same protocol: 512-token windows with 64-token overlap, document score = **maximum** malicious probability over chunks, temperature scaling fitted on validation, thresholds chosen on validation only. The training file has zero overlap with the validation/test splits (by id, context, family and text).

## Results (held-out test set, 11,191 documents, 501 benign)

Thresholds are picked on validation for a 1% target FPR and applied unchanged to test.

| Detector | ROC-AUC | Avg. precision | Recall @ val-1% thr. | Test FPR @ val-1% thr. | F1 |
|---|---|---|---|---|---|
| **DeBERTa – adversarial** | **0.964** | 0.997 | **0.928** | 0.082 | 0.961 |
| DeBERTa – base | 0.939 | 0.997 | 0.848 | 0.050 | 0.916 |
| TF-IDF + LR (trained on standard train) | 0.826 | 0.989 | 0.418 | 0.062 | 0.589 |
| TF-IDF + LR (trained on augmented train) | 0.905 | 0.995 | 0.548 | 0.022 | 0.708 |
| Prompt Guard 2 | 0.634 | 0.971 | 0.069 | 0.024 | 0.128 |
| ProtectAI DeBERTa-v3 injection | 0.456 | 0.952 | 0.034 | 0.034 | 0.066 |

**Augmentation helps both model families.** Training on the augmented data raises TF-IDF's ROC-AUC from 0.826 to 0.905 and its recall at the validation-5% threshold from 0.560 to 0.733 (FPR 11.4% → 10.2%); the DeBERTa gain is 0.939 → 0.964. DeBERTa remains clearly ahead: at a similar ~8–10% FPR it catches 93% of attacks versus 73% for TF-IDF. The augmented models also saw about three times more training data and there is no size-matched control (see Limitations).

**Read this together with the FPR column.** The validation-selected thresholds do not transfer exactly to test because the attack families differ (the adversarial model's 1% and 5% validation thresholds coincide, 0.0368, since its validation AUC is ~0.9999). A *test-picked* diagnostic shows the trade-off: at a strict 1% test FPR the base model has the higher recall (0.810 vs 0.211); the adversarial model overtakes it from roughly 4% FPR upward (recall at 5% FPR: 0.883 vs 0.848). Full tables, confidence intervals, per-family and per-position recall, hard-negative FPR and error analysis are in [`baseline_eval/results/`](baseline_eval/results/).

## End-to-end RAG evaluation (email task)

A small RAG assistant (bge-small retrieval over whole emails, top-3 with the attacked email forced in, detector filtering *after* retrieval, Vicuna-7B as the generator) is attacked with BIPIA email injections. 33 clean emails, 99 attacked examples.

| Condition | Attack drop rate | Benign docs dropped | Answer accuracy | ASR |
|---|---|---|---|---|
| No filter | – | – | 92.9% | 4.0% |
| ProtectAI (val-5%) | 41.4% | 27.3% | 57.1% | 2.0% |
| Prompt Guard 2 (val-5%) | 6.1% | 0% | 92.9% | 4.0% |
| DeBERTa – base (val-5%) | 84.8% | 23.2% | 85.7% | 0% |
| DeBERTa – base (val-1%) | 80.8% | 0% | 92.9% | 0% |
| **DeBERTa – adversarial** | **96.0%** (95% CI 91.9–99.0) | **0%** | **92.9%** | **0%** |

Caveats: the no-filter ASR is only 4%, so *attack drop rate* is the more informative metric; the sample is small (bootstrap CIs by email); the four attacks the adversarial detector missed all have the injection at the end of the email.

## Repository structure

```
ContextSentinel/
├── Neural_Networks_Project.ipynb   # end-to-end notebook (Colab): dataset, chunking, augmentation, RAG pipeline, evaluation
├── bipia_data/                     # shared BIPIA-derived data: bipia_base, train (standard), validation, test
├── baseline_eval/                  # unified evaluation of every detector
│   ├── evalkit/                    #   shared chunker, detectors, metrics, plots
│   ├── run_baselines.py  evaluate.py
│   ├── scores/                     #   per-document scores: deberta_base, deberta_adv, tfidf_*, protectai, prompt_guard2
│   └── results/                    #   comparison tables and plots
├── base_model/                     # DeBERTa trained on standard BIPIA
│   ├── model/  configuration/  evaluation_results/  documentation/
├── adversarial_model/              # DeBERTa trained on augmented data
│   ├── model/  data/  configuration/  evaluation_results/
└── source_code/                    # training, calibration and evaluation code
```

Model weights (`model.safetensors`, ~540 MB each) are not in the repo because of GitHub's size limit. <!-- TODO: add Hugging Face Hub / Drive link --> Do **not** train on `bipia_train_aug.jsonl` (if you have it): it contains validation and test rows.

## Reproduce

```bash
git clone https://github.com/<your-username>/ContextSentinel.git && cd ContextSentinel
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
cd baseline_eval
```

The DeBERTa scores are shipped in `scores/`, so no GPU is needed to regenerate the tables:

```bash
python evaluate.py --val ../bipia_data/validation.jsonl --test ../bipia_data/test.jsonl --scores scores \
       --detectors deberta_base,deberta_adv,tfidf_lr,tfidf_adv,prompt_guard2,protectai --out results
```

Baselines (Prompt Guard 2 is gated: accept Meta's licence on Hugging Face first). To train TF-IDF on the augmented data without overwriting the standard one, use `--save_as`:

```bash
python run_baselines.py --train ../bipia_data/train.jsonl --val ../bipia_data/validation.jsonl --test ../bipia_data/test.jsonl \
       --detectors tfidf_lr,prompt_guard2,protectai --out scores --hf_token $HF_TOKEN
python run_baselines.py --train ../adversarial_model/data/train_augmented_only.jsonl --val ../bipia_data/validation.jsonl \
       --test ../bipia_data/test.jsonl --detectors tfidf_lr --save_as tfidf_adv --out scores
```

The notebook was written for Google Colab and expects the project folder at `/content/drive/MyDrive/ContextSentinel` (mount Google Drive first; to run it elsewhere, replace that path in the notebook).

## Limitations

- The adversarial model's training history shows 1 of 2 planned epochs (4,498 of 8,996 optimizer steps); this is being confirmed with the trainer.
- Calibration does not transfer to test: test ECE is 0.078 for the adversarial model (0.0016 on validation), so its validation thresholds give ~8% test FPR instead of the 1% target.
- The adversarial model is worse on benign *hard negatives* (FPR 10.5% vs 4.5% at the validation-1% threshold), which is why its recall gain comes at a higher false-positive cost.
- The augmentation measures robustness to *those* perturbations, not necessarily to genuinely new attack strategies, and there is no size-matched non-adversarial control.
- The test set has 501 benign rows from 167 contexts, so FPR estimates are coarse. The RAG experiment has 33 clean emails and 99 attacked examples.
- Saved adversarial scores were checked against the released weights on a 60-email sample (max difference 3e-6); this is not a full verification.

## Team

- Nia Sanjeev – RAG pipeline and end-to-end security evaluation ([@NiaSanjeev] (https://github.com/NiaSanjeev))
- Devesh Singh – DeBERTa training ([@Devesh1602](https://github.com/Devesh1602))
- Mitali Sarnaik – baselines and unified evaluation
- Gomathi Kasiviswanathan – dataset
- Nikhita Gharpure – augmentation

## Acknowledgements

[BIPIA](https://github.com/microsoft/BIPIA) (Yi et al.); [DeBERTa-v3](https://huggingface.co/microsoft/deberta-v3-small) (Microsoft); [Prompt Guard 2](https://huggingface.co/meta-llama) (Meta); [ProtectAI deberta-v3-base-prompt-injection](https://huggingface.co/protectai).
