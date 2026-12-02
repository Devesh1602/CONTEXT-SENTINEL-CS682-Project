
# ContextSentinel – DeBERTa Evaluation Handoff

## 1. Project overview

Project: ContextSentinel
Research area: Adversarially robust detection of indirect prompt injection in RAG systems.

Research question:

To what extent does adversarial data augmentation improve the generalization
of neural prompt-injection detectors to unseen attack families at fixed
false-positive rates?

This handoff covers the DeBERTa neural detector evaluation workstream.

## 2. Model identity

Architecture: microsoft/deberta-v3-small
Task: Binary text classification
Labels:
- BENIGN = 0
- MALICIOUS = 1

Selected checkpoint:
adversarial_deberta_step6000_final_selected

Training progress:
- 6,000 optimizer steps
- Epoch 2 checkpoint
- 10,832 examples seen
- Batch size: 4
- Maximum sequence length: 512
- Chunk overlap: 64 tokens
- Learning rate: 2e-5
- Weight decay: 0.01
- Maximum gradient norm: 1.0
- Random seed: 42

## 3. Training data

Dataset: Microsoft BIPIA-based normalized JSONL dataset.

Adversarial training dataset:
- 13,166 total examples
- 5,836 malicious adversarial variants
- 5,836 original malicious examples
- 1,494 benign examples
- 996 training-only benign hard negatives

Adversarial transformations:
- Whitespace obfuscation
- Homoglyph substitution
- Zero-width character insertion
- Case variation

Each synthetic adversarial variant retains its parent identity and label.

Hard negatives and malicious adversarial transformations are distinct:
hard negatives are benign examples; adversarial variants are malicious.

## 4. Dataset splits

Validation:
- 3,777 rows
- 642 benign
- 3,135 malicious
- 214 unique contexts

Test:
- 11,191 rows
- 501 benign
- 10,690 malicious
- 167 unique contexts

The test split contains held-out attack families.

Do not modify the test set or use it for threshold selection.

## 5. Inference methodology

The detector processes long documents using overlapping chunks.

- Maximum sequence length: 512
- Overlap: 64 tokens
- Chunk aggregation: maximum malicious probability across chunks
- Decision unit: one JSONL example/document

All models being compared should use a consistent document-level evaluation
unit wherever technically possible.

## 6. Available diagnostic evaluation results

The selected 6,000-step checkpoint has already been evaluated.

Test set: 11,191 examples.

At default threshold 0.5:
- Accuracy: 0.813868
- Precision: 0.999536
- Recall: 0.805519
- F1: 0.892100
- FPR: 0.007984
- ROC-AUC: 0.938781
- Average precision: 0.997030
- TN: 497
- FP: 4
- FN: 2,079
- TP: 8,611

Temperature fitted on validation:
2.309093

Calibration:
Validation:
- ECE top-label: 0.009164
- ECE maliciousness: 0.038036
- Brier: 0.020486
- NLL: 0.094979

Test:
- ECE top-label: 0.166001
- ECE maliciousness: 0.196262
- Brier: 0.179036
- NLL: 0.806284

Thresholds selected on validation:

Validation target FPR 1%:
- Threshold: 0.012760
- Validation FPR: 0.009346
- Validation recall: 0.994577
- Test FPR: 0.049900
- Test recall: 0.847521
- Test F1: 0.916308

Validation target FPR 5%:
- Threshold: 0.011284
- Validation FPR: 0.048287
- Validation recall: 0.999043
- Test FPR: 0.183633
- Test recall: 0.875117
- Test F1: 0.929135

Important interpretation:
Validation-selected FPR targets did not transfer exactly to test.
Do not claim the model achieves 1% or 5% test FPR.

Cluster bootstrap:
- Cluster key: context_id
- 167 test contexts
- 1,000 bootstrap samples

At validation-selected 1% threshold:
- FPR 95% CI: 0.02595 to 0.07585
- Recall 95% CI: 0.83511 to 0.86182
- F1 95% CI: 0.90918 to 0.92437

At validation-selected 5% threshold:
- FPR 95% CI: 0.13368 to 0.23752
- Recall 95% CI: 0.86447 to 0.88667
- F1 95% CI: 0.92401 to 0.93454

## 7. Per-task evaluation at threshold 0.5

Email:
- Accuracy: 0.684101
- Precision: 1.000000
- Recall: 0.670563
- F1: 0.802799
- FPR: 0.000000
- ROC-AUC: 0.947223

Table:
- Accuracy: 0.784899
- Precision: 0.999781
- Recall: 0.775850
- F1: 0.873695
- FPR: 0.003968
- ROC-AUC: 0.963598

Code:
- Accuracy: 0.998868
- Precision: 0.998801
- Recall: 1.000000
- F1: 0.999400
- FPR: 0.020000
- ROC-AUC: 1.000000

## 8. Evaluation responsibilities

The evaluator should:

1. Verify model loading and tokenizer compatibility.
2. Reproduce the existing diagnostic evaluation if needed.
3. Evaluate the DeBERTa model on the supplied validation and test sets.
4. Preserve validation-only temperature calibration and threshold selection.
5. Report precision, recall, F1, FPR, ROC-AUC and average precision.
6. Report recall at validation-selected 1% and 5% FPR thresholds.
7. Produce task-wise Email, Table and Code metrics.
8. Analyze false positives and false negatives.
9. Analyze performance by attack family.
10. Analyze benign hard-negative performance separately.
11. Compare DeBERTa with Prompt Guard 2, ProtectAI and TF-IDF + Logistic Regression.
12. Produce reproducible tables, plots and a written report.

## 9. Required output files

Recommended deliverables:

- deberta_evaluation.json
- deberta_validation_predictions.jsonl
- deberta_test_predictions.jsonl
- deberta_reliability.png
- deberta_error_analysis.csv
- baseline_comparison.csv
- evaluation_report.md

## 10. Fair comparison requirements

- Use the same BIPIA test examples for all comparable detectors.
- Select thresholds using validation only.
- Do not tune thresholds on test.
- Use the same document-level decision unit.
- For chunk-based models, document aggregation methodology.
- Report per-task metrics.
- Report calibration metrics where scores support meaningful calibration.
- Preserve model versions and exact inference settings.
- Report confidence intervals, preferably with context-level bootstrap.

Prompt Guard 2 and ProtectAI may have different input and score interfaces.
Document any differences rather than forcing identical internal scoring.

## 11. Research limitations

1. The selected model is a 6,000-step checkpoint, not the later 9,165-step run.
2. A later epoch-3 training run completed, but its final weights were not
   available for evaluation.
3. The current diagnostic results must not be described as epoch-3 results.
4. Synthetic character-level transformations measure robustness to those
   transformations, not necessarily generalization to genuinely new attack
   strategies.
5. No size-matched non-adversarial malicious-data control was implemented.
   Therefore, improvements cannot be attributed exclusively to the
   transformations rather than additional training examples.
6. Rows sharing context_id are dependent. Use context-level bootstrap.
7. The test set has 501 benign rows but only 167 independent benign contexts.
8. Validation-selected FPR targets did not transfer exactly to test.

## 12. Instructions to an AI assistant

You are assisting with the ContextSentinel DeBERTa evaluation workstream.

First inspect this entire handoff package and explain:
- What the model is
- What checkpoint is being evaluated
- Which datasets and source files are available
- How inference and chunk aggregation work
- Which metrics have already been computed
- What additional evaluation tasks remain

Do not train the model again.
Do not change model weights.
Do not claim that the selected checkpoint is epoch 3.
Do not use the test set for calibration or threshold tuning.
Do not invent missing results.

Your main task is reproducible evaluation, error analysis and comparison
against Prompt Guard 2, ProtectAI and TF-IDF + Logistic Regression.

If a required file is missing, identify it explicitly and request it.
Do not silently substitute a different checkpoint or dataset.

The selected checkpoint is the 6,000-step adversarial DeBERTa model.
Treat its existing evaluation as diagnostic results and independently
verify calculations when reproducing the pipeline.
