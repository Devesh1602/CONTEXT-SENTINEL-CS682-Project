# Adversarial DeBERTa (trained on augmented data)

- Weights + tokenizer + config: `model/` (model.safetensors is too big for GitHub; keep it in Drive)
- Training data: `data/train_augmented_only.jsonl` (17,990 rows = 6,334 standard BIPIA + 11,656 augmented, incl. hard negatives)
- Training history: `configuration/training_history.json` (history shows 1 of 2 planned epochs, 4,498 of 8,996 steps; being confirmed with Devesh)
- Calibration: temperature 1.5486 (`evaluation_results/temperature_scaler.pt`)
- Test predictions / metrics: `evaluation_results/`
- Do NOT train on `bipia_train_aug.jsonl`: it contains validation/test rows.
