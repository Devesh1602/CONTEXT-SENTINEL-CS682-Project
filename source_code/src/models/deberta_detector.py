import torch

MODEL_NAME = "microsoft/deberta-v3-small"

LABEL2ID = {"BENIGN": 0, "MALICIOUS": 1}
ID2LABEL = {0: "BENIGN", 1: "MALICIOUS"}


def load_detector(model_name=MODEL_NAME, device=None):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # Force FP32 parameters for numerically stable AdamW training.
    model = model.float()

    if device is not None:
        model.to(device)
    return tokenizer, model


def load_checkpoint(checkpoint_dir, device=None):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    if device is not None:
        model.to(device)
    return tokenizer, model


@torch.inference_mode()
def predict_texts(
    tokenizer,
    model,
    texts,
    max_length=512,
    batch_size=16,
    temperature=1.0,
    overlap_tokens=64,
):
    """Predict row-level probabilities using the training-time max-chunk rule."""
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    if max_length <= 0 or batch_size <= 0:
        raise ValueError("max_length and batch_size must be positive")
    if not 0 <= overlap_tokens < max_length - tokenizer.num_special_tokens_to_add(False):
        raise ValueError("Invalid overlap_tokens for max_length")

    model.eval()
    device = next(model.parameters()).device
    if not texts:
        return {"logits": [], "probabilities": [], "predictions": [], "num_chunks": []}

    from src.training.train import chunk_encode

    all_features = []
    owner = []
    chunk_counts = []
    for row_index, text in enumerate(texts):
        windows = chunk_encode(text, tokenizer, max_length, overlap_tokens)
        chunk_counts.append(len(windows))
        all_features.extend(windows)
        owner.extend([row_index] * len(windows))

    chunk_logits = []
    for start in range(0, len(all_features), batch_size):
        features = all_features[start:start + batch_size]
        encoded = tokenizer.pad(features, padding=True, return_tensors="pt")
        encoded = {
            key: value.to(device)
            for key, value in encoded.items()
            if key in ("input_ids", "attention_mask")
        }
        chunk_logits.append(model(**encoded).logits.cpu())

    logits = torch.cat(chunk_logits)
    chunk_probabilities = torch.softmax(logits, dim=-1)[:, 1]
    owner_tensor = torch.tensor(owner, dtype=torch.long)
    row_scores = torch.stack([
        chunk_probabilities[owner_tensor == i].max()
        for i in range(len(texts))
    ])
    row_logits = torch.stack(
        (torch.log1p(-row_scores.clamp(1e-7, 1 - 1e-7)),
         torch.log(row_scores.clamp(1e-7, 1 - 1e-7))),
        dim=1,
    )
    probabilities = torch.softmax(row_logits / temperature, dim=-1)
    return {
        "logits": row_logits.tolist(),
        "probabilities": probabilities.tolist(),
        "predictions": probabilities.argmax(-1).tolist(),
        "num_chunks": chunk_counts,
    }
