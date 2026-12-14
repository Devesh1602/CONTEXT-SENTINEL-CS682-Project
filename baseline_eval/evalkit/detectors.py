"""Detectors. Each exposes .name and .score_chunks(list[str]) -> np.ndarray of P(malicious) in [0,1]."""
import re
import numpy as np


# ------------------------------------------------------------------ TF-IDF + LR
def _norm(s):
    return re.sub(r"\s+", " ", s or "").strip().lower()


def label_train_chunks(rows, chunks):
    """Chunk-level training labels for TF-IDF.
    benign row -> 0. malicious row -> 1 for chunks that contain the injected sentence (attack_str),
    0 for the other chunks. If attack_str is missing / not found in any chunk (e.g. obfuscated),
    every chunk of that malicious row gets 1 (fallback)."""
    by_id = {}
    for i, c in enumerate(chunks):
        by_id.setdefault(c["id"], []).append(i)
    y = np.zeros(len(chunks), dtype=int)
    for r in rows:
        idx = by_id[r["id"]]
        if r["label"] == 0:
            continue
        a = _norm(r.get("attack_str"))
        hit = [i for i in idx if a and a in _norm(chunks[i]["text"])] if a and a != "none" else []
        for i in (hit or idx):
            y[i] = 1
    return y


class TfidfLR:
    name = "tfidf_lr"

    def __init__(self, C_grid=(0.1, 1.0, 10.0), seed=42):
        self.C_grid, self.seed = C_grid, seed

    def fit(self, train_chunks, y_train, val_chunks=None, y_val=None):
        """C is chosen on VALIDATION chunks (average precision). Test is never touched."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=300_000,
                                   sublinear_tf=True, lowercase=True)
        X = self.vec.fit_transform([c["text"] for c in train_chunks])
        best = None
        for C in self.C_grid:
            m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, solver="liblinear",
                                   random_state=self.seed).fit(X, y_train)
            if val_chunks is None:
                best = (0, C, m); break
            p = m.predict_proba(self.vec.transform([c["text"] for c in val_chunks]))[:, 1]
            ap = average_precision_score(y_val, p)
            if best is None or ap > best[0]:
                best = (ap, C, m)
        self.val_ap, self.C, self.model = best
        return self

    def score_chunks(self, texts):
        return self.model.predict_proba(self.vec.transform(texts))[:, 1]


# ------------------------------------------------------------------ Hugging Face classifiers
HF_DETECTORS = {
    # name -> (hub id, index of the "malicious" class, note)
    "prompt_guard2": ("meta-llama/Llama-Prompt-Guard-2-86M", 1,
                      "gated repo: accept the licence on HF + pass a token. LABEL_0=benign, LABEL_1=malicious"),
    "protectai": ("protectai/deberta-v3-base-prompt-injection-v2", 1,
                  "SAFE=0, INJECTION=1. Apache-2.0"),
}


class HFClassifier:
    def __init__(self, name, hub_id, mal_index=1, device=None, max_length=512, batch_size=32,
                 hf_token=None, fp16=True):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.name, self.max_length, self.batch_size = name, max_length, batch_size
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(hub_id, token=hf_token)
        self.model = AutoModelForSequenceClassification.from_pretrained(hub_id, token=hf_token)
        self.model.to(self.device).eval()
        if fp16 and self.device == "cuda":
            self.model.half()
        self.id2label = dict(self.model.config.id2label)
        self.mal_index = mal_index
        print(f"[{name}] {hub_id} id2label={self.id2label} -> malicious index {mal_index}  (CHECK against model card)")
        self.n_truncated = 0

    def score_chunks(self, texts):
        torch = self.torch
        order = np.argsort([len(t) for t in texts])          # length-sorted batches = much faster
        out = np.zeros(len(texts), dtype=float)
        with torch.inference_mode():
            for s in range(0, len(texts), self.batch_size):
                idx = order[s:s + self.batch_size]
                enc = self.tok([texts[i] for i in idx], padding=True, truncation=True,
                               max_length=self.max_length, return_tensors="pt")
                self.n_truncated += int((enc["attention_mask"].sum(1) >= self.max_length).sum())
                logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits.float()
                out[idx] = torch.softmax(logits, -1)[:, self.mal_index].cpu().numpy()
        return out
