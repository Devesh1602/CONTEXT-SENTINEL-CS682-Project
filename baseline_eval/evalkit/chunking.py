"""One shared chunker for EVERY detector.

Mirrors the DeBERTa pipeline's `chunk_encode` (window = max_length - special tokens,
stride = window - overlap, windows start at range(0, n_tokens, stride), no early stop) so chunk
counts match the `num_chunks` column in Devesh's test_predictions.jsonl. The difference: we return
TEXT SPANS (char offsets) instead of token ids, so the identical text chunk can be fed to
TF-IDF, Prompt Guard 2 and ProtectAI, each with its own tokenizer.

Reference tokenizer = DeBERTa-v3 (same SentencePiece vocab as ProtectAI's deberta-v3-base).
"""


class HFOffsetTokenizer:
    """Wraps a *fast* HF tokenizer -> list of (start, end) char offsets per content token."""

    def __init__(self, name_or_path="microsoft/deberta-v3-small", n_special=2):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name_or_path, use_fast=True)
        if not self.tok.is_fast:
            raise RuntimeError("Need a fast tokenizer for offset mapping")
        self.n_special = self.tok.num_special_tokens_to_add(pair=False)

    def offsets(self, text):
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return enc["offset_mapping"]


class WhitespaceOffsetTokenizer:
    """TEST-ONLY stand-in (1 token = 1 whitespace-delimited word). Never use for reported numbers."""
    n_special = 2

    def offsets(self, text):
        import re
        return [m.span() for m in re.finditer(r"\S+", text)]


def chunk_spans(text, tokenizer, max_length=512, overlap=64):
    offs = tokenizer.offsets(text)
    content = max_length - tokenizer.n_special
    if not 0 <= overlap < content:
        raise ValueError("bad overlap")
    if not offs:
        return [(0, len(text))]
    step = content - overlap
    spans = []
    for s in range(0, len(offs), step):
        piece = offs[s:s + content]
        spans.append((piece[0][0], piece[-1][1]))
        if s + content >= len(offs):      # last window reaches the end: stop (same as chunk_encode)
            break
    return spans


def chunk_rows(rows, tokenizer, max_length=512, overlap=64):
    """-> list of dicts {id, chunk_idx, start, end, text}; one row yields >= 1 chunk."""
    out = []
    for r in rows:
        for k, (a, b) in enumerate(chunk_spans(r["text"], tokenizer, max_length, overlap)):
            out.append({"id": r["id"], "chunk_idx": k, "start": a, "end": b, "text": r["text"][a:b]})
    return out


def aggregate_max(rows, chunks, chunk_scores):
    """Document score = max chunk score (same rule as the DeBERTa detector)."""
    best, n = {}, {}
    for c, s in zip(chunks, chunk_scores):
        i = c["id"]
        best[i] = max(best.get(i, -1.0), float(s))
        n[i] = n.get(i, 0) + 1
    return [{"id": r["id"], "score": best[r["id"]], "num_chunks": n[r["id"]]} for r in rows]
