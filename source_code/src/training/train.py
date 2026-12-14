"""Train DeBERTa-v3-small with chunk-level multiple-instance learning.

Each JSONL row is one labeled example. Long rows are split into overlapping
windows. The row score is the maximum malicious probability among its windows.
Training finds the winning window without gradients, then recomputes only that
window with gradients. This is a memory-bounded hard max-instance gradient
approximation. The winning chunk is selected with dropout disabled, then
recomputed with training dropout;
the selected instance can therefore differ stochastically from the final max.
"""
import argparse
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from src.data.schema import read_jsonl
from src.models.deberta_detector import load_detector


class TextDataset(Dataset):
    """Dataset with a lazy CPU-side tokenization cache reused across epochs."""
    def __init__(self, rows, tokenizer=None, max_length=512, overlap_tokens=64,
                 cache_tokenization=True):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.overlap_tokens = overlap_tokens
        self.cache_tokenization = cache_tokenization
        self._cache = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.tokenizer is None:
            return row
        if self.cache_tokenization and index in self._cache:
            encoded = self._cache[index]
        else:
            encoded = chunk_encode(
                row["text"], self.tokenizer, self.max_length, self.overlap_tokens
            )
            if self.cache_tokenization:
                self._cache[index] = encoded
        return {**row, "_encoded_chunks": encoded}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested=None):
    if requested:
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def chunk_encode(text, tokenizer, max_length, overlap_tokens):
    """Encode a string into overlapping model-ready token windows."""
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    content_limit = max_length - special_tokens

    if content_limit <= 0:
        raise ValueError("max_length is too small for tokenizer special tokens")
    if not 0 <= overlap_tokens < content_limit:
        raise ValueError(
            "overlap_tokens must be >= 0 and smaller than content capacity"
        )

    token_ids = tokenizer.encode(text, add_special_tokens=False)

    if not token_ids:
        fallback = getattr(tokenizer, "unk_token_id", None)
        if fallback is None:
            fallback = getattr(tokenizer, "pad_token_id", None)
        if fallback is None:
            raise ValueError(
                "Tokenizer has neither UNK nor PAD token for empty input"
            )
        token_ids = [fallback]

    step = content_limit - overlap_tokens
    windows = []

    for start in range(0, len(token_ids), step):
        piece = token_ids[start:start + content_limit]

        if hasattr(tokenizer, "prepare_for_model"):
            encoded = tokenizer.prepare_for_model(
                piece,
                add_special_tokens=True,
                truncation=True,
                max_length=max_length,
                return_attention_mask=True,
            )
        elif hasattr(tokenizer, "build_inputs_with_special_tokens"):
            input_ids = tokenizer.build_inputs_with_special_tokens(piece)
            encoded = {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
            }
        else:
            cls_id = getattr(tokenizer, "cls_token_id", None)
            sep_id = getattr(tokenizer, "sep_token_id", None)
            if cls_id is None or sep_id is None:
                raise ValueError(
                    "Tokenizer must support prepare_for_model, "
                    "build_inputs_with_special_tokens, or CLS/SEP tokens"
                )

            input_ids = [cls_id] + piece + [sep_id]
            encoded = {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
            }

        windows.append(encoded)

        if start + content_limit >= len(token_ids):
            break

    return windows

def collate_factory(tokenizer, max_length, overlap_tokens):
    def collate(rows):
        features, group_ids, labels = [], [], []
        for group_index, row in enumerate(rows):
            windows = row.get("_encoded_chunks")
            if windows is None:
                windows = chunk_encode(row["text"], tokenizer, max_length, overlap_tokens)
            features.extend(windows)
            group_ids.extend([group_index] * len(windows))
            labels.append(int(row["label"]))
        padded = tokenizer.pad(features, padding=True, return_tensors="pt")
        group_ids_tensor = torch.tensor(group_ids, dtype=torch.long)
        counts = torch.bincount(group_ids_tensor, minlength=len(rows)).tolist()
        return {
            **padded,
            "group_ids": group_ids_tensor,
            "labels": torch.tensor(labels, dtype=torch.long),
            "num_examples": len(rows),
            "chunk_counts": counts,
        }
    return collate


def model_inputs_from_batch(batch, device, indices=None):
    keys = ("input_ids", "attention_mask", "token_type_ids")
    result = {}
    for key in keys:
        if key in batch:
            tensor = batch[key]
            if indices is not None:
                tensor = tensor[indices]
            result[key] = tensor.to(device)
    return result


def pooled_row_log_probs(chunk_logits, group_ids, num_examples):
    """Max-pool malicious probabilities and return normalized row log-probs."""
    probs = torch.softmax(chunk_logits.float(), dim=-1)[:, 1]
    pooled = torch.stack([
        probs[group_ids == group_index].max()
        for group_index in range(num_examples)
    ]).clamp(1e-7, 1.0 - 1e-7)
    return torch.stack((torch.log1p(-pooled), torch.log(pooled)), dim=1)


def training_row_log_probs(model, batch, device, chunk_batch_size):
    """Memory-bounded hard max-instance forward for training.

    Identify each row's highest-scoring chunk under no_grad in bounded batches,
    then recompute only those chunks with autograd enabled. Because dropout is
    disabled during selection and enabled for the gradient pass, this is a
    stochastic hard-max approximation rather than an exact gradient identity.
    """
    group_ids = batch["group_ids"]
    num_examples = int(batch["num_examples"])
    n_chunks = int(group_ids.numel())
    best_scores = torch.full((num_examples,), -1.0)
    best_indices = torch.full((num_examples,), -1, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        for start in range(0, n_chunks, chunk_batch_size):
            end = min(start + chunk_batch_size, n_chunks)
            indices = torch.arange(start, end)
            logits = model(**model_inputs_from_batch(batch, device, indices)).logits
            scores = torch.softmax(logits.float(), dim=-1)[:, 1].cpu()
            local_groups = group_ids[start:end]
            for group in torch.unique(local_groups).tolist():
                mask = local_groups == group
                masked_scores = scores[mask]
                local_offset = int(torch.argmax(masked_scores))
                global_candidates = indices[mask]
                candidate_index = int(global_candidates[local_offset])
                candidate_score = float(masked_scores[local_offset])
                if candidate_score > float(best_scores[group]):
                    best_scores[group] = candidate_score
                    best_indices[group] = candidate_index
    if torch.any(best_indices < 0):
        raise RuntimeError("At least one training example has no token chunks")
    model.train()
    winner_logits = model(**model_inputs_from_batch(
        batch, device, best_indices
    )).logits
    winner_probs = torch.softmax(winner_logits.float(), dim=-1)[:, 1]
    winner_probs = winner_probs.clamp(1e-7, 1.0 - 1e-7)
    return torch.stack((torch.log1p(-winner_probs), torch.log(winner_probs)), dim=1)


@torch.inference_mode()
def evaluate_loss(model, loader, device, chunk_batch_size):
    """Unweighted validation NLL, matching the untouched validation distribution."""
    model.eval()
    total_nll, total_examples = 0.0, 0
    for batch in loader:
        group_ids = batch["group_ids"]
        n_examples = int(batch["num_examples"])
        n_chunks = int(group_ids.numel())
        max_probs = torch.zeros(n_examples, dtype=torch.float32)
        for start in range(0, n_chunks, chunk_batch_size):
            end = min(start + chunk_batch_size, n_chunks)
            indices = torch.arange(start, end)
            logits = model(**model_inputs_from_batch(batch, device, indices)).logits
            scores = torch.softmax(logits.float(), dim=-1)[:, 1].cpu()
            local_groups = group_ids[start:end]
            for group in torch.unique(local_groups).tolist():
                value = scores[local_groups == group].max()
                max_probs[group] = torch.maximum(max_probs[group], value)
        max_probs = max_probs.clamp(1e-7, 1.0 - 1e-7)
        row_log_probs = torch.stack((torch.log1p(-max_probs), torch.log(max_probs)), dim=1)
        labels = batch["labels"]
        nll = F.nll_loss(row_log_probs, labels, reduction="sum")
        total_nll += float(nll.item())
        total_examples += len(labels)
    return total_nll / max(total_examples, 1)


def compute_class_weights(rows, device):
    labels = torch.tensor([int(row["label"]) for row in rows], dtype=torch.long)
    counts = torch.bincount(labels, minlength=2).float()
    if torch.any(counts == 0):
        raise ValueError("Training data must contain both classes")
    weights = len(labels) / (2.0 * counts)
    print("Training class counts [benign, malicious]:", counts.tolist())
    print("Training class weights [benign, malicious]:", weights.tolist())
    return weights.to(device), counts.tolist()



def capture_rng_state():
    """Capture random states needed for reproducible training resumption."""
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    """Restore random states saved in a resumable checkpoint."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_training_state(path, state):
    """Atomically save a resumable training state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")

    try:
        torch.save(state, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def load_training_state(path, device):
    """Load checkpoint tensors on CPU before restoring device states."""
    return torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )


def train(args):
    """Train with deterministic batch order and resumable checkpoints."""
    max_steps = int(getattr(args, "max_steps", 0) or 0)
    checkpoint_every = int(getattr(args, "checkpoint_every_steps", 500))
    resume = bool(getattr(args, "resume", False))

    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 8:
        raise ValueError("epochs/batch-size must be positive and max-length >= 8")
    if args.chunk_batch_size < 1 or getattr(args, "log_every", 25) < 1:
        raise ValueError("chunk-batch-size and log-every must be positive")
    if args.early_stopping_patience < 1:
        raise ValueError("early-stopping-patience must be positive")
    if max_steps < 0 or checkpoint_every < 1:
        raise ValueError("max_steps must be >= 0 and checkpoint interval >= 1")

    seed_everything(args.seed)
    train_rows = read_jsonl(args.train)
    val_rows = read_jsonl(args.validation)

    hard_negative_rows = [
        row for row in train_rows if bool(row.get("is_hard_negative", False))
    ]
    if any(int(row["label"]) != 0 for row in hard_negative_rows):
        raise ValueError("Training hard-negative rows must have label 0")

    print(
        f"Training rows: {len(train_rows)} "
        f"({len(hard_negative_rows)} hard negatives)",
        flush=True,
    )

    train_ids = {r["id"] for r in train_rows}
    val_ids = {r["id"] for r in val_rows}
    if train_ids & val_ids:
        raise ValueError("Train/validation ID leakage detected")
    if {int(r["label"]) for r in train_rows} != {0, 1}:
        raise ValueError("Training data must contain both classes")

    train_contexts = {
        r.get("context_id") for r in train_rows if r.get("context_id")
    }
    val_contexts = {
        r.get("context_id") for r in val_rows if r.get("context_id")
    }
    if train_contexts & val_contexts:
        raise ValueError("Train/validation context_id leakage detected")

    device = resolve_device(args.device)
    print(f"Using device: {device}", flush=True)

    tokenizer, model = load_detector(args.model_name, device)
    class_weights, class_counts = compute_class_weights(train_rows, device)

    collate = collate_factory(tokenizer, args.max_length, args.overlap_tokens)
    train_dataset = TextDataset(
        train_rows, tokenizer, args.max_length, args.overlap_tokens
    )
    val_dataset = TextDataset(
        val_rows, tokenizer, args.max_length, args.overlap_tokens
    )

    eval_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size or args.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
    )

    batches_per_epoch = (len(train_rows) + args.batch_size - 1) // args.batch_size
    natural_total_steps = batches_per_epoch * args.epochs
    total_steps = max_steps if max_steps > 0 else natural_total_steps

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=0.1,
        total_iters=max(1, total_steps),
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "latest_training_state.pt"
    best_checkpoint = output_dir / "best_checkpoint"

    # These settings must remain unchanged when resuming because they affect
    # the optimizer trajectory and learning-rate schedule.
    run_config = {
        "train": str(Path(args.train).resolve()),
        "validation": str(Path(args.validation).resolve()),
        "model_name": args.model_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "overlap_tokens": args.overlap_tokens,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "seed": args.seed,
        "max_steps": max_steps,
        "chunk_batch_size": args.chunk_batch_size,
    }

    best_val_loss = float("inf")
    patience = 0
    history = []
    global_step = 0
    start_epoch = 1
    next_batch = 0
    epoch_order = None
    epoch_loss = 0.0
    seen = 0

    if resume:
        if not state_path.exists():
            raise FileNotFoundError(
                f"Cannot resume: checkpoint not found at {state_path}"
            )

        saved = load_training_state(state_path, device)

        if saved["run_config"] != run_config:
            raise ValueError(
                "Resume configuration does not match saved training run. "
                "Use the original hyperparameters and dataset paths."
            )

        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])

        best_val_loss = saved["best_val_loss"]
        patience = saved["patience"]
        history = saved["history"]
        global_step = saved["global_step"]
        start_epoch = saved["epoch"]
        next_batch = saved["next_batch"]
        epoch_order = saved["epoch_order"]
        epoch_loss = saved["epoch_loss"]
        seen = saved["seen"]

        restore_rng_state(saved["rng"])

        print(
            f"Resuming at epoch {start_epoch}, batch {next_batch + 1}, "
            f"global step {global_step}",
            flush=True,
        )
    else:
        print("Starting a new training run.", flush=True)

    def save_state(epoch, completed_batches, order, running_loss, examples_seen):
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "run_config": run_config,
            "epoch": epoch,
            "next_batch": completed_batches,
            "epoch_order": order,
            "epoch_loss": running_loss,
            "seen": examples_seen,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "patience": patience,
            "history": history,
            "rng": capture_rng_state(),
        }
        save_training_state(state_path, state)

    print(
        f"Steps per epoch: {batches_per_epoch}; "
        f"optimizer-step budget: {total_steps}",
        flush=True,
    )

    for epoch in range(start_epoch, args.epochs + 1):
        if epoch_order is None:
            epoch_generator = torch.Generator()
            epoch_generator.manual_seed(args.seed + epoch)
            epoch_order = torch.randperm(
                len(train_rows), generator=epoch_generator
            ).tolist()
            next_batch = 0
            epoch_loss = 0.0
            seen = 0

        if len(epoch_order) != len(train_rows):
            raise ValueError("Saved epoch sample order has incorrect length")
        if not 0 <= next_batch <= batches_per_epoch:
            raise ValueError("Saved next_batch position is invalid")

        if global_step >= total_steps:
            print("Maximum optimizer-step budget already reached.", flush=True)
            break

        remaining_order = epoch_order[next_batch * args.batch_size:]

        # An explicit sampler preserves the exact shuffled order on resume.
        loader_generator = torch.Generator()
        loader_generator.manual_seed(args.seed + epoch + 100000)

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=remaining_order,
            shuffle=False,
            collate_fn=collate,
            num_workers=0,
            generator=loader_generator,
        )

        model.train()
        print(
            f"Epoch {epoch}/{args.epochs} | resuming at batch "
            f"{next_batch + 1}/{batches_per_epoch}",
            flush=True,
        )

        for offset, batch in enumerate(train_loader, start=1):
            batch_index = next_batch + offset
            labels = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)
            row_log_probs = training_row_log_probs(
                model, batch, device, args.chunk_batch_size
            )
            loss = F.nll_loss(row_log_probs, labels, weight=class_weights)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.max_grad_norm
            )
            optimizer.step()
            scheduler.step()

            global_step += 1
            epoch_loss += float(loss.item()) * len(labels)
            seen += len(labels)
            next_batch = batch_index

            log_every = getattr(args, "log_every", 25)
            if (
                batch_index == 1
                or batch_index % log_every == 0
                or batch_index == batches_per_epoch
                or global_step % checkpoint_every == 0
                or global_step >= total_steps
            ):
                print(
                    f"Epoch {epoch}/{args.epochs} | "
                    f"batch {batch_index}/{batches_per_epoch} | "
                    f"step {global_step}/{total_steps} | "
                    f"loss {loss.item():.4f} | "
                    f"examples {seen}/{len(train_rows)}",
                    flush=True,
                )

            if global_step % checkpoint_every == 0:
                save_state(
                    epoch, next_batch, epoch_order, epoch_loss, seen
                )
                print(
                    f"Saved resumable checkpoint at step {global_step}",
                    flush=True,
                )

            if global_step >= total_steps:
                break

        # Validate at every epoch boundary and also after a step-budget stop.
        print(f"Epoch {epoch}: running validation...", flush=True)
        val_loss = evaluate_loss(
            model, eval_loader, device, args.chunk_batch_size
        )

        record = {
            "epoch": epoch,
            "global_step": global_step,
            "batches_completed": next_batch,
            "epoch_complete": next_batch >= batches_per_epoch,
            "train_loss_weighted": epoch_loss / max(seen, 1),
            "validation_nll_unweighted": val_loss,
            "learning_rate": scheduler.get_last_lr()[0],
        }
        history.append(record)
        print(json.dumps(record), flush=True)

        if val_loss < best_val_loss - args.min_delta:
            best_val_loss = val_loss
            patience = 0
            model.save_pretrained(best_checkpoint)
            tokenizer.save_pretrained(best_checkpoint)
            print("Updated best model checkpoint.", flush=True)
        else:
            patience += 1

        # Validation completed: next resumable position is the next epoch.
        save_state(
            epoch + 1, 0, None, 0.0, 0
        )

        # Save history after each validation, not only at the end.
        history_payload = {
            "best_validation_nll_unweighted": best_val_loss,
            "history": history,
            "seed": args.seed,
            "model_name": args.model_name,
            "max_length": args.max_length,
            "overlap_tokens": args.overlap_tokens,
            "chunk_batch_size": args.chunk_batch_size,
            "class_counts": class_counts,
            "class_weights": class_weights.detach().cpu().tolist(),
            "training_examples": len(train_rows),
            "training_hard_negative_examples": len(hard_negative_rows),
            "validation_examples": len(val_rows),
            "max_optimizer_steps": total_steps,
            "completed_optimizer_steps": global_step,
            "chunk_aggregation": "maximum malicious probability per JSONL row",
            "training_gradient": (
                "memory-bounded hard max-instance approximation; winner "
                "selected in eval mode and recomputed with training dropout"
            ),
            "early_stopping_metric": "unweighted validation row-level NLL",
            "label_mapping": {"BENIGN": 0, "MALICIOUS": 1},
            "run_config": run_config,
        }
        history_tmp = output_dir / "training_history.json.tmp"
        history_file = output_dir / "training_history.json"
        history_tmp.write_text(json.dumps(history_payload, indent=2))
        os.replace(history_tmp, history_file)

        if patience >= args.early_stopping_patience:
            print("Early stopping.", flush=True)
            break

        if global_step >= total_steps:
            print("Maximum optimizer-step budget reached.", flush=True)
            break

        # Prepare fresh state for the next epoch.
        start_epoch = epoch + 1
        next_batch = 0
        epoch_order = None
        epoch_loss = 0.0
        seen = 0

    if not best_checkpoint.exists():
        raise RuntimeError(
            "No best_checkpoint was produced. Check that at least one "
            "validation pass completed."
        )

    print("Training completed or stopped.", flush=True)
    print("Optimizer steps:", global_step)
    print("Best checkpoint:", best_checkpoint)
    print("Resume state:", state_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name", default="microsoft/deberta-v3-small")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=0, help="Maximum optimizer steps; 0 means epochs-based limit")
    parser.add_argument("--checkpoint-every-steps", type=int, default=500)
    parser.add_argument("--resume", action="store_true", help="Resume from latest_training_state.pt")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--overlap-tokens", type=int, default=64)
    parser.add_argument("--chunk-batch-size", type=int, default=8,
                        help="Maximum chunks per model forward pass; increase cautiously on limited-memory devices")
    parser.add_argument("--log-every", type=int, default=25,
                        help="Print training progress every N document batches")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    train(parser.parse_args())


def aggregate_chunk_logits(chunk_logits, group_ids, num_examples):
    """Differentiable max-pool helper retained for unit tests and diagnostics."""
    probs = torch.softmax(chunk_logits.float(), dim=-1)[:, 1]
    pooled = torch.stack([
        probs[group_ids == group_index].max()
        for group_index in range(num_examples)
    ]).clamp(1e-7, 1.0 - 1e-7)
    return torch.stack((torch.log1p(-pooled), torch.log(pooled)), dim=1)
