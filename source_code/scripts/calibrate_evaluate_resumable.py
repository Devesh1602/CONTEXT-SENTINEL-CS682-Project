
import argparse
import json
import os
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.schema import read_jsonl
from src.training.train import (
    TextDataset, collate_factory, resolve_device, model_inputs_from_batch
)
from src.models.deberta_detector import load_checkpoint
from src.calibration.temperature_scaling import TemperatureScaler
from src.calibration.metrics import calibration_metrics
from src.evaluation.metrics import (
    classification_metrics, select_threshold_at_fpr,
    cluster_bootstrap_metric_intervals,
)
from src.evaluation.reliability_plot import plot_reliability


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(data, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@torch.inference_mode()
def collect_predictions_resumable(
    model, tokenizer, rows, device, batch_size,
    max_length, overlap_tokens, chunk_batch_size, cache_dir, split
):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_file = cache_dir / f"{split}_raw_predictions.jsonl"
    progress_file = cache_dir / f"{split}_progress.json"

    loader = DataLoader(
        TextDataset(rows, tokenizer, max_length, overlap_tokens),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_factory(tokenizer, max_length, overlap_tokens),
        num_workers=0,
    )

    # Validate and recover the contiguous completed prefix.
    completed = 0
    cached = []

    if cache_file.exists():
        with cache_file.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                cached.append(json.loads(line))

        # Never trust a cache that does not match the current ordered dataset.
        if len(cached) > len(rows):
            raise ValueError(f"{split}: cache has more rows than dataset")

        for i, record in enumerate(cached):
            if record["id"] != rows[i]["id"]:
                raise ValueError(
                    f"{split}: cache ID mismatch at row {i}; "
                    "use a fresh cache directory"
                )
        completed = len(cached)

    completed_batches = completed // batch_size
    if completed % batch_size and completed != len(rows):
        # A partially written final batch is unsafe to resume.
        completed = completed_batches * batch_size
        cached = cached[:completed]
        with cache_file.open("w", encoding="utf-8") as f:
            for record in cached:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        f"{split}: resuming from row {completed}/{len(rows)} "
        f"(batch {completed // batch_size + 1}/{len(loader)})",
        flush=True,
    )

    model.eval()

    with cache_file.open("a", encoding="utf-8") as handle:
        for batch_index, batch in enumerate(loader):
            start_row = batch_index * batch_size
            end_row = min(start_row + len(batch["labels"]), len(rows))

            if end_row <= completed:
                continue
            if start_row < completed:
                raise RuntimeError("Cache cursor is not aligned to batch boundary")

            groups = batch["group_ids"]
            n_examples = int(batch["num_examples"])
            n_chunks = int(groups.numel())
            max_probs = torch.zeros(n_examples, dtype=torch.float32)

            for start in range(0, n_chunks, chunk_batch_size):
                end = min(start + chunk_batch_size, n_chunks)
                indices = torch.arange(start, end)
                logits = model(
                    **model_inputs_from_batch(batch, device, indices)
                ).logits
                probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu()
                local_groups = groups[start:end]

                for group in torch.unique(local_groups).tolist():
                    score = probs[local_groups == group].max()
                    max_probs[group] = torch.maximum(max_probs[group], score)

            max_probs = max_probs.clamp(1e-7, 1.0 - 1e-7)
            log_probs = torch.stack(
                (torch.log1p(-max_probs), torch.log(max_probs)), dim=1
            )

            for j in range(n_examples):
                row_index = start_row + j
                record = {
                    "id": rows[row_index]["id"],
                    "label": int(batch["labels"][j]),
                    "log_prob_benign": float(log_probs[j, 0]),
                    "log_prob_malicious": float(log_probs[j, 1]),
                    "num_chunks": int(batch["chunk_counts"][j]),
                }
                handle.write(json.dumps(record) + "\n")

            # Flush every batch so completed work survives a disconnect.
            handle.flush()
            os.fsync(handle.fileno())
            completed = end_row

            if batch_index == 0 or (batch_index + 1) % 25 == 0:
                atomic_json(progress_file, {
                    "split": split,
                    "completed_rows": completed,
                    "total_rows": len(rows),
                    "completed_batches": batch_index + 1,
                    "total_batches": len(loader),
                })
                print(
                    f"{split}: {batch_index + 1}/{len(loader)} batches "
                    f"({completed}/{len(rows)} rows)",
                    flush=True,
                )

    records = cached
    # Reload the complete cache, including newly written rows.
    records = [
        json.loads(line)
        for line in cache_file.read_text().splitlines()
        if line.strip()
    ]

    if len(records) != len(rows):
        raise RuntimeError(
            f"{split}: expected {len(rows)} predictions, got {len(records)}"
        )

    labels = np.asarray([r["label"] for r in records], dtype=int)
    log_probs = torch.tensor([
        [r["log_prob_benign"], r["log_prob_malicious"]]
        for r in records
    ], dtype=torch.float32)
    chunk_counts = [r["num_chunks"] for r in records]

    if not np.array_equal(labels, np.asarray([int(r["label"]) for r in rows])):
        raise ValueError(f"{split}: cached labels do not match dataset")

    return log_probs, labels, chunk_counts


def per_task_metrics(rows, labels, scores, threshold):
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[str(row.get("task", "unknown"))].append(i)

    output = {}
    for task, indices in grouped.items():
        idx = np.asarray(indices, dtype=int)
        output[task] = classification_metrics(
            labels[idx], (scores[idx] >= threshold).astype(int), scores[idx]
        )
    return output


def main(args):
    device = resolve_device(args.device)
    print("Device:", device, flush=True)

    tokenizer, model = load_checkpoint(args.checkpoint, device)
    val_rows = read_jsonl(args.validation)
    test_rows = read_jsonl(args.test)

    val_ids = {r["id"] for r in val_rows}
    test_ids = {r["id"] for r in test_rows}
    if val_ids & test_ids:
        raise ValueError("Validation/test ID leakage detected")

    val_contexts = {r.get("context_id") for r in val_rows if r.get("context_id")}
    test_contexts = {r.get("context_id") for r in test_rows if r.get("context_id")}
    if val_contexts & test_contexts:
        raise ValueError("Validation/test context_id leakage detected")

    cache_dir = Path(args.cache_dir)
    val_log_probs, y_val, val_chunk_counts = collect_predictions_resumable(
        model, tokenizer, val_rows, device, args.batch_size,
        args.max_length, args.overlap_tokens, args.chunk_batch_size,
        cache_dir, "validation",
    )

    test_log_probs, y_test, test_chunk_counts = collect_predictions_resumable(
        model, tokenizer, test_rows, device, args.batch_size,
        args.max_length, args.overlap_tokens, args.chunk_batch_size,
        cache_dir, "test",
    )

    # Calibration and thresholds are fitted on validation only.
    scaler = TemperatureScaler()
    scaler.fit(val_log_probs, torch.tensor(y_val))
    temperature = scaler.get_temperature()

    with torch.no_grad():
        val_probs = torch.softmax(scaler(val_log_probs.clone()), dim=-1).numpy()
        test_probs = torch.softmax(scaler(test_log_probs.clone()), dim=-1).numpy()

    val_scores = val_probs[:, 1]
    test_scores = test_probs[:, 1]

    thresholds = {
        str(rate): select_threshold_at_fpr(y_val, val_scores, rate)
        for rate in (0.01, 0.05)
    }

    test_at_thresholds, bootstrap = {}, {}
    for key, selected in thresholds.items():
        threshold = selected["threshold"]
        test_at_thresholds[key] = classification_metrics(
            y_test, (test_scores >= threshold).astype(int), test_scores
        )
        bootstrap[key] = cluster_bootstrap_metric_intervals(
            test_rows, y_test, test_scores, threshold,
            n_bootstrap=args.bootstrap_samples, seed=args.seed,
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scaler.save(output_dir / "temperature_scaler.pt")
    plot_reliability(test_probs, y_test, output_dir / "test_reliability.png")

    prediction_path = output_dir / "test_predictions.jsonl"
    with prediction_path.open("w", encoding="utf-8") as handle:
        for row, score, probs, chunks in zip(
            test_rows, test_scores, test_probs.tolist(), test_chunk_counts
        ):
            record = dict(row)
            record.update({
                "malicious_probability_calibrated": float(score),
                "benign_probability_calibrated": float(probs[0]),
                "predicted_label_at_0.5": int(score >= 0.5),
                "num_chunks": int(chunks),
            })
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    val_benign_contexts = {
        r.get("context_id") for r in val_rows
        if int(r["label"]) == 0 and r.get("context_id")
    }
    test_benign_contexts = {
        r.get("context_id") for r in test_rows
        if int(r["label"]) == 0 and r.get("context_id")
    }

    results = {
        "temperature": temperature,
        "validation_calibration": calibration_metrics(val_probs, y_val),
        "test_calibration": calibration_metrics(test_probs, y_test),
        "test_default_threshold_0.5": classification_metrics(
            y_test, (test_scores >= 0.5).astype(int), test_scores
        ),
        "thresholds_selected_on_validation": thresholds,
        "test_at_validation_thresholds": test_at_thresholds,
        "test_cluster_bootstrap_95ci": bootstrap,
        "test_per_task_at_0.5": per_task_metrics(
            test_rows, y_test, test_scores, 0.5
        ),
        "test_per_task_at_validation_thresholds": {
            key: per_task_metrics(test_rows, y_test, test_scores, value["threshold"])
            for key, value in thresholds.items()
        },
        "metadata": {
            "checkpoint": str(args.checkpoint),
            "validation_examples": len(y_val),
            "test_examples": len(y_test),
            "validation_unique_contexts": len(val_contexts),
            "test_unique_contexts": len(test_contexts),
            "validation_benign_unique_contexts": len(val_benign_contexts),
            "test_benign_unique_contexts": len(test_benign_contexts),
            "calibration_fit_on": "validation only",
            "threshold_selection_on": "validation only",
            "score_unit": "JSONL example; maximum malicious probability across overlapping text chunks",
            "chunking": {
                "max_length": args.max_length,
                "overlap_tokens": args.overlap_tokens,
                "chunk_batch_size": args.chunk_batch_size,
                "validation_mean_chunks_per_row": float(np.mean(val_chunk_counts)),
                "test_mean_chunks_per_row": float(np.mean(test_chunk_counts)),
                "validation_max_chunks_per_row": int(max(val_chunk_counts)),
                "test_max_chunks_per_row": int(max(test_chunk_counts)),
            },
            "fpr_interpretation": (
                "Empirical row-level FPR. Rows sharing context_id are dependent. "
                "Cluster bootstrap resamples context_id groups; nominal FPR targets "
                "are not statistically guaranteed."
            ),
            "bootstrap_samples": args.bootstrap_samples,
            "label_mapping": {"BENIGN": 0, "MALICIOUS": 1},
        },
    }

    with (output_dir / "evaluation.json").open("w") as f:
        json.dump(results, f, indent=2, allow_nan=False)

    print(json.dumps(results, indent=2, allow_nan=False))
    print("\nEvaluation completed.")
    print("Metrics:", output_dir / "evaluation.json")
    print("Predictions:", prediction_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--overlap-tokens", type=int, default=64)
    parser.add_argument("--chunk-batch-size", type=int, default=4)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    main(parser.parse_args())
