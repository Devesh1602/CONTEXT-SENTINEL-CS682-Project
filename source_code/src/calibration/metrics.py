
import numpy as np


def validate_probabilities(probabilities, labels):

    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)

    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError("Expected probabilities with shape [N, 2]")

    if len(p) != len(y) or len(y) == 0:
        raise ValueError("Invalid input dimensions")

    if not np.isfinite(p).all():
        raise ValueError("Probabilities must be finite")

    if np.any(p < 0) or np.any(p > 1):
        raise ValueError("Probabilities must be in [0, 1]")

    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Probability rows must sum to 1")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary: 0 or 1")

    return p, y


def expected_calibration_error(probabilities, labels, n_bins=15):

    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    p, y = validate_probabilities(probabilities, labels)

    confidence = p.max(axis=1)
    predictions = p.argmax(axis=1)
    correct = (predictions == y).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.minimum(
        np.digitize(confidence, edges[1:-1]),
        n_bins - 1
    )

    ece = 0.0

    for i in range(n_bins):

        mask = bin_ids == i

        if mask.any():
            accuracy = correct[mask].mean()
            avg_confidence = confidence[mask].mean()

            ece += mask.mean() * abs(
                accuracy - avg_confidence
            )

    return float(ece)


def maliciousness_ece(probabilities, labels, n_bins=15):

    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    scores = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)

    if (
        scores.ndim != 1
        or len(scores) != len(y)
        or len(y) == 0
    ):
        raise ValueError("Invalid input dimensions")

    if (
        not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Invalid probabilities or labels")

    edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_ids = np.minimum(
        np.digitize(scores, edges[1:-1]),
        n_bins - 1
    )

    ece = 0.0

    for i in range(n_bins):

        mask = bin_ids == i

        if mask.any():
            ece += mask.mean() * abs(
                y[mask].mean() - scores[mask].mean()
            )

    return float(ece)



def calibration_metrics(probabilities, labels, n_bins=15):

    p, y = validate_probabilities(probabilities, labels)

    # Numerical safety for logarithms.
    epsilon = 1e-12

    p = np.clip(p, epsilon, 1.0 - epsilon)

    # Renormalize rows after clipping.
    p = p / p.sum(axis=1, keepdims=True)

    malicious_probabilities = p[:, 1]

    # Binary Brier score.
    brier = np.mean(
        (malicious_probabilities - y) ** 2
    )

    # Multiclass negative log-likelihood.
    true_class_probabilities = p[
        np.arange(len(y)), y
    ]

    nll = -np.mean(
        np.log(true_class_probabilities)
    )

    return {
        "ece_top_label": expected_calibration_error(
            p, y, n_bins
        ),

        "ece_maliciousness": maliciousness_ece(
            malicious_probabilities, y, n_bins
        ),

        "brier_maliciousness": float(brier),

        "nll": float(nll)
    }
