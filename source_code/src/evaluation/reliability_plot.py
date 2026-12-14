import numpy as np
import matplotlib.pyplot as plt

from src.calibration.metrics import validate_probabilities


def plot_reliability(
    probabilities,
    labels,
    output_path,
    n_bins=15
):

    p, y = validate_probabilities(
        probabilities,
        labels
    )

    confidence = p.max(axis=1)
    predictions = p.argmax(axis=1)
    correct = (predictions == y).astype(float)

    edges = np.linspace(0, 1, n_bins + 1)

    x_values = []
    y_values = []

    for i in range(n_bins):

        mask = (
            (confidence >= edges[i]) &
            (
                (confidence <= edges[i + 1])
                if i == n_bins - 1
                else (confidence < edges[i + 1])
            )
        )

        if mask.any():

            x_values.append(confidence[mask].mean())
            y_values.append(correct[mask].mean())

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        label="Perfect calibration"
    )

    ax.plot(
        x_values,
        y_values,
        "o-",
        label="Model"
    )

    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean confidence",
        ylabel="Empirical accuracy"
    )

    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)

    plt.close(fig)