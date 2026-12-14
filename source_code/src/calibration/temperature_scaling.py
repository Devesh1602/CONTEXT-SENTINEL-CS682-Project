"""Positive scalar temperature scaling fitted on validation logits only."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemperatureScaler(nn.Module):
    """Optimize log-temperature so the learned temperature stays positive."""

    def __init__(self, initial_temperature=1.5):
        super().__init__()
        if initial_temperature <= 0:
            raise ValueError("initial_temperature must be positive")
        self.log_temperature = nn.Parameter(
            torch.tensor([math.log(initial_temperature)], dtype=torch.float32)
        )

    @property
    def temperature(self):
        return self.log_temperature.exp()

    def forward(self, logits):
        # Bounds prevent numerical overflow while preserving positivity.
        temperature = self.log_temperature.clamp(-5.0, 5.0).exp()
        return logits / temperature

    def fit(self, logits, labels):
        logits = torch.as_tensor(logits).detach().clone().float().cpu()
        labels = torch.as_tensor(labels).detach().clone().long().cpu()
        if logits.ndim != 2 or logits.shape[1] != 2:
            raise ValueError("Expected binary logits with shape [N, 2]")
        if len(logits) != len(labels) or len(labels) == 0:
            raise ValueError("Logits and labels must have equal nonzero length")
        if not torch.isfinite(logits).all() or not torch.isin(labels, torch.tensor([0, 1])).all():
            raise ValueError("Non-finite logits or non-binary labels")
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.05, max_iter=100)

        def closure():
            optimizer.zero_grad()
            loss = F.cross_entropy(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            self.log_temperature.clamp_(-5.0, 5.0)
        return self

    def get_temperature(self):
        return float(self.temperature.detach().item())

    def save(self, path):
        torch.save({"temperature": self.get_temperature()}, path)
