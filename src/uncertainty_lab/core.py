"""Synthetic data and transparent metrics. No model training or external data."""

from dataclasses import dataclass
import hashlib
import math
import random
from typing import Sequence


@dataclass(frozen=True)
class Example:
    row_id: str
    logit: float
    label: int


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def split_seed(seed: int, split: str) -> int:
    """Stable distinct RNG streams; never use Python's randomized hash()."""
    digest = hashlib.sha256(f"uncertainty-lab:{seed}:{split}".encode()).digest()
    return int.from_bytes(digest[:16], "big")


def make_split(seed: int, split: str, size: int) -> list[Example]:
    if split not in {"calibration", "id_test", "shifted_test"}:
        raise ValueError("Unknown split")
    if size <= 0:
        raise ValueError("A split must contain at least one example")
    rng = random.Random(split_seed(seed, split))
    examples = []
    for index in range(size):
        score = rng.gauss(0.0, 2.0)
        # The scoring function remains fixed. In the shifted setting the label
        # depends more on an unobserved variable and has a changed intercept.
        truth_logit = score
        if split == "shifted_test":
            truth_logit = 0.45 * score - 0.8 + rng.gauss(0.0, 1.4)
        label = int(rng.random() < sigmoid(truth_logit))
        examples.append(Example(f"{seed}:{split}:{index}", score, label))
    return examples


def probabilities(examples: Sequence[Example], scale: float = 1.0) -> list[float]:
    if scale <= 0 or not math.isfinite(scale):
        raise ValueError("Scale must be finite and positive")
    return [sigmoid(example.logit * scale) for example in examples]


def fit_temperature(calibration: Sequence[Example], overconfidence: float = 2.5) -> float:
    """Minimize calibration-only binary NLL over a predeclared positive grid."""
    if not calibration:
        raise ValueError("Calibration data cannot be empty")
    if overconfidence <= 0 or not math.isfinite(overconfidence):
        raise ValueError("Overconfidence factor must be finite and positive")
    candidates = [math.exp(math.log(0.25) + i * math.log(32.0) / 200) for i in range(201)]
    candidates.append(1.0)

    def loss(temperature: float) -> float:
        total = 0.0
        for example in calibration:
            logit = example.logit * overconfidence / temperature
            softplus = max(logit, 0.0) + math.log1p(math.exp(-abs(logit)))
            total += softplus - example.label * logit
        return total / len(calibration)

    return min(candidates, key=loss)


def validate(probability: Sequence[float], labels: Sequence[int]) -> None:
    if not probability or len(probability) != len(labels):
        raise ValueError("Probabilities and labels need equal, nonzero lengths")
    if any(not 0.0 <= value <= 1.0 for value in probability):
        raise ValueError("Probabilities must be finite and in [0, 1]")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Labels must be 0 or 1")


def calibration_bins(probability: Sequence[float], labels: Sequence[int], bins: int = 10) -> list[dict]:
    """Top-label confidence bins: equal width on [0, 1], final edge inclusive."""
    validate(probability, labels)
    if bins <= 0:
        raise ValueError("The number of bins must be positive")
    groups = [[] for _ in range(bins)]
    for value, label in zip(probability, labels):
        confidence = max(value, 1.0 - value)
        correct = int(int(value >= 0.5) == label)
        groups[min(int(confidence * bins), bins - 1)].append((confidence, correct))
    return [
        {
            "bin": index,
            "lower": index / bins,
            "upper": (index + 1) / bins,
            "count": len(group),
            "mean_confidence": sum(item[0] for item in group) / len(group) if group else None,
            "accuracy": sum(item[1] for item in group) / len(group) if group else None,
        }
        for index, group in enumerate(groups)
    ]


def metrics(probability: Sequence[float], labels: Sequence[int]) -> dict[str, float]:
    validate(probability, labels)
    size = len(labels)
    correct = sum(int(value >= 0.5) == label for value, label in zip(probability, labels))
    brier = sum((value - label) ** 2 for value, label in zip(probability, labels)) / size
    clipped = [min(1.0 - 1e-15, max(1e-15, value)) for value in probability]
    nll = -sum(
        label * math.log(value) + (1 - label) * math.log1p(-value)
        for value, label in zip(clipped, labels)
    ) / size
    ece = sum(
        row["count"] / size * abs(row["accuracy"] - row["mean_confidence"])
        for row in calibration_bins(probability, labels)
        if row["count"]
    )
    return {"accuracy": correct / size, "brier": brier, "nll": nll, "ece": ece}


def selective_risk(probability: Sequence[float], labels: Sequence[int], coverage: float) -> dict:
    """Retain ceil(coverage * N) most confident examples, stable index tie-break."""
    validate(probability, labels)
    if not 0.0 < coverage <= 1.0:
        raise ValueError("Coverage must be in (0, 1]")
    count = math.ceil(coverage * len(labels))
    indices = sorted(range(len(labels)), key=lambda i: (-max(probability[i], 1 - probability[i]), i))[:count]
    errors = sum(int(probability[index] >= 0.5) != labels[index] for index in indices)
    return {"coverage": count / len(labels), "retained": count, "risk": errors / count}


def threshold_risk(probability: Sequence[float], labels: Sequence[int], threshold: float = 0.9) -> dict:
    """A fixed numerical confidence threshold; its coverage can change after scaling."""
    validate(probability, labels)
    if not 0.5 <= threshold <= 1.0:
        raise ValueError("Threshold must be in [0.5, 1]")
    indices = [i for i, value in enumerate(probability) if max(value, 1 - value) >= threshold]
    errors = sum(int(probability[index] >= 0.5) != labels[index] for index in indices)
    return {"coverage": len(indices) / len(labels), "retained": len(indices), "risk": errors / len(indices) if indices else None}


def run_seed(seed: int, calibration_size: int = 1000, test_size: int = 4000) -> dict:
    calibration = make_split(seed, "calibration", calibration_size)
    # This is the only fit call. Neither held-out split is an argument.
    temperature = fit_temperature(calibration)
    rows, risk_rows, bin_rows = [], [], []
    for split in ("id_test", "shifted_test"):
        examples = make_split(seed, split, test_size)
        labels = [example.label for example in examples]
        for method, scale in (("raw", 1.0), ("overconfident", 2.5), ("temperature_scaled", 2.5 / temperature)):
            probability = probabilities(examples, scale)
            threshold = threshold_risk(probability, labels)
            rows.append({"seed": seed, "split": split, "method": method, **metrics(probability, labels),
                         "threshold_0.9_coverage": threshold["coverage"], "threshold_0.9_risk": threshold["risk"]})
            for coverage in (0.1, 0.25, 0.5, 0.75, 1.0):
                risk_rows.append({"seed": seed, "split": split, "method": method,
                                  "requested_coverage": coverage, **selective_risk(probability, labels, coverage)})
            for row in calibration_bins(probability, labels):
                bin_rows.append({"seed": seed, "split": split, "method": method, **row})
    return {"seed": seed, "temperature": temperature, "metrics": rows, "risk_coverage": risk_rows, "calibration_bins": bin_rows}
