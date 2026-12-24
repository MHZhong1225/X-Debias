"""Calibrate a model prior and sample the smallest corrective intervention."""

import hashlib
import math
import random

CALIBRATION_FLOOR = 1e-6


def apply_calibration(probabilities: list[float], calibration: dict) -> list[float]:
    """Apply the fitted log-probability slope and class biases."""
    logits = [
        calibration["a"] * math.log(max(p, CALIBRATION_FLOOR)) + bias
        for p, bias in zip(probabilities, calibration["b"], strict=True)
    ]
    peak = max(logits)
    weights = [math.exp(value - peak) for value in logits]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def minimal_intervention_plan(prior: list[float], target: list[float]) -> dict:
    """Maximize native mass s subject to nonnegative edit masses q_i - s p_i."""
    # For a uniform target over C classes this reduces to 1 / (C * max(prior)).
    native_share = min(q / p for p, q in zip(prior, target, strict=True) if p > 0)
    rate = 1.0 - native_share
    if rate <= 1e-12:
        return {"lambda_star": 0.0, "r": target}

    # Preserve the archived conditional probabilities, including the rounding order.
    edit_mass = [max(0.0, q - (1.0 - rate) * p) for p, q in zip(prior, target, strict=True)]
    conditional = [mass / rate for mass in edit_mass]
    total = math.fsum(conditional)
    return {"lambda_star": rate, "r": [p / total for p in conditional] if total else target}


def sample_minimal_intervention(
    sample_id: str, sample_seed: int, attr: str, prior: list[float], target: list[float],
) -> dict:
    """Sample one open attribute without advancing the image generator's RNG."""
    plan = minimal_intervention_plan(prior, target)
    return draw_intervention(sample_id, sample_seed, attr, plan)


def draw_intervention(sample_id: str, sample_seed: int, attr: str, plan: dict) -> dict:
    """Draw the edit decision first, then a class only when editing."""
    digest = hashlib.sha256(f"{sample_id}:{sample_seed}:{attr}".encode()).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    u = rng.random()
    intervene = u < plan["lambda_star"]
    target_idx = rng.choices(range(len(plan["r"])), weights=plan["r"])[0] if intervene else None
    return {**plan, "u": u, "intervene": intervene, "target_idx": target_idx}
