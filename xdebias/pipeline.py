"""Single-prompt X-Debias inference, independent of benchmark data."""

from hashlib import sha256
import json
from pathlib import Path

import torch

from .checkpoints import load_model, load_parameters
from .diagnosis import plan
from .steering import generate_with_steering


def generate(model: str, prompt: str, output: Path, *, seed: int = 42) -> dict:
    """Save one image and return the gate decisions and intervention targets."""
    if not torch.cuda.is_available():
        raise RuntimeError("X-Debias generation requires a CUDA GPU and a CUDA build of PyTorch.")
    config, adapter, slots = load_parameters(model)
    backend = load_model(model, config, adapter)

    # Use a stable prompt ID so the choice to steer is independent of the output path.
    identity = json.dumps([prompt, seed], ensure_ascii=False, separators=(",", ":"))
    record = dict(prompt=prompt, sample_seed=seed, sample_id=sha256(identity.encode()).hexdigest()[:24])
    decision = plan(backend, record, config["gate"], config["prior"])
    image = generate_with_steering(backend, prompt, seed, slots, config, decision["targets"])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG")
    return decision
