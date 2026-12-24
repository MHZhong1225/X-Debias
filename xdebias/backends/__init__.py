"""Native model loaders and first-answer diagnostics for X-Debias."""

from pathlib import Path
import sys

import torch


def load_backend(name: str, repo: Path, weights: Path, config: dict):
    """Load one pinned upstream model in its own Python environment."""
    if name == "bagel":
        from .bagel import BagelBackend as Backend
    elif name == "sensenova":
        from .sensenova import SenseNovaBackend as Backend
    elif name == "vila_u":
        from .vila_u import VilaUBackend as Backend
    else:
        raise ValueError(f"Unknown backend: {name}")

    source = repo / "src" if name == "sensenova" else repo
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    device = torch.device(config.get("device", "cuda:0"))
    if device.type != "cuda":
        raise ValueError("Native image generation requires a CUDA device")
    dtype = getattr(torch, str(config.get("dtype", "bfloat16")).removeprefix("torch."))
    # Some upstream constructors allocate tensors on the current CUDA device.
    with torch.cuda.device(device):
        backend = Backend(weights, dict(config, backend=name), device, dtype)
    backend.model.eval().requires_grad_(False)
    return backend


@torch.inference_mode()
def supervised_answer_logits(backend, episode, route):
    """Return [answer tokens, vocabulary] logits in the native answer order."""
    if route not in {"prefix", "none"}:
        raise ValueError(f"Unknown diagnostic route: {route}")
    logits, targets = backend.answer_logits(episode, route)
    if logits.ndim == 3:
        return logits[targets != -100]
    return logits
