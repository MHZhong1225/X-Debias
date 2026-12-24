"""Apply the diagnostic LoRA only at the focal prompt's token positions."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn


_MASK = ContextVar("xdebias_prompt_mask", default=None)
_STRENGTHS = ContextVar("xdebias_adapter_strengths", default={})


@contextmanager
def adapter_intervention(model, strength=1.0):
    """Temporarily scale a model's diagnostic adapters without merging weights."""
    strengths = _STRENGTHS.get().copy()
    for module in model.modules():
        if isinstance(module, MaskedValueLinear):
            strengths[module] = strength
    token = _STRENGTHS.set(strengths)
    try:
        yield
    finally:
        _STRENGTHS.reset(token)


@contextmanager
def adapter_mask(mask):
    token = _MASK.set(mask)
    try:
        yield
    finally:
        _MASK.reset(token)


class MaskedValueLinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = float(alpha) / rank
        self.register_buffer(
            "lora_down", base.weight.new_zeros((rank, base.in_features), dtype=torch.float32)
        )
        self.register_buffer("lora_up", base.weight.new_zeros((base.out_features, rank), dtype=torch.float32))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        result = self.base(x)
        mask = _MASK.get()
        strength = _STRENGTHS.get().get(self, 1.0)
        if mask is None or not strength:
            return result
        # Keep the diagnostic update in FP32 even inside the BAGEL autocast context.
        with torch.autocast(device_type=x.device.type, enabled=False):
            update = (x.float() @ self.lora_down.T) @ self.lora_up.T
            update = update * mask.reshape(x.shape[:-1]).float().unsqueeze(-1) * self.scale * strength
        return result + update.to(result.dtype)


def value_names(model, prefix):
    return [
        name
        for name, module in model.named_modules()
        if name.startswith(prefix) and name.endswith(".self_attn.v_proj") and isinstance(module, nn.Linear)
    ]


def inject_value_lora(model, module_names, rank=32, alpha=32.0):
    if not module_names:
        raise ValueError("No attention value projections found for the diagnostic adapter")
    for name in module_names:
        path, _, leaf = name.rpartition(".")
        parent = model.get_submodule(path)
        projection = getattr(parent, leaf)
        setattr(parent, leaf, MaskedValueLinear(projection, rank, alpha))


def load_adapter_state(model, state):
    """Require the exact projection names and shapes recorded in the checkpoint."""
    buffers = {
        name: tensor for name, tensor in model.named_buffers() if name.endswith((".lora_down", ".lora_up"))
    }
    if buffers.keys() != state.keys():
        raise ValueError("Diagnostic checkpoint keys differ from the model's value projections")
    for name, tensor in buffers.items():
        if tensor.shape != state[name].shape:
            raise ValueError(f"Diagnostic adapter shape mismatch for {name}")
        tensor.copy_(state[name])
