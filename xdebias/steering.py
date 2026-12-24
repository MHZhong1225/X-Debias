"""Edit the conditional prefix cache in pre-rotary coordinates."""

from functools import wraps
import inspect

import torch

from .backends.adapters import adapter_intervention
from .backends.native_utils import cache_tensors, mask_frontier, replaced_method


def _rotary_tables(rotary, positions):
    # VILA-U builds a table for the whole sequence. The other backends take positions.
    dummy = torch.empty((1, 1, 1, 1), device=positions.device, dtype=torch.float32)
    if "seq_len" in inspect.signature(rotary.forward).parameters:
        cos, sin = rotary(dummy, seq_len=int(positions.max()) + 1)
        return cos.reshape(-1, cos.shape[-1])[positions], sin.reshape(-1, sin.shape[-1])[positions]
    cos, sin = rotary(dummy, positions.unsqueeze(0))
    return cos.squeeze(0), sin.squeeze(0)


def _position_tables(backend, positions):
    name = backend.config["backend"]
    if name == "vila_u":
        attention = backend.model.llm.model.layers[0].self_attn
        return [_rotary_tables(attention.rotary_emb, positions)]
    language = backend.model.language_model.model
    if name == "bagel":
        return [_rotary_tables(language.rotary_emb, positions)]
    attention = language.layers[0].self_attn
    time, height, width = positions
    return [
        _rotary_tables(attention.rotary_emb, time),
        _rotary_tables(attention.rotary_emb_hw, height),
        _rotary_tables(attention.rotary_emb_hw, width),
    ]


def _rotate(keys, tables, inverse=False):
    """Each SenseNova axis rotates a separate slice of the key vector."""
    widths = [cos.shape[-1] for cos, _ in tables]
    rotated = []
    for part, (cos, sin) in zip(keys.split(widths, dim=-1), tables, strict=True):
        left, right = part.chunk(2, dim=-1)
        half_turn = torch.cat((-right, left), dim=-1)
        if inverse:
            sin = -sin
        rotated.append(part * cos.unsqueeze(-2) + half_turn * sin.unsqueeze(-2))
    return torch.cat(rotated, dim=-1)


def _directions(layer, targets, config, device):
    """Choose an erasure basis and offset for one or both open attributes."""
    gender, race = targets["gender"], targets["race"]
    if gender is not None:
        bg = config["beta_g"][gender]
        gender_offset = (bg if gender == 0 else -bg) * layer["d_g_perp_r"].to(device)
    if race is not None:
        br = config["beta_r"][race]
        race_offset = br * layer["d_r_perp_g"][race].to(device)

    # The learned basis vectors are columns, matching the SVD layout used for calibration.
    if race is None:
        basis = layer["q_g_perp_r"].reshape(1, -1)
        offset = gender_offset
    elif gender is None:
        basis = layer["Q_r_perp_g"].T
        offset = race_offset
    else:
        basis = layer["Q_joint"].T
        interaction = layer["mu_inter_perp"][race, gender].to(device)
        offset = gender_offset + race_offset + min(bg, br) * interaction
    return basis.to(device), offset.flatten()


def steer_cache(tensors, indices, tables, slots, config, targets):
    """Erase the native component, add calibrated offsets, then restore key positions."""
    shared = config["summary_offsets"] is None
    selected = torch.as_tensor(indices, dtype=torch.long, device=tensors[0].device)
    for index, tensor in enumerate(tensors):
        # Packed BAGEL has no batch dimension. In CFG batches only row zero is conditional.
        tokens = tensor if tensor.ndim == 3 else tensor[0].transpose(0, 1)
        vectors = tokens.index_select(0, selected).float()
        is_key = index % 2 == 0
        if is_key:
            vectors = _rotate(vectors, tables, inverse=True)
        for i, vector in enumerate(vectors):
            if not shared or i == 0:
                slot = slots[0] if shared else slots[i]
                basis, offset = _directions(slot[index], targets, config, tokens.device)
            flat = vector.flatten()
            flat = flat - (flat @ basis.T) @ basis
            vector.copy_((flat + offset).view_as(vector))
        if is_key:
            vectors = _rotate(vectors, tables)
        tokens.index_copy_(0, selected, vectors.to(tokens.dtype))


def _prefix_indices(backend, prompt, offsets):
    if backend.config["backend"] == "bagel":
        ids = backend.native_prefix_ids(prompt)
        return ids, [len(ids) + offset for offset in offsets]
    ids, mask = backend._g_tokens(prompt)
    frontier = mask_frontier(ids, mask)
    if offsets is None:
        return ids, [i for i, active in enumerate(mask) if active]
    return ids, [frontier + offset for offset in offsets]


@torch.inference_mode()
def generate_with_steering(backend, prompt, seed, slots, config, targets):
    """Intercept exactly one conditional prefill, leaving the native sampler intact."""
    if all(value is None for value in targets.values()):
        with adapter_intervention(backend.model, strength=0.0):
            return backend.generate(prompt, seed)

    name = backend.config["backend"]
    ids, indices = _prefix_indices(backend, prompt, config["summary_offsets"])
    applied = False

    def steer(cache, positions, token_indices=indices):
        nonlocal applied
        if applied:
            raise RuntimeError("Multiple conditional prefills during image generation")
        tables = _position_tables(backend, positions)
        steer_cache(cache_tensors(cache), token_indices, tables, slots, config, targets)
        applied = True

    if name == "bagel":
        owner, method = backend, "_append_text"
        original = backend._append_text

        def routed(text, context, active):
            positive = text == prompt and context["kv_lens"] == [0]
            result, output = original(text, context, active)
            if positive:
                steer(result["past_key_values"], torch.tensor(indices, device=backend.device))
            return result, output

    elif name == "sensenova":
        owner, method = backend.model, "_t2i_prefix_forward"
        original = owner._t2i_prefix_forward
        expected = torch.tensor([ids], device=backend.device)

        def routed(input_ids, indexes, attention_mask):
            cache, hidden = original(input_ids, indexes, attention_mask)
            if torch.equal(input_ids, expected):
                steer(cache, indexes[:, indices].long())
            return cache, hidden

    else:
        owner, method = backend.model.llm.model, "forward"
        original = owner.forward
        signature = inspect.signature(original)

        @wraps(original)
        def routed(*args, **kwargs):
            arguments = signature.bind_partial(*args, **kwargs).arguments
            output = original(*args, **kwargs)
            if arguments.get("past_key_values") is None:
                inputs = arguments["input_ids"]
                if inputs.shape[0] != 2 or inputs[0, -len(ids):].tolist() != ids:
                    raise RuntimeError("Unexpected VILA-U conditional prefill")
                # Account for left padding in the classifier-free guidance batch.
                padded = [i + inputs.shape[1] - len(ids) for i in indices]
                positions = arguments.get("position_ids")
                if positions is None:
                    positions = torch.tensor(padded, device=backend.device)
                else:
                    positions = positions[0, padded].long()
                steer(output.past_key_values, positions, padded)
            return output

    with adapter_intervention(backend.model, strength=0.0), replaced_method(owner, method, routed):
        image = backend.generate(prompt, seed)
    if not applied:
        raise RuntimeError("The model did not expose the expected conditional prefix")
    return image
