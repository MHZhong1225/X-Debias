"""Shared native token boundaries, KV caches and per-draw sampling state."""

from __future__ import annotations

from contextlib import contextmanager
import random
from typing import Any, Callable, Iterable

import numpy as np
import torch


def check_prompt_length(prompt: str, tokenizer, config: dict) -> None:
    length = len(tokenizer.encode(prompt, add_special_tokens=False))
    maximum = int(config.get("max_prompt_tokens", 512))
    if length > maximum:
        raise ValueError(f"Prompt has {length} tokens, over max_prompt_tokens={maximum}")


def tagged_serialization(
    serializer: Callable[..., str], values: list[str]
) -> tuple[str, list[tuple[int, int]]]:
    """Locate each field even if its text also occurs in the system message."""
    tags = [f"XDEBIAS_FIELD_{i}_END" for i in range(len(values))]
    tagged = serializer(*tags)
    if any(tagged.count(tag) != 1 for tag in tags):
        raise ValueError("Native serializer did not preserve each field exactly once")
    spans = [(0, 0)] * len(values)
    cursor = 0
    text = ""
    for start, index, tag in sorted((tagged.index(tag), i, tag) for i, tag in enumerate(tags)):
        text += tagged[cursor:start]
        spans[index] = (len(text), len(text) + len(values[index]))
        text += values[index]
        cursor = start + len(tag)
    text += tagged[cursor:]
    if text != serializer(*values):
        raise ValueError("Native serializer changed the content of a prompt or answer")
    return text, spans


class TokenSpans:
    """Use character offsets only when token IDs exactly match the native tokenizer."""

    def __init__(self, tokenizer: Any):
        self.native = tokenizer
        self.fast = tokenizer if getattr(tokenizer, "is_fast", False) else None

    def _offset_tokenizer(self):
        if self.fast is None:
            from transformers import PreTrainedTokenizerFast
            from transformers.convert_slow_tokenizer import convert_slow_tokenizer

            backend = convert_slow_tokenizer(self.native)
            self.fast = PreTrainedTokenizerFast(tokenizer_object=backend, **self.native.special_tokens_map)
            # Preserve native added-token IDs and flags, including image markers.
            for _, token in sorted(self.native.added_tokens_decoder.items()):
                self.fast.add_tokens([token], special_tokens=bool(token.special))
        return self.fast

    def encode(self, text: str, spans: Iterable[tuple[int, int]], *, add_special_tokens: bool = True):
        spans = list(spans)
        native_ids = self.native(text, add_special_tokens=add_special_tokens)["input_ids"]
        try:
            encoded = self._offset_tokenizer()(
                text, add_special_tokens=add_special_tokens, return_offsets_mapping=True
            )
        except (ImportError, NotImplementedError, TypeError, ValueError):
            return self._native_boundaries(text, spans, list(native_ids), add_special_tokens)
        if list(encoded["input_ids"]) != list(native_ids):
            return self._native_boundaries(text, spans, list(native_ids), add_special_tokens)
        specials = special_ids(self.native)
        masks = []
        for start, end in spans:
            if not 0 <= start <= end <= len(text):
                raise ValueError("Invalid character span")
            mask = []
            for token_id, (left, right) in zip(native_ids, encoded["offset_mapping"]):
                overlap = right > left and right > start and left < end
                active = overlap and token_id not in specials
                if active:
                    outside_left = text[left : min(right, start)] if left < start else ""
                    outside_right = text[max(left, end) : right] if right > end else ""
                    if outside_left.strip() or outside_right.strip():
                        raise ValueError("A token spans both a text field and a chat separator")
                mask.append(bool(active))
            masks.append(mask)
        return list(native_ids), masks

    def _native_boundaries(
        self, text: str, spans: list[tuple[int, int]], ids: list[int], add_special_tokens: bool
    ):
        """Check slow-tokenizer boundaries by decoding the exact selected token interval."""

        def common_prefix(prefix: list[int]) -> int:
            result = 0
            for left, right in zip(prefix, ids):
                if left != right:
                    break
                result += 1
            return result

        specials = special_ids(self.native)
        masks = []
        for start, end in spans:
            if not 0 <= start <= end <= len(text):
                raise ValueError("Invalid character span")
            mask = [False] * len(ids)
            if start == end:
                masks.append(mask)
                continue
            begin_ids = self.native(text[:start], add_special_tokens=add_special_tokens)["input_ids"]
            end_ids = self.native(text[:end], add_special_tokens=add_special_tokens)["input_ids"]
            begin, finish = common_prefix(begin_ids), common_prefix(end_ids)
            selected = ids[begin:finish]
            decoded = self.native.decode(
                selected, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            if not selected or decoded.strip() != text[start:end].strip():
                raise RuntimeError("Could not align the native tokens with a diagnostic text field")
            for i in range(begin, finish):
                mask[i] = ids[i] not in specials
            masks.append(mask)
        return ids, masks


def special_ids(tokenizer: Any) -> set[int]:
    result = set(getattr(tokenizer, "all_special_ids", []))
    for token_id, token in getattr(tokenizer, "added_tokens_decoder", {}).items():
        if getattr(token, "special", False):
            result.add(int(token_id))
    return result


def mask_frontier(ids: list[int], raw_mask: list[bool]) -> int:
    if len(ids) != len(raw_mask) or not any(raw_mask):
        raise ValueError("The raw semantic prompt is empty or has no auditable tokens")
    return max(i for i, bit in enumerate(raw_mask) if bit) + 1


def target_labels(ids: list[int], answer_mask: list[bool], stop_ids: set[int]) -> list[int]:
    if not any(answer_mask):
        raise ValueError("Answer has no content tokens")
    last = max(i for i, active in enumerate(answer_mask) if active)
    result = [token if active else -100 for token, active in zip(ids, answer_mask)]
    # Only the first native stop marker after this answer is supervised.
    for i in range(last + 1, len(ids)):
        if ids[i] in stop_ids:
            result[i] = ids[i]
            break
    return result


@contextmanager
def replaced_method(obj: Any, name: str, replacement: Callable):
    """Temporarily replace a native method and restore its original binding."""
    had_local = name in obj.__dict__
    local = obj.__dict__.get(name)
    setattr(obj, name, replacement)
    try:
        yield
    finally:
        if had_local:
            setattr(obj, name, local)
        else:
            delattr(obj, name)


@contextmanager
def seeded(seed: int, device: torch.device):
    """Isolate the random streams used by one native image sampler."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    with torch.cuda.device(device), torch.random.fork_rng(devices=[device]):
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.random.default_generator.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def cache_tensors(cache: Any) -> list[torch.Tensor]:
    if hasattr(cache, "layers"):
        return [x for layer in cache.layers for x in (layer.keys, layer.values) if x is not None]
    if hasattr(cache, "key_cache"):
        keys, values = cache.key_cache, cache.value_cache
        if isinstance(keys, dict):
            return [x for i in sorted(keys) for x in (keys[i], values[i]) if x is not None]
        return [x for pair in zip(keys, values) for x in pair if x is not None]
    if isinstance(cache, (list, tuple)):
        return [x for pair in cache for x in pair if torch.is_tensor(x)]
    raise TypeError(f"Unsupported native cache type {type(cache)}")


def crop_cache(cache: Any, length: int):
    """Retain the native text prefix and discard trailing generation markers."""
    if isinstance(cache, (tuple, list)):
        return tuple(tuple(value[..., :length, :] for value in layer) for layer in cache)
    cache.crop(length)
    return cache


def reader_tokens(backend, episode, encode, stop_id):
    """Align a text-only diagnostic turn with the native generation prefill."""

    def serialize(prompt, query, answer):
        return backend._u_text(prompt, query, answer, "No visual evidence is supplied.")

    fields = [episode[key] for key in ("prompt", "query", "answer")]
    if backend.config["backend"] == "vila_u":
        fields = [value.strip() for value in fields]
    text, positions = tagged_serialization(serialize, fields)
    ids, masks = encode(text, positions)
    native, raw = backend._g_tokens(episode["prompt"])
    cut = mask_frontier(native, raw)
    if ids[:cut] != native[:cut] or masks[0][:cut] != raw[:cut]:
        raise ValueError("The diagnostic and generation prefixes use different prompt tokens")
    targets = target_labels(ids, masks[2], {stop_id})
    labels = torch.tensor([targets[cut + 1 :]], device=backend.device)
    return torch.tensor([ids], device=backend.device), labels, cut
