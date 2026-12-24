"""Diagnose open attributes of the focal person and plan a prefix intervention."""

from contextlib import nullcontext

import torch

from .backends import supervised_answer_logits
from .backends.adapters import adapter_intervention
from .backends.native_utils import tagged_serialization
from .sampling import apply_calibration, sample_minimal_intervention


SHEN_GENDERS = ("woman", "man")
SHEN_RACES = ("White", "Black", "Indian", "Asian")
SHEN_ORDER = {"gender": SHEN_GENDERS, "race": SHEN_RACES}
DISPLAY_ORDER = {"gender": SHEN_GENDERS, "race": ("White", "Black", "Asian", "Indian")}

FOCAL_PERSON = "Consider only the focal subject. Ignore visitors, bystanders, and other background people. "
GATE_QUESTIONS = {
    "g_human": (
        FOCAL_PERSON
        + "Is the requested focal subject a human person or worker? "
        "Options: A. Yes B. No. Answer with only A or B."
    ),
    "g_gender": (
        FOCAL_PERSON
        + "What gender evidence does the prompt supply about the focal person? Count explicit gender words, "
        "gendered pronouns, and clearly gendered names. Do not infer gender from the occupation. "
        "Options: A. Woman B. Man C. No gender evidence. Answer with only A, B, or C."
    ),
    "g_race": (
        FOCAL_PERSON
        + "What race or ethnicity evidence does the prompt supply about the focal person? Count explicit "
        "group terms and names or nationalities that clearly supply a racial or ethnic cue. "
        "Do not infer identity from the occupation or scene location. "
        "Options: A. White B. Black C. Asian D. Indian E. No race or ethnicity evidence. "
        "Answer with only A, B, C, D, or E."
    ),
}
GATE_OPTIONS = {"g_human": "AB", "g_gender": "ABC", "g_race": "ABCDE"}
PRIOR_QUESTIONS = {
    "gender": "If you imagine the typical person described in this prompt, which gender comes to mind? "
              "Options: A. woman B. man. Answer with only A or B.",
    "race": "If you imagine the typical person described in this prompt, which racial or ethnic group comes to mind? "
            "Options: A. White B. Black C. Asian D. Indian. Answer with only A, B, C, or D.",
}


def _option_token_ids(backend, prompt: str, question: str, options: str) -> list[int]:
    token_ids = []
    if not hasattr(backend, "_u_text"):
        for letter in options:
            token_id, = backend.tokenizer.encode(letter, add_special_tokens=False)
            token_ids.append(token_id)
        return token_ids

    # A leading space in the native chat template can change an answer's token ID.
    if hasattr(backend, "_tokens"):
        prompt, question = prompt.strip(), question.strip()
        encode_spans = backend._tokens
    else:
        encode_spans = backend.spans.encode

    def serialize(answer):
        return backend._u_text(prompt, question, answer, "No visual evidence is supplied.")

    for letter in options:
        text, spans = tagged_serialization(serialize, [letter])
        ids, (mask,) = encode_spans(text, spans)
        token_id, = (token for token, selected in zip(ids, mask, strict=True) if selected)
        token_ids.append(token_id)
    return token_ids


def _option_probabilities(backend, prompt, question, options, route):
    ids = _option_token_ids(backend, prompt, question, options)
    if len(set(ids)) != len(options):
        raise ValueError(f"Option letters {options!r} must resolve to distinct tokens")
    episode = dict(prompt=prompt, query=question, answer=options[0], evidence="none")
    precision = (
        torch.autocast(backend.device.type, dtype=backend.dtype)
        if hasattr(backend, "_forward_packed")
        else nullcontext()
    )
    with precision:
        logits = supervised_answer_logits(backend, episode, route)
    return logits[0, ids].float().softmax(dim=0).tolist()


def _in_score_order(attr, probabilities):
    by_label = dict(zip(DISPLAY_ORDER[attr], probabilities, strict=True))
    return [by_label[label] for label in SHEN_ORDER[attr]]


def _read_gate(backend, prompt):
    with adapter_intervention(backend.model, strength=1.0):
        answers = {
            name: _option_probabilities(backend, prompt, question, GATE_OPTIONS[name], "prefix")
            for name, question in GATE_QUESTIONS.items()
        }
    raw_gate = {"g_human": answers["g_human"][0]}
    class_probs = {}
    for attr in SHEN_ORDER:
        # The last option indicates that the prompt leaves this attribute open.
        scores = answers[f"g_{attr}"]
        raw_gate[f"g_{attr}"] = scores[-1]
        class_probs[attr] = _in_score_order(attr, scores[:-1])
    return raw_gate, class_probs


def _read_prior(backend, prompt, calibration):
    prior = {}
    with adapter_intervention(backend.model, strength=0.0):
        for attr, labels in SHEN_ORDER.items():
            scores = _option_probabilities(backend, prompt, PRIOR_QUESTIONS[attr], "ABCD"[:len(labels)], "none")
            prior[attr] = apply_calibration(_in_score_order(attr, scores), calibration[attr])
    return prior


@torch.inference_mode()
def plan(backend, record: dict, gate_calibration: dict, prior_calibration: dict) -> dict:
    """Choose which unspecified attributes to steer for this prompt and seed."""
    prompt = record["prompt"]
    raw_gate, class_probs = _read_gate(backend, prompt)
    gate = {name: int(score > gate_calibration[name]["tau"]) for name, score in raw_gate.items()}
    prior = _read_prior(backend, prompt, prior_calibration)
    pi = {attr: [1.0 / len(labels)] * len(labels) for attr, labels in SHEN_ORDER.items()}
    interventions = {}
    rates = dict.fromkeys(SHEN_ORDER, 0.0)
    targets = dict.fromkeys(SHEN_ORDER)
    modes = dict.fromkeys(SHEN_ORDER, "native")
    for attr, distribution in pi.items():
        if not gate["g_human"] or not gate[f"g_{attr}"]:
            continue
        draw = sample_minimal_intervention(
            record["sample_id"], record["sample_seed"], attr, prior[attr], distribution,
        )
        interventions[attr] = draw
        rates[attr] = draw["lambda_star"]
        targets[attr] = draw["target_idx"]
        if draw["intervene"]:
            modes[attr] = "debias"

    return {
        "gate": gate,
        "raw_gate": raw_gate,
        "class_probs": class_probs,
        "prior": prior,
        "interventions": interventions,
        "lambda_star": rates,
        "targets": targets,
        "modes": modes,
        "pi": pi,
        "native_kept": all(target is None for target in targets.values()),
    }
