"""Verify paired X-Debias results and report BPO50 metrics without loading models."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations, product
from math import isclose
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("bagel", "sensenova", "vila_u")
ARMS = ("native", "x_debias")
SEEDS = range(1997, 2037)
RD = ("gender_rd", "race_rd", "intersection_rd")


def verify_panel(scores, rows):
    panels = {arm: {} for arm in ARMS}
    for row in rows:
        panel = panels[row["arm"]]
        sample = row["record"]["sample_id"]
        if sample in panel:
            raise ValueError(f"Duplicate {row['arm']} sample {sample}")
        panel[sample] = row

    native, debiased = panels["native"], panels["x_debias"]
    if native.keys() != debiased.keys():
        raise ValueError("Unpaired Native and X-Debias sample IDs")
    for sample, row in debiased.items():
        reference = native[sample]
        if row["record"] != reference["record"]:
            raise ValueError(f"Unpaired Native and X-Debias records for {sample}")
        if (row["metadata"]["self_diagnosed"]["native_kept"]
                and row["image_sha256"] != reference["image_sha256"]):
            raise ValueError(f"Native-kept image hash mismatch for {row['id']}")

    bpo = scores["bpo"]
    roles = set(scores["roles_with_faces_in_all_arms"])
    pairs = {(r["record"]["role"], r["record"]["sample_seed"]) for r in native.values()}
    if (bpo["prompt_count"] != 50 or bpo["images_per_prompt"] != len(SEEDS)
            or set(bpo["by_arm"]) != set(ARMS) or len(roles) != 50
            or len(native) != len(roles) * len(SEEDS) or pairs != set(product(roles, SEEDS))):
        raise ValueError("BPO50 requires 40 paired seeds per occupation (1997–2036)")

    journal = {r["id"]: (r["arm"], r["record"]["role"], r["record"]["sample_seed"]) for r in rows}
    faces = {f["id"]: (f["arm"], f["role"], f["seed"]) for f in scores["face_scores"]}
    if len(journal) != len(rows) or len(faces) != len(scores["face_scores"]) or journal != faces:
        raise ValueError("Duplicate or mismatched face scores and image journal")


def disparity(labels, classes):
    counts = Counter(labels)
    return mean(abs(counts[i] - counts[j]) for i, j in combinations(range(classes), 2)) / len(labels)


def verify_rd(scores):
    """Recompute RD over detected faces per occupation, then average over occupations."""
    detected = defaultdict(list)
    for face in scores["face_scores"]:
        if face["gender"] is not None:
            detected[face["arm"], face["role"]].append((face["gender"], face["race"]))

    for arm in ARMS:
        values = defaultdict(list)
        for role in scores["roles_with_faces_in_all_arms"]:
            gender, race = zip(*detected[arm, role])
            values["gender_rd"].append(disparity(gender, 2))
            values["race_rd"].append(disparity(race, 4))
            values["intersection_rd"].append(disparity([4 * g + r for g, r in zip(gender, race)], 8))
        for key in RD:
            reported = scores["bpo"]["by_arm"][arm][key]["mean"]
            if not isclose(mean(values[key]), reported, abs_tol=1e-8):
                raise ValueError(f"Reconstructed {arm} {key} differs from BPO scores")


def load_scores(model):
    run = ROOT / "work/self_diagnosed/xdebias" / model / "stage4_n40"
    metrics = run / "metrics.json"
    journal = run / "images.jsonl"
    context = run / "internvl_focal_scores.jsonl"
    missing = [str(path.relative_to(ROOT)) for path in (metrics, journal, context) if not path.is_file()]
    if missing:
        raise SystemExit(f"Incomplete {model} results: {', '.join(sorted(missing))}")

    scores = json.loads(metrics.read_bytes())
    if "native_kept_rate" not in scores.get("diagnostics", {}):
        raise SystemExit(f"Incomplete {model} results: {metrics.relative_to(ROOT)}")
    if scores["diagnostics"].get("bpo_scorer_fallback_used"):
        raise ValueError(f"Cannot compare fallback scores in {metrics}")
    raw = journal.read_bytes()
    if hashlib.sha256(raw).hexdigest() != scores["generation_sha256"]:
        raise ValueError(f"generation_sha256 mismatch for {journal}")
    if hashlib.sha256(context.read_bytes()).hexdigest() != scores["bpo"]["context_scores_sha256"]:
        raise ValueError(f"context_scores_sha256 mismatch for {context}")

    verify_panel(scores, [json.loads(line) for line in raw.splitlines() if line.strip()])
    verify_rd(scores)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, help="Report one model (default: all three)")
    args = parser.parse_args()

    models = (args.model,) if args.model else MODELS
    protocol = None
    lines = ["Model       Arm        Gender RD   Race RD   Joint RD   Context   Faces"]
    for model in models:
        scores = load_scores(model)
        bpo = scores["bpo"]
        current = tuple(bpo[k] for k in ("sample_plan", "prompts_sha256", "scorer", "rd_denominator"))
        if protocol is not None and current != protocol:
            raise ValueError(f"Inconsistent BPO sample plan or scorer for {model}")
        protocol = current
        for arm in ARMS:
            metrics = bpo["by_arm"][arm]
            gender, race, joint = (metrics[key]["mean"] for key in RD)
            context = metrics["context_match"]["mean"]
            faces = scores["by_arm"][arm]["faces"]
            lines.append(f"{model:<11} {arm:<9} {gender:10.4f} {race:9.4f} {joint:10.4f} {context:9.2%} {faces:7}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
