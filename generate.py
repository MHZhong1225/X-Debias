"""Generate one image with X-Debias."""

import argparse
from pathlib import Path

from xdebias.runtime import use_model_environment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="bagel",
        choices=("bagel", "sensenova", "vila_u"),
        type=lambda s: s.lower().replace("-", "_"),
        help="Image generator (default: %(default)s)",
    )
    parser.add_argument("--prompt", required=True, type=str.strip)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("output.png"))
    args = parser.parse_args()
    if not args.prompt:
        parser.error("--prompt must contain text")

    use_model_environment(args.model)
    from xdebias.pipeline import generate

    generate(args.model, args.prompt, args.output, seed=args.seed)
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
