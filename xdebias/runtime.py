"""Select the native model's Python environment without changing the caller's packages."""

from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import shutil
import subprocess
import sys


def _installed(requirements: Path) -> bool:
    # VILA-U, BAGEL and SenseNova require incompatible Transformers versions.
    for line in requirements.read_text().splitlines():
        package, _, pin = line.partition("==")
        if not pin:
            package = line.split()[0]
        try:
            installed = version(package).split("+")[0]
        except PackageNotFoundError:
            return False
        if package in {"torch", "torchvision", "transformers", "huggingface-hub", "numpy"} and installed != pin:
            return False
    return True


def use_model_environment(model: str) -> None:
    requirements = Path(__file__).resolve().parents[1] / "requirements" / f"{model}.txt"
    if _installed(requirements):
        return

    if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1") or not shutil.which("nvidia-smi"):
        raise SystemExit("Image generation requires an NVIDIA CUDA GPU.")
    if os.environ.get("XDEBIAS_ISOLATED"):
        raise SystemExit(f"Check the model dependencies in {requirements}.")

    uv = shutil.which("uv")
    if not uv:
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "xdebias/launcher"
        uv = cache / "bin/uv"
        if not uv.is_file():
            subprocess.run([
                sys.executable, "-m", "pip", "install", "--target", str(cache),
                "--only-binary=:all:", "--no-deps", "uv==0.9.18",
            ], check=True)

    print(f"Preparing an isolated Python environment for {model} with uv.", flush=True)
    os.environ["XDEBIAS_ISOLATED"] = "1"
    os.environ.pop("PYTHONPATH", None)
    python = "3.10" if model == "vila_u" else "3.11"
    os.execv(uv, [
        str(uv), "run", "--no-project", "--isolated", "--python", python,
        "--with-requirements", str(requirements), "python", *sys.argv,
    ])
