"""Load the trained X-Debias parameters and their pinned native model."""

from contextlib import contextmanager
from hashlib import sha256
from importlib.util import spec_from_file_location
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock
from huggingface_hub import constants, hf_hub_download, snapshot_download
from safetensors.torch import load_file

from .backends import load_backend
from .backends.adapters import inject_value_lora, load_adapter_state


SOURCE_PATHS = {
    "mit-han-lab/vila-u": ("vila_u/",),
    "ByteDance-Seed/Bagel": ("modeling/", "data/", "inferencer.py"),
    "OpenSenseNova/SenseNova-U1": ("src/sensenova_u1/",),
}


def load_parameters(name: str):
    folder = Path(__file__).parent / "parameters" / name
    config = json.loads((folder / "config.json").read_text())
    if config["model"]["backend"] != name:
        raise ValueError(f"X-Debias parameters do not match {name}")
    adapter = {}
    slots = [{} for _ in config["summary_offsets"] or [0]]
    for filename, digest in config["files"].items():
        path = folder / filename
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"X-Debias checkpoint is incomplete or corrupted: {path}")
        for key, tensor in load_file(path).items():
            if key.startswith("adapter."):
                adapter[key.removeprefix("adapter.")] = tensor
            else:
                _, slot, layer, basis = key.split(".")
                slots[int(slot)].setdefault(int(layer), {})[basis] = tensor
    return config, adapter, slots


def native_source(repository: str, revision: str) -> Path:
    """Cache a clean checkout of the implementation paired with these weights."""
    root = Path(constants.HF_HOME) / "xdebias" / repository
    root.mkdir(parents=True, exist_ok=True)
    repo = root / revision
    with FileLock(str(repo) + ".lock"):
        if not repo.is_dir():
            if constants.HF_HUB_OFFLINE:
                raise FileNotFoundError(f"Native source is not cached at {repo}. Run once online.")
            with TemporaryDirectory(dir=root) as temp:
                def git(*args):
                    subprocess.run(["git", "-C", temp, *args], check=True)

                # Exclude upstream datasets, example images and training assets.
                git("init", "-q")
                git("remote", "add", "origin", f"https://github.com/{repository}.git")
                git("config", "remote.origin.promisor", "true")
                git("config", "remote.origin.partialclonefilter", "blob:none")
                git("config", "core.sparseCheckout", "true")
                paths = (*SOURCE_PATHS[repository], "LICENSE*")
                (Path(temp) / ".git/info/sparse-checkout").write_text("".join(f"/{p}\n" for p in paths))
                git("fetch", "-q", "--filter=blob:none", "--depth=1", "origin", revision)
                git("checkout", "-q", "--detach", revision)
                Path(temp).rename(repo)
        checkout = ["git", "-C", str(repo)]
        head = subprocess.check_output([*checkout, "rev-parse", "HEAD"], text=True).strip()
        if head != revision or subprocess.run([*checkout, "diff", "--quiet", "HEAD"]).returncode:
            raise RuntimeError(f"Expected a clean checkout of {repository} at {revision} in {repo}")
    return repo


class _VilaModules:
    """Use VILA-U's Transformers replacements without editing site-packages."""

    def __init__(self, repo):
        folder = repo / "vila_u/train/transformers_replace"
        self.paths = {
            "transformers." + ".".join(p.relative_to(folder).with_suffix("").parts): p
            for p in folder.rglob("*.py")
        }

    def find_spec(self, fullname, path, target=None):
        if fullname in self.paths:
            return spec_from_file_location(fullname, self.paths[fullname])


@contextmanager
def _vila_imports(repo):
    finder = _VilaModules(repo)
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)


def load_model(name: str, config: dict, adapter: dict):
    model = config["model"].copy()
    repo = native_source(config["source"], model["upstream_commit"])
    weights = Path(snapshot_download(config["repository"], revision=config["revision"]))
    if name == "vila_u":
        model["siglip_config"] = hf_hub_download(
            "google/siglip-large-patch16-256", "config.json",
            revision="d0da9f876e7d66b4e250cd2450c3ba2ce735e447",
        )
        with _vila_imports(repo):
            backend = load_backend(name, repo, weights, model)
    else:
        backend = load_backend(name, repo, weights, model)
    inject_value_lora(backend.model, backend.value_module_names(), **config["adapter"])
    load_adapter_state(backend.model, adapter)
    backend.model.eval()
    return backend
