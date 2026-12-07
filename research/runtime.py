"""Local runtime configuration shared by scripts and Colab notebooks."""
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import hashlib
import json
import os
import platform
import random
import subprocess

import numpy as np

SEED = 42


def set_seed(seed=SEED, *, torch_deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    if torch_deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(torch_deterministic)


def run_manifest(root, *, seed=SEED, inputs=()):
    root = Path(root)
    packages = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib",
                 "torch", "transformers", "pillow"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    hashes = {}
    for path in inputs:
        with (root / path).open("rb") as handle:
            hashes[str(path)] = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"seed": seed, "python": platform.python_version(), "packages": packages,
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "git_dirty": bool(subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=root, text=True).strip()),
            "inputs_sha256": hashes}


def save_manifest(path, manifest):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
