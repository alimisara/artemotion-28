"""Install experiment dependencies while preserving Colab's PyTorch stack."""
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

_FRAMEWORK_PACKAGES = ("torch", "torchvision", "torchaudio", "triton", "pytorch-triton")
_TORCH_PROBE = """
import json
import torch
print(json.dumps({"version": torch.__version__, "cuda_build": torch.version.cuda,
                  "cuda_available": torch.cuda.is_available()}))
"""


def _framework_versions():
    versions = {}
    for package in _FRAMEWORK_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return versions


def _torch_runtime():
    # Import PyTorch in a separate process so the notebook kernel can import
    # it after pip has installed the requested NumPy and other dependencies.
    return json.loads(subprocess.check_output([sys.executable, "-c", _TORCH_PROBE], text=True))


def install_requirements(root, *, vision=False, require_cuda=False, extra=()):
    """Install project packages and verify the installed PyTorch runtime is preserved."""
    before = _framework_versions()
    if (vision or require_cuda) and "torch" not in before:
        raise RuntimeError("Start with a Colab runtime that already has PyTorch installed.")
    runtime = _torch_runtime() if vision or require_cuda else None
    if require_cuda and not (runtime["cuda_build"] and runtime["cuda_available"]):
        raise RuntimeError(
            f"Before installation: PyTorch {runtime['version']}, "
            f"CUDA build {runtime['cuda_build']}, CUDA available {runtime['cuda_available']}. "
            "Start a fresh Colab GPU runtime before running this notebook."
        )

    requirements = "requirements-clip.txt" if vision else "requirements.txt"
    with TemporaryDirectory() as temporary:
        constraints = Path(temporary) / "framework.txt"
        constraints.write_text(
            "".join(f"{package}=={installed}\n" for package, installed in before.items()),
            encoding="utf-8",
        )
        command = [sys.executable, "-m", "pip", "install", "--constraint", str(constraints),
                   "-r", str(Path(root) / "research" / requirements), *extra]
        plan = Path(temporary) / "pip-plan.json"
        subprocess.run([*command, "--dry-run", "--quiet", "--report", str(plan)], check=True)
        planned = {entry["metadata"]["name"].lower().replace("_", "-")
                   for entry in json.loads(plan.read_text(encoding="utf-8"))["install"]}
        changed = sorted(planned.intersection(_FRAMEWORK_PACKAGES))
        if changed:
            raise RuntimeError(f"Pip requested a change to Colab's PyTorch stack: {', '.join(changed)}")
        subprocess.run(command, check=True)

    if _framework_versions() != before:
        raise RuntimeError("Dependency installation changed the runtime's PyTorch packages.")
    if runtime is not None:
        if _torch_runtime() != runtime:
            raise RuntimeError("Dependency installation changed the PyTorch CUDA runtime.")
        print(f"PyTorch {runtime['version']} | CUDA build {runtime['cuda_build']} "
              f"| CUDA available {runtime['cuda_available']}")
