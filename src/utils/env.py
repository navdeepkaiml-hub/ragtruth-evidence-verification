"""Record the software/hardware environment next to every result file."""
from __future__ import annotations

import platform
import subprocess
import sys
from importlib import metadata

KEY_PKGS = [
    "numpy", "pandas", "scikit-learn", "scipy", "pysbd", "torch", "transformers",
    "sentence-transformers", "huggingface-hub", "tokenizers", "PyYAML", "tqdm", "matplotlib",
]


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def hf_revision(model_name: str):
    """Exact Hugging Face commit hash of a model repo (None if offline)."""
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(model_name).sha
    except Exception:
        return None


def environment_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "packages": {}}
    for p in KEY_PKGS:
        try:
            info["packages"][p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
    except ImportError:
        info["cuda_available"] = False
    info["git_commit"] = git_commit()
    return info
