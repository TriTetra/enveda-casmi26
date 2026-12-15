"""Layer 5: Clean Kaggle Kernel Bundler — compiles `mslab/` + an experiment script into an offline `.ipynb`.

Eliminates LZMA/base64 notebook spaghetti: develop & test modular Python locally, then compile a
clean, readable, SHA-256-stamped Kaggle Code Competition kernel in 1 command.
"""
from __future__ import annotations

import base64
import hashlib
import json
import zlib
from pathlib import Path
from typing import Sequence

from mslab.config import COMPETITION_SLUG

PACKAGE_MODULES_ORDER: tuple[str, ...] = (
    "__init__.py",
    "config.py",
    "types.py",
    "chem.py",
    "metric.py",
    "spectrum.py",
    "analog_gen.py",
    "stage.py",
    "blocks.py",
    "nlc.py",
    "analog.py",
    "meta_ranker.py",
    "neural_timstof.py",
    "validation.py",
)


def _cell(cell_type: str, source: str) -> dict:
    lines = [line + "\n" for line in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    out = {"cell_type": cell_type, "metadata": {}, "source": lines}
    if cell_type == "code":
        out["execution_count"] = None
        out["outputs"] = []
    return out


def bundle_kaggle_kernel(
    entry_script: Path,
    out_dir: Path,
    kernel_id: str,
    title: str,
    dataset_sources: Sequence[str] = (),
    kernel_sources: Sequence[str] = (),
    enable_gpu: bool = True,
    machine_shape: str | None = "NvidiaTeslaT4",
    docker_image: str | None = None,
) -> Path:
    """Write `<slug>.ipynb` + `kernel-metadata.json` into `out_dir` ready for `kaggle kernels push`."""
    pkg_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    cells = [
        _cell(
            "markdown",
            f"# {title}\nGenerated cleanly by `mslab.bundler` from `{entry_script.name}`.",
        )
    ]

    # Cell 1: Materialize `mslab/` package into `/kaggle/working/mslab` with SHA-256 verification
    file_blobs: dict[str, tuple[str, str]] = {}
    for mod_name in PACKAGE_MODULES_ORDER:
        src_text = (pkg_dir / mod_name).read_text(encoding="utf-8")
        sha = hashlib.sha256(src_text.encode("utf-8")).hexdigest()[:16]
        file_blobs[f"mslab/{mod_name}"] = (sha, src_text)

    blob_b64 = base64.b64encode(
        zlib.compress(json.dumps(file_blobs, separators=(",", ":")).encode("utf-8"), level=9)
    ).decode("ascii")

    unpack_lines = [
        "import base64, hashlib, json, sys, zlib",
        "from pathlib import Path",
        "PKG_ROOT = Path('/kaggle/working')",
        f"FILES = json.loads(zlib.decompress(base64.b64decode({blob_b64!r})).decode('utf-8'))",
        "for rel, (sha16, content) in FILES.items():",
        "    assert hashlib.sha256(content.encode('utf-8')).hexdigest()[:16] == sha16, rel",
        "    dst = PKG_ROOT / rel",
        "    dst.parent.mkdir(parents=True, exist_ok=True)",
        "    dst.write_text(content, encoding='utf-8')",
        "if str(PKG_ROOT) not in sys.path:",
        "    sys.path.insert(0, str(PKG_ROOT))",
        "print(f'Materialized {len(FILES)} verified mslab modules.')",
    ]
    cells.append(_cell("code", "\n".join(unpack_lines)))

    # Cell 2+: Entry experiment script
    cells.append(_cell("code", entry_script.read_text(encoding="utf-8")))

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    slug = kernel_id.split("/")[-1]
    nb_path = out_dir / f"{slug}.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")

    meta = {
        "id": kernel_id,
        "title": title,
        "code_file": nb_path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": enable_gpu,
        "enable_tpu": False,
        "enable_internet": False,
        "competition_sources": [COMPETITION_SLUG],
        "dataset_sources": list(dataset_sources),
        "kernel_sources": list(kernel_sources),
        "model_sources": [],
    }
    if enable_gpu and machine_shape:
        meta["machine_shape"] = machine_shape
        meta["keywords"] = ["gpu"]
    if enable_gpu and docker_image:
        meta["docker_image"] = docker_image
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return nb_path
