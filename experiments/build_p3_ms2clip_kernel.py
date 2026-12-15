"""Build `build/p3_ms2clip_timstof/` — Pillar P3 timsTOF Pos+Neg MS2-CLIP Training Kernel (Kaggle T4)."""
from __future__ import annotations

import base64
import hashlib
import json
import zlib
from pathlib import Path

from mslab.bundler import PACKAGE_MODULES_ORDER, _cell
from mslab.config import COMPETITION_SLUG


def build(kernel_id: str = "kadirov0/casmi26-p3-ms2clip-timstof-fold0") -> Path:
    root = Path(__file__).resolve().parent.parent
    pkg_dir = root / "mslab"
    file_blobs = {}
    for mod in PACKAGE_MODULES_ORDER:
        txt = (pkg_dir / mod).read_text(encoding="utf-8")
        file_blobs[f"mslab/{mod}"] = (hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16], txt)
    blob_b64 = base64.b64encode(zlib.compress(json.dumps(file_blobs, separators=(",", ":")).encode("utf-8"), 9)).decode("ascii")
    src_text = (root / "experiments" / "train_timstof_ms2clip.py").read_text(encoding="utf-8")

    cells = [
        _cell("markdown", "# CASMI26 Pillar P3 — `timsTOF-Native` Pos+Neg Contrastive MS2-CLIP (Fold-0, 0 NIST)"),
        _cell(
            "code",
            "\n".join([
                "import base64, hashlib, json, zlib",
                "from pathlib import Path",
                "PKG_ROOT = Path('/kaggle/working')",
                f"FILES = json.loads(zlib.decompress(base64.b64decode({blob_b64!r})).decode('utf-8'))",
                "for rel, (sha16, content) in FILES.items():",
                "    assert hashlib.sha256(content.encode('utf-8')).hexdigest()[:16] == sha16, rel",
                "    dst = PKG_ROOT / rel",
                "    dst.parent.mkdir(parents=True, exist_ok=True)",
                "    dst.write_text(content, encoding='utf-8')",
                f"Path('/kaggle/working/train_timstof_ms2clip.py').write_text({src_text!r}, encoding='utf-8')",
                "print(f'Unpacked {len(FILES)} mslab modules + train_timstof_ms2clip.py')",
            ]),
        ),
        _cell(
            "code",
            "\n".join([
                "import subprocess, sys",
                "r = subprocess.run([sys.executable, '/kaggle/working/train_timstof_ms2clip.py'], check=False)",
                "assert r.returncode == 0, f'Training failed rc={r.returncode}'",
            ]),
        ),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_dir = root / "build" / "p3_ms2clip_timstof"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = kernel_id.split("/")[-1]
    nb_path = out_dir / f"{slug}.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")

    meta = {
        "id": kernel_id,
        "title": "CASMI26 P3 MS2CLIP timsTOF PosNeg Fold0",
        "code_file": nb_path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "machine_shape": "NvidiaTeslaT4",
        "competition_sources": [COMPETITION_SLUG],
        "dataset_sources": [
            "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
            "dmitriigluzdov/casmi26-natural-product-knowledge-table",
            "metric/rdkit-2026-3-3-wheel",
        ],
        "kernel_sources": [],
        "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built P3 kernel -> {nb_path} ({nb_path.stat().st_size / 1024:.1f} KB)")
    return nb_path


if __name__ == "__main__":
    build()
