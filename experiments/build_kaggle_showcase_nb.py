"""Build `build/showcase/` — Public CPU-only visual showcase notebook for Kaggle (`kadirov0/casmi26-e006-solution-showcase`)."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from mslab.bundler import _cell
from mslab.config import COMPETITION_SLUG


def _extract_funcs(src_path: Path, names: tuple[str, ...]) -> dict[str, str]:
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            seg = ast.get_source_segment(src, node)
            assert seg, f"Missing segment for {node.name}"
            out[node.name] = seg
    assert set(out) == set(names), f"Missing functions: {set(names) - set(out)}"
    return out


DEMO_CODE = '''# Self-contained illustration of Family-Balanced wRRF + Bemis-Murcko Consensus (KEEP1=True)
import math
import numpy as np


def zscore(arr):
    arr = np.asarray(arr, dtype=np.float64)
    sd = float(np.std(arr))
    return (arr - float(np.mean(arr))) / sd if sd > 1e-9 else np.zeros_like(arr)


def wrrf(cols, weights, k_rrf=4.0):
    K = len(cols[0])
    acc = np.zeros(K, dtype=np.float64)
    for vec, fw in zip(cols, weights):
        for rnk, idx in enumerate(np.argsort(-vec, kind="stable")):
            acc[idx] += float(fw) / (k_rrf + float(rnk))
    return zscore(acc / sum(weights))


def murcko_posterior_consensus(scaffolds, rings, arom_rings, fsp3, z_ens):
    # Softmax posterior over top-K ensemble scores (no external database lookup!)
    sh = 2.0 * z_ens - np.max(2.0 * z_ens)
    p = np.exp(np.clip(sh, -30.0, 0.0))
    p /= np.sum(p)

    mk_post = {}
    for pj, sc in zip(p, scaffolds):
        mk_post[sc] = mk_post.get(sc, 0.0) + float(pj)

    e_nr = float(np.sum(p * rings))
    e_na = float(np.sum(p * arom_rings))
    e_fs = float(np.sum(p * fsp3))

    log_mp = np.array([math.log(mk_post[sc] + 1e-4) for sc in scaffolds])
    topo = np.array([
        -abs(nr - e_nr) - abs(na - e_na) - 2.0 * abs(fs - e_fs)
        for nr, na, fs in zip(rings, arom_rings, fsp3)
    ])
    return zscore(0.70 * zscore(log_mp) + 0.30 * zscore(topo))


# Toy 5-candidate isomer slate showing strict KEEP1=True + Ranks 2-5 reranking
cands = ["Cand_R1_Locked", "Cand_R2_Outlier", "Cand_R3_FlavoneA", "Cand_R4_FlavoneB", "Cand_R5_Chain"]
scaffolds = ["Scaffold_A", "Scaffold_B", "Scaffold_A", "Scaffold_A", "ACYCLIC"]
rings = np.array([3.0, 2.0, 3.0, 3.0, 0.0])
arom_rings = np.array([2.0, 1.0, 2.0, 2.0, 0.0])
fsp3 = np.array([0.15, 0.45, 0.18, 0.12, 0.72])

# Normalized family scores across 4 representative families (pos_only weights)
fam_cols = [
    zscore([0.4, -1.2, 1.3, 0.9, -1.4]),   # cos8
    zscore([0.5, -1.0, 1.1, 0.8, -1.4]),   # v14_dag
    zscore([0.3, -0.8, 1.2, 0.7, -1.4]),   # jn4
    zscore([0.2, -1.1, 1.4, 0.6, -1.1]),   # tims_cross_iso
]
fam_ws = [0.19, 0.15, 0.16, 0.09]

z_lin = zscore(sum(w * c for w, c in zip(fam_ws, fam_cols)) / sum(fam_ws))
z_rrf = wrrf(fam_cols, fam_ws, k_rrf=4.0)
sig0 = zscore(0.75 * z_lin + 0.25 * z_rrf)
z_mk = murcko_posterior_consensus(scaffolds, rings, arom_rings, fsp3, sig0)
sig = zscore(sig0 + 0.04 * z_mk)

idx = np.arange(len(cands), dtype=np.float64)
final_score = -np.log1p(idx) + 0.38 * sig
reranked_idx = np.concatenate([[0], 1 + np.argsort(-final_score[1:], kind="stable")])

print("Original order:", cands)
print("Murcko bonus:  ", np.round(z_mk, 3).tolist())
print("KEEP1 reranked:", [cands[i] for i in reranked_idx])
assert reranked_idx[0] == 0, "Rank-1 must remain strictly locked under KEEP1=True!"
'''


def build(kernel_id: str = "kadirov0/casmi26-e006-solution-showcase") -> Path:
    """Build CPU-fast public visual showcase notebook and metadata."""
    funcs = _extract_funcs(
        ROOT_DIR / "experiments" / "make_showcase_figures.py",
        ("_apply_style", "plot_lb_progression", "plot_architecture_and_weights", "plot_5090_cv_and_ablation"),
    )
    nb_cells = [
        _cell(
            "markdown",
            "\n".join([
                "# Enveda CASMI 2026 — Orthogonal Forward-Physics (`4-DAG/RRKM` + `timsTOF ICEBERG/GLACIER`) & Bemis-Murcko Consensus",
                "",
                "- **Full Modular Source Code, 5090 Training Scripts & 15 Unit Tests:** https://github.com/TriTetra/enveda-casmi26",
                "- **GPU Inference Kernel (`e006` Gold Final — `0.530` Public / `0.382` Private):** https://www.kaggle.com/code/kadirov0/casmi26-e006-gold-final",
                "",
                "This lightweight showcase walks through our verified submission progression (`0.363 -> 0.382` Private LB across `7,425` teams), the 24-model 11-family architecture, our RTX 5090 `timsTOF` domain fine-tuning gains, and the **Public-vs-Private generalization inversion** between `e006` and `e008`.",
                "",
                "| Submission | Summary | Public LB | Private LB |",
                "| :--- | :--- | :---: | :---: |",
                "| `e001` | Clean `mslab` baseline (`KEEP1=True`) | `0.520` | `0.363` |",
                "| `e004 v4` | 18-model + 5090 `ICEBERG Full` + `GLACIER` + `MS2-CLIP v2` + `TimsCrossIso` | `0.527` | `0.375` |",
                "| `e004 v2` | Same 18-model base + initial R1 swap arms | `0.529` | `0.375` |",
                "| `e005` | `+ V14` 56-ch Direct DAG `+ V18` 56-ch RRKM56 `+ PosUnanimous` | `0.529` | `0.376` |",
                "| **`e006`** | **Full 24-model (`+ V12x2` + `NeuralRRKM V1` + Bemis-Murcko + `PosUnanimous v2` + wRRF)** | `0.530` | **`0.382`** |",
                "| `e008 v3` | Ablation pruning `CLIPv2`/`TCI`/`NPX` & extra R1 arms (`C2_ARM='a'` + `KEEP1=True`) | **`0.531`** | `0.372` |",
            ]),
        ),
        _cell(
            "code",
            "\n".join([
                "from pathlib import Path",
                "import matplotlib.pyplot as plt",
                "import matplotlib.patches as mpatches",
                "import numpy as np",
                "",
                funcs["_apply_style"],
                "",
                funcs["plot_lb_progression"],
                "",
                "plot_lb_progression(save_path=Path('lb_progression_public_vs_private.png'), show=True)",
            ]),
        ),
        _cell(
            "markdown",
            "\n".join([
                "## 1. 24-Model 11-Family Architecture & Polarity-Aware Weighting (`e006`)",
                "",
                "1. **Stage 1 (`timsTOF` Forward Physics Base):** `e160` base combining `GLACIER timsTOF fold1` + RTX 5090 domain-adapted `ICEBERG-IntenGNN Full` with `KEEP1=True` and library shielding (`tau = 0.80–0.825`).",
                "2. **Stage 2 (24 Orthogonal Models across 11 Score Families):** `Cos8` (8 architectures), `JN4` (`V10`, `V9`, `CP`, `V11`), **`4-DAG/RRKM`** (`V14 Direct 56-ch DAG`, `V18 Markov 56-ch RRKM56`, `V12` 2-ckpt `v12c+v12b`, `NeuralRRKM V1`), RTX 5090 `MS2-CLIP v2` (2-seed) & `TimsCrossIso` (2-seed), `DreaMS-FP d3`, `PhysBreak` (`5ST+5LGB`), and `NPX` decoy trees.",
                "3. **Stage 3 (Polarity-Aware Cross-Family R1 Adjudicator):** Only swaps Rank-1 under strict multi-family agreement (`Arm A`, `Arm B-NegDual` strictly excluded from `pos_only`, `PosUnanimous v2` requiring 7-family agreement + GLACIER drop <= 0.35, `Arm C-NPX`).",
                "4. **Stage 4 (Ranks 2–25 `wRRF` + Bemis-Murcko Posterior Consensus):** Computes scaffold + ring-count + `FractionCSP3` posterior consensus purely from the top-25 ensemble distribution (zero external lookup bias) under strict `KEEP1=True`.",
            ]),
        ),
        _cell(
            "code",
            "\n".join([
                funcs["plot_architecture_and_weights"],
                "",
                "plot_architecture_and_weights(save_path=Path('ensemble_architecture_and_weights.png'), show=True)",
            ]),
        ),
        _cell(
            "markdown",
            "\n".join([
                "## 2. RTX 5090 Domain Fine-Tuning & What Our `e006` vs `e008` Ablation Proved",
                "",
                "- Fine-tuning `ICEBERG-IntenGNN` on `timsTOF` (`493` fold-1 validation groups) improved isomer `MRR` (`0.73727 -> 0.74308`), pairwise accuracy (`0.79834 -> 0.81566`), and entropy similarity (`0.35385 -> 0.37918`).",
                "- **`e006` (`0.530` Public / `0.382` Private) vs. `e008` (`0.531` Public / `0.372` Private):** Pruning `MS2-CLIP v2`, `TimsCrossIso`, `NPX`, and cross-family R1 arms moved `+0.001` higher on Public LB by hugging the `0.532` upstream base, **yet lost `-0.010` on Private LB** — confirming that our custom 5090 `timsTOF` models and cross-family R1 consensus drove strong out-of-distribution generalization on the harder Private test split.",
            ]),
        ),
        _cell(
            "code",
            "\n".join([
                funcs["plot_5090_cv_and_ablation"],
                "",
                "plot_5090_cv_and_ablation(save_path=Path('rtx5090_cv_and_ablation.png'), show=True)",
            ]),
        ),
        _cell(
            "markdown",
            "## 3. Minimal Runnable Core: Family-Balanced `wRRF` + Bemis-Murcko Consensus (`KEEP1=True`)",
        ),
        _cell("code", DEMO_CODE.strip()),
    ]

    nb = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out_dir = ROOT_DIR / "build" / "showcase"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = kernel_id.split("/")[-1]
    out_nb = out_dir / f"{slug}.ipynb"
    out_nb.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = {
        "id": kernel_id,
        "title": "CASMI26 e006 Solution Showcase",
        "code_file": out_nb.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": False,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["mass-spectrometry", "chemistry", "ensemble", "casmi26"],
        "competition_sources": [COMPETITION_SLUG],
        "dataset_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built Public Showcase -> {out_nb} ({out_nb.stat().st_size} B)")
    return out_nb


if __name__ == "__main__":
    build()
