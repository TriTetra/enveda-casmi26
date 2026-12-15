# Kaggle Dataset Card — `kadirov0/casmi26-mslab-5090-models`

![Dataset Cover](assets/dataset_cover_editorial.png)

## Published Kaggle Metadata

| Field | Value |
| :--- | :--- |
| **Dataset URL** | https://www.kaggle.com/datasets/kadirov0/casmi26-mslab-5090-models |
| **Title** | `CASMI26 timsTOF 5090 Model Weights (e006)` |
| **Subtitle** | `Domain-adapted ICEBERG-IntenGNN, MS2-CLIP v2 & TimsCrossIso (0.382 Private)` |
| **Visibility** | `Public` (`isPrivate: false`) |
| **License** | `CC0-1.0` |
| **Tags** | `chemistry`, `deep learning`, `pytorch`, `pre-trained model` |
| **Update Frequency** | `never` |
| **Provenance / Sources** | Enveda CASMI 2026 open competition training spectra (timsTOF / MassSpecGym), MassBank, and GNPS (`1,125,123` spectra across `248,257` molecules; `0` NIST rows). Open training and evaluation scripts: https://github.com/TriTetra/enveda-casmi26 |

---

# CASMI26 timsTOF 5090 Model Weights (`e006`)

Domain-adapted **timsTOF MS/MS** checkpoints trained on an **RTX 5090** workstation for the **Enveda CASMI 2026 — Molecule ID From Mass Spectra** competition.

These weights form the domain-native forward-physics and spectral-isomer backbone of our winning **`e006` Gold Final** ensemble (**Submission `59882782`**: **Public LB `0.530` | Private LB `0.382`**, `+0.010` Private LB ahead of our public-chasing ablation **`e008`**).

---

## Model Families & Verified Validation Metrics (`cv_report.json`)

| Model Family | Architecture & Role | Checkpoint(s) | Verified Validation / Paired Gain |
| :--- | :--- | :--- | :--- |
| **ICEBERG-IntenGNN Full** | `timsTOF` domain-adapted forward fragmentation intensity predictor (`SWA(3)`, `1,125,123` spectra) | `iceberg_inten_5090_full.pt` | Companion fold-1 (`493` isomer groups): Isomer MRR `0.73727 -> 0.74308`, Pairwise Acc `0.79834 -> 0.81566`, True Entropy Sim `0.35385 -> 0.37918` |
| **MS2-CLIP v2 (2-Seed)** | Dual-polarity (`[M+H]+` / `[M-H]-`) spectral-molecular contrastive bi-encoder | `ms2clip_v2_full_s1.pt`, `ms2clip_v2_full_s2.pt`, `ms2clip_v2_fold0.pt` | Fold-0 SWA val: MRR `0.90396`, R@1 `0.8350` (Pos `0.89411`, Neg `0.92351`, Neg-only `0.88587`); `47`-mol panel blend `+0.05912` MRR@25 (`p = 1.0`) |
| **TimsCrossIso (2-Seed)** | Cross-attention MS/MS peak-to-substructure isomer disambiguation ranker | `tims_cross_iso_full_s1.pt`, `tims_cross_iso_full_s2.pt`, `tims_cross_iso_fold0.pt` | Fold-0 SWA val: MRR `0.58048` (best `0.58533`); paired bootstrap over MS2-CLIP v2: **`+0.06387` MRR**, 95% CI `[+0.04725, +0.08061]`, **`p = 1.0`** |

---

## File Inventory

| File | Exact Size | Role |
| :--- | ---: | :--- |
| `iceberg_inten_5090_full.pt` | `16,555,795` B (`16.56 MB`) | Full-data `SWA(3)` `timsTOF` ICEBERG-IntenGNN weights (`e006` Stage 1 & Stage 4 anchor) |
| `ms2clip_v2_fold0.pt` | `49,556,221` B (`47.26 MiB`) | Fold-0 validation checkpoint for MS2-CLIP v2 (`seed 20261214`) |
| `ms2clip_v2_full_s1.pt` | `49,556,473` B (`47.26 MiB`) | Full-data MS2-CLIP v2 bi-encoder, seed 1 (`20261214`) |
| `ms2clip_v2_full_s2.pt` | `49,556,473` B (`47.26 MiB`) | Full-data MS2-CLIP v2 bi-encoder, seed 2 (`20261215`) |
| `tims_cross_iso_fold0.pt` | `22,410,427` B (`21.37 MiB`) | Fold-0 validation checkpoint for TimsCrossIso (`seed 20261214`) |
| `tims_cross_iso_full_s1.pt` | `22,410,779` B (`21.37 MiB`) | Full-data TimsCrossIso isomer ranker, seed 1 (`20261214`) |
| `tims_cross_iso_full_s2.pt` | `22,410,779` B (`21.37 MiB`) | Full-data TimsCrossIso isomer ranker, seed 2 (`20261215`) |
| `ms2clip_v3_infer.py` | `9,136` B (`9.1 KB`) | Standalone offline inference helper for MS2-CLIP v2 checkpoints |
| `tims_cross_iso_infer.py` | `15,804` B (`15.8 KB`) | Standalone offline inference helper for TimsCrossIso checkpoints |
| `cv_report.json` | `4,339` B (`4.3 KB`) | Machine-readable CV metrics, paired bootstrap CIs, and training audit |

---

## Training Provenance & Zero-NIST Audit

All checkpoints were trained exclusively on open, competition-compliant spectral libraries (`CC0-1.0`):

- **Total training spectra (`iceberg_5090_full` audit):** `1,125,123` spectra across `248,257` unique molecules
  - Enveda Natural Product spectra: `87,410`
  - Enveda non-NP spectra: `609,260`
  - External open libraries (MassBank / GNPS / MassSpecGym): `428,453`
- **Leakage & Compliance Checks:** `val_np_isomer_groups: 0`, `overlap: 0`, **`nist_rows_removed: 0`** (strict zero-NIST dataset).

---

## Offline Kaggle Quickstart

```python
import json, sys
from pathlib import Path

MODEL_DIR = Path("/kaggle/input/casmi26-mslab-5090-models")
sys.path.insert(0, str(MODEL_DIR))

cv = json.loads((MODEL_DIR / "cv_report.json").read_text())
print("ICEBERG fold-1 isomer MRR:", cv["iceberg_5090_fold1"]["final_metrics"]["val_isomer_mrr"])
print("TimsCrossIso +delta MRR:", cv["tims_cross_iso_fold0"]["additive_boot_vs_ms2clip_v2"]["delta"])

import ms2clip_v3_infer
import tims_cross_iso_infer
```

---

## Related Resources

- **Published Solution Writeup:** https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/e006-4dag-rrkm-5090-timstof-murcko-0382
- **Winning Inference Notebook (`e006` Gold Final, `0.530` Public / `0.382` Private):** https://www.kaggle.com/code/kadirov0/casmi26-e006-gold-final
- **Visual Solution Showcase & Interactive Demo:** https://www.kaggle.com/code/kadirov0/casmi26-e006-solution-showcase
- **Full Modular Source Code, 5090 Training Scripts & Unit Tests:** https://github.com/TriTetra/enveda-casmi26
