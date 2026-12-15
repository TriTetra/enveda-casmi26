# Enveda CASMI 2026 — Final Competition Archive (`mslab`)

- **Competition:** [Enveda CASMI 2026 — Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
- **Closed:** `2026-12-14 23:59 UTC` (`7,425` teams)
- **Metric:** `MRR@25` over skeleton-canonical `InChIKey14`
- **Compliance:** Zero NIST rows, zero external leakage, `CC0-1.0` / competition-compliant assets only
- **Best Submission (`e006`, Ref `59882782`):** **Public LB `0.530` | Private LB `0.382`** (`+0.019` vs `e001` baseline, `+0.010` vs public-chasing `e008` ablation; matching the Top-5% Silver medal cutoff `#371 / 7,425 = 0.382`, Bronze cutoff `#742 = 0.374`, Gold cutoff `#24 = 0.433`; auto-selected via Top-2 Public alongside `e008` `0.531`)

---

## Live Public Artifacts (5 Linked Resources)

1. **Published Kaggle Solution Writeup:** https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/e006-4dag-rrkm-5090-timstof-murcko-0382
2. **Kaggle Visual Solution Showcase Notebook (`COMPLETE`, Public):** https://www.kaggle.com/code/kadirov0/casmi26-e006-solution-showcase
3. **Kaggle Winning GPU Inference Notebook (`e006`, `COMPLETE`, Public):** https://www.kaggle.com/code/kadirov0/casmi26-e006-gold-final
4. **Kaggle RTX 5090 Weights Dataset (`CC0-1.0`, Public):** https://www.kaggle.com/datasets/kadirov0/casmi26-mslab-5090-models
5. **GitHub Repository (`main`, Public):** https://github.com/TriTetra/enveda-casmi26

---

## Complete Scored Submissions History (All 6 `COMPLETE` Submissions)

| Variant | Ref | Date (UTC) | Source Kernel | Public LB | Private LB | Notes |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| `e001` | `59408576` | `2026-12-05 21:05` | `kadirov0/casmi26-e001-mslab-0-520-baseline` | `0.520` | `0.363` | Clean `mslab` baseline (`KEEP1=True`) |
| `e004 v2` | `59869061` | `2026-12-14 13:21` | `kadirov0/casmi26-e004-gold-5090-ensemble` | `0.529` | `0.375` | 18-model + `GLACIER timstof_fold1` + 5090 `MS2-CLIP v2` + `TimsCrossIso` |
| `e004 v4` | `59879337` | `2026-12-14 17:09` | `kadirov0/casmi26-e004-gold-5090-ensemble` | `0.527` | `0.375` | Added 5090 `ICEBERG-IntenGNN Full` |
| `e005` | `59879321` | `2026-12-14 17:08` | `kadirov0/casmi26-e005-gold-5090-rrkm` | `0.529` | `0.376` | Added `V14` 56-ch Direct DAG + `V18` 56-ch RRKM56 + `PosUnanimous` R1 |
| **`e006`** | **`59882782`** | **`2026-12-14 18:29`** | **`kadirov0/casmi26-e006-gold-final`** | **`0.530`** | **`0.382`** | **Best: 24-model (`V14+V18+V12x2+RRKM_V1` + 5090 `ICEBERG`/`CLIPv2`/`TCI` + `Murcko` + `PosUnanimous v2`)** |
| `e008 v3` | `59890335` | `2026-12-14 22:55` | `kadirov0/casmi26-e008-clean-keep1-4dag` | **`0.531`** | `0.372` | Ablation pruning `CLIPv2`/`TCI`/`NPX` & restoring verbatim `C2_ARM='a'` (`+0.001` Public, `-0.010` Private) |

---

## RTX 5090 Checkpoints & Zero-NIST Audit Summary (`cv_report.json`)

- **`ICEBERG-IntenGNN` Fold-1 Validation (`493` NP isomer groups):**
  - Isomer `MRR`: `0.73727` → **`0.74308`**
  - Isomer `R@1`: `0.59229` → **`0.59432`**
  - Pairwise accuracy: `0.79834` → **`0.81566`**
  - True spectral entropy similarity: `0.35385` → **`0.37918`**
- **`iceberg_5090_full` Full-Data Training Audit (`SWA(3)`):**
  - Total training spectra: **`1,125,123`** (`87,410` Enveda NP + `609,260` Enveda non-NP + `428,453` MassBank/GNPS/MassSpecGym)
  - Unique molecules: **`248,257`** | `val_np_isomer_groups: 0` | `overlap: 0` | **`nist_rows_removed: 0`**
- **`MS2-CLIP v2` Fold-0 Validation (`seed 20261214`):**
  - SWA `val_mrr_all`: **`0.90396`**, `val_r1_all`: `0.835`, Pos `0.89411`, Neg `0.92351`, Neg-only `0.88587` (`best_epoch_mrr: 0.90136`)
  - 47-mol panel blend (`alpha=0.6`): `0.67707` → **`0.7362`** (`+0.05912` MRR@25, `p = 1.0`)
- **`TimsCrossIso` Fold-0 Validation (`seed 20261214`):**
  - SWA `val_mrr_all`: **`0.58048`**, `val_r1_all`: `0.376` (`best_epoch_mrr: 0.58533`)
  - Additive paired bootstrap over `MS2-CLIP v2`: `0.66457` → **`0.72844`** (**`+0.06387` MRR**, 95% CI `[+0.04725, +0.08061]`, **`p = 1.0`**)
  - 52-mol small benchmark calibration (`fold0_panel_v2_tci`): base `0.97115` vs `+TimsCrossIso k1` `0.96635` (`-0.00481`), highlighting small-panel saturation relative to full Private generalization.

---

## Kaggle Workspace Hygiene Record

- **Deleted 4 unsubmitted failed/cancelled kernels:**
  - `kadirov0/casmi26-e002-532plus-r1adjudicator` (`ERROR`)
  - `kadirov0/casmi26-e003-5090-ms2clip-v2` (`CANCEL_ACKNOWLEDGED`)
  - `kadirov0/casmi26-e007-gold-fortress` (`CANCEL_ACKNOWLEDGED`)
  - `kadirov0/casmi26-e007-gold-fortress-p100` (`CANCEL_ACKNOWLEDGED`)
- **Preserved 6 CASMI26 kernels:**
  - **2 Public:** `casmi26-e006-solution-showcase`, `casmi26-e006-gold-final`
  - **4 Private (scored-submission lineage preserved):** `casmi26-e008-clean-keep1-4dag`, `casmi26-e005-gold-5090-rrkm`, `casmi26-e004-gold-5090-ensemble`, `casmi26-e001-mslab-0-520-baseline`

---

## Documentation Index

- Publication figures: [`docs/assets/`](assets/) (`lb_progression_public_vs_private.png`, `ensemble_architecture_and_weights.png`, `rtx5090_cv_and_ablation.png`, `dataset_cover_editorial.png`)
- Published Competition Writeup: [`docs/kaggle_writeup.md`](kaggle_writeup.md)
- Published Dataset Card & Metadata Mirror: [`docs/dataset_card.md`](dataset_card.md)
