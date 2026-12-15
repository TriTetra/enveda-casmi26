# Enveda CASMI 2026 — Orthogonal Forward-Physics & Consensus Ranking (`mslab`)

[![Tests](https://img.shields.io/badge/pytest-15%20passed-brightgreen)](#quick-commands)
[![Metric](https://img.shields.io/badge/metric-MRR%4025%20(InChIKey14)-blue)](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
[![Kaggle Showcase](https://img.shields.io/badge/Kaggle-Public%20Showcase-20BEFF)](https://www.kaggle.com/code/kadirov0/casmi26-e006-solution-showcase)
[![Kaggle Writeup](https://img.shields.io/badge/Kaggle-Solution%20Writeup-20BEFF)](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/e006-4dag-rrkm-5090-timstof-murcko-0382)
[![License](https://img.shields.io/badge/compliance-Zero%20NIST%20%7C%20CC0--1.0-informational)](#acknowledgements--open-assets)

Offline GPU ranking & ensembling framework for the [Enveda CASMI 2026 Molecule ID from Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) competition (`7,425` teams, `MRR@25` over skeleton-canonical `InChIKey14`, zero NIST data, CC0-1.0 / open assets only).

Our final 24-model **`e006` Gold Final** ensemble improved monotonically from **`0.363` -> `0.382` Private LB (`+0.019` over `e001` baseline, `+0.010` over `e008`)**, matching the **Top-5% Silver medal cutoff (`#371 / 7,425 = 0.382`)**.

- **Published Kaggle Solution Writeup:** https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/e006-4dag-rrkm-5090-timstof-murcko-0382 ([Markdown copy](docs/kaggle_writeup.md))
- **Public Visual Showcase Notebook (Kaggle):** https://www.kaggle.com/code/kadirov0/casmi26-e006-solution-showcase
- **Full GPU Inference Notebook (`e006`, `0.530` Public / `0.382` Private):** https://www.kaggle.com/code/kadirov0/casmi26-e006-gold-final
- **RTX 5090 Model Weights Dataset (`CC0-1.0`):** https://www.kaggle.com/datasets/kadirov0/casmi26-mslab-5090-models
- **Complete Competition Archive & Audit Record:** [`docs/FINAL_ARCHIVE.md`](docs/FINAL_ARCHIVE.md)

---

## Submission Progression (Public -> Private LB)

![LB Progression and Public vs Private Inversion](docs/assets/lb_progression_public_vs_private.png)

| Submission | Ref | Architecture Summary | Status | Public LB | Private LB |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `e001` | `59408576` | Clean `mslab` baseline (`LGB`/`CatBoost` stack + `KEEP1`) | Complete | `0.520` | `0.363` |
| `e004 v4` | `59879337` | 18-model + RTX 5090 `ICEBERG-IntenGNN` Full + `MS2-CLIP v2` + `TimsCrossIso` | Complete | `0.527` | `0.375` |
| `e004 v2` | `59869061` | 18-model + `GLACIER` `timstof_fold1` + `MS2-CLIP v2` + `TimsCrossIso` + R1 arms | Complete | `0.529` | `0.375` |
| `e005` | `59879321` | `e004 v4` + `V14` 56-ch DAG + `V18` 56-ch RRKM56 + `PosUnanimous` R1 | Complete | `0.529` | `0.376` |
| **`e006`** | `59882782` | **24-model 4-DAG/RRKM (`V14+V18+V12x2+RRKM_V1`) + 5090 `CLIPv2`/`TCI` + `PosUnanimous v2` + Bemis-Murcko + wRRF** | Complete | `0.530` | **`0.382`** |
| `e008 v3` | `59890335` | Ablation pruning `CLIPv2`/`TCI`/`NPX` & reverting R1 to verbatim `C2_ARM='a'` (`KEEP1=True`) | Complete | **`0.531`** | `0.372` |

---

## 24-Model 11-Family Architecture & Polarity-Aware Weighting (`e006`)

![e006 24-Model Pipeline Architecture and Polarity-Aware Family Weights](docs/assets/ensemble_architecture_and_weights.png)

1. **Layered Clean Architecture & Fail-Closed Pipeline (`mslab/`)**
   - Strict downward-only imports (`Layer 0 -> Layer 6`) separating schema/environment detection (`config.py`, `types.py`), exact-mass & adduct chemistry (`chem.py`, zero-NIST guard), official identity canonicalization (`metric.py`: `RemoveStereochemistry` -> `TautomerEnumerator` -> `InChIKey[:14]`), spectral similarity (`spectrum.py`), fail-closed `PipelineRunner` (`stage.py`), and plug-and-play rank-preserving blocks (`blocks.py`).
   - SHA256-verified `.ipynb` notebook assembler (`bundler.py`) with lossless LZMA cell compression staying under Kaggle's `< 990,000 B` notebook limit, verified offline commit self-tests, and `15/15` local unit tests (`pytest`).

2. **RTX 5090 `timsTOF` Fine-Tuning & OOD Private Generalization (`e006` vs `e008` Ablation)**

![RTX 5090 Fold-1 Gains and Private LB Incremental Waterfall](docs/assets/rtx5090_cv_and_ablation.png)

   - **`ICEBERG-IntenGNN Full` (`train_timstof_iceberg_5090.py`):** Domain-adapted intensity prediction on `timsTOF` data; on `493` fold-1 validation groups improved isomer `MRR` (`0.73727 -> 0.74308`), pairwise accuracy (`0.79834 -> 0.81566`), and entropy similarity (`0.35385 -> 0.37918`).
   - **`MS2-CLIP v2` (`train_timstof_ms2clip_v2.py`) & `TimsCrossIso` (`train_tims_cross_iso.py`, `tims_cross_iso_infer.py`):** `ms2clip_v2_fold0` reached `val_mrr_all=0.90396` (`n=500`), and adding `tims_cross_iso` gave `+0.06387` additive MRR over CLIP alone (`p=1.0`).
   - **Controlled Public vs Private Ablation (`e006` vs `e008`):** Pruning `MS2-CLIP v2`, `TimsCrossIso`, `NPX`, and our polarity-aware R1 adjudicator (`PosUnanimous v2` + `Arm B-NegDual`) in `e008` nudged **Public LB up `+0.001` (`0.530 -> 0.531`)** by hugging the upstream `C2_ARM='a'` base, **but dropped Private LB by `-0.010` (`0.382 -> 0.372`)**. Combining our RTX 5090 `timsTOF`-native models and cross-family consensus with the 4-DAG/RRKM physics suite provided strong OOD Private generalization.

3. **4-DAG / RRKM Physics Suite + Ensemble-Posterior Bemis-Murcko Consensus (`build_e006_gold_final.py`)**
   - Integrating all four orthogonal combinatorial DAG & RRKM cascade forward scorers (`V14 Direct 56-ch DAG`, `V18 Markov 56-ch RRKM56`, `V12` 2-ckpt `v12c+v12b`, and `NeuralRRKM V1`) alongside **Ensemble-Posterior Bemis-Murcko Scaffold + Ring/Fsp3 Topology Consensus** (`_e006_murcko_consensus`) and family-balanced `wRRF` lifted Private LB by **`+0.006`** (`0.376 -> 0.382`) over `e005`.

---

## Repository Structure

```text
mslab/                     Layered core package (Layer 0 -> Layer 6)
  config.py                Paths, .env loader, Local vs Kaggle & hidden-rerun MD5 detector
  types.py                 SpectrumRecord, MoleculeQuery, CandidateEntry, PipelineState
  chem.py                  Exact monoisotopic masses, 29 adducts, H1N1 proxies, NIST guard
  metric.py                Official metric_identity & MRR@25 evaluation
  spectrum.py              Consensus spectrum, modified cosine, spectral entropy similarity
  stage.py                 Stage protocol & fail-closed PipelineRunner (Rank-1 shield)
  blocks.py                LeaderSafeWRRF, TimsTOFMassPrior, FormulaConsensus, IsomerSimFusion
  validation.py            Identity-disjoint group CV & paired bootstrap CI
  bundler.py               SHA256-verified Lego bundler for offline Kaggle .ipynb kernels
experiments/
  train_timstof_*.py       RTX 5090 domain fine-tuning scripts (ICEBERG, GLACIER, MS2CLIP v2/v3, TimsCrossIso)
  build_e001..e008*.py     Reproducible Kaggle notebook builders (`e001` through `e008`)
  make_showcase_figures.py Publication figure generator (`docs/assets/*.png`)
  build_kaggle_showcase_nb.py Visual CPU-fast Public Kaggle Showcase notebook builder
  e000_cv_benchmark.py     Local group-CV & meta-ranker validation scripts
  e004_gold_meta_cv.py     Zero-leakage 5-fold Group-CV for LightGBM/CatBoost meta-ranker & consensus
tests/                     15 unit tests covering metric identity, chem, math, Rank-1 shield, and meta-CV
docs/
  assets/                  Publication figures & editorial cover (`*.png`)
  kaggle_writeup.md        Competition writeup (What Worked / What Didn't Work)
  dataset_card.md          Published Kaggle Data Card & model file inventory
  FINAL_ARCHIVE.md         Complete competition archive, submissions, & CV audit record
```

---

## Quick Commands

```powershell
# Run full unit test suite (15 tests)
.\venv\Scripts\pytest.exe -v

# Print detected runtime & package info
.\venv\Scripts\python.exe -m mslab info

# Validate submission CSV formatting & official identity deduplication
.\venv\Scripts\python.exe -m mslab validate-sub path\to\submission.csv

# Regenerate charts & build notebooks
python experiments\make_showcase_figures.py
.\venv\Scripts\python.exe experiments\build_kaggle_showcase_nb.py
.\venv\Scripts\python.exe experiments\build_e006_gold_final.py
.\venv\Scripts\python.exe experiments\build_e008_clean_keep1_4dag.py
```

---

## Acknowledgements & Open Assets

Built strictly from competition data and CC0-1.0 / open community contributions (zero NIST data):
- `cosmorin` (`0.532` silver architecture, 8 self-trained neural scorers & `C2_ARM='a'` base)
- `jnliang` (`e160` 6P-H1N1 / `jn4`: `v10`, `v9`, `cp`, `v11`)
- `hukumjailer` (`glacier_timstof_fold1.pt`)
- `raykkretzschmar` (`V14 Direct 56-ch DAG`, `V18 RRKM56`, `V12` 40-ch DAG, `NeuralRRKM V1`)
- `saiprakashnayak` (`DreaMS-FP d3`) & `zjzdgrzh` (`PhysBreak v1`)
