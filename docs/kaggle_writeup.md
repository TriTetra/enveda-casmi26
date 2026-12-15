# Orthogonal Forward-Physics (4-DAG/RRKM + timsTOF ICEBERG/GLACIER) & Bemis-Murcko Consensus — Private 0.382 (`+0.010` vs Public-Chasing Ablation)

Thanks to the Enveda & Kaggle teams and everyone who shared CC0-1.0 baselines and weights (`cosmorin`, `jnliang`, `hukumjailer`, `raykkretzschmar`, `saiprakashnayak`, `zjzdgrzh`). Our goal was to build a clean, leakage-free modular ensemble (`mslab`) combining domain-adapted `timsTOF` models, 4 combinatorial DAG/RRKM physics scorers, and Bemis-Murcko posterior consensus — and our final two submissions produced an interesting **Public vs Private LB inversion** worth sharing.

- **Published Kaggle Solution Writeup:** https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/e006-4dag-rrkm-5090-timstof-murcko-0382
- **Visual Solution Walkthrough Notebook (Kaggle, Public):** https://www.kaggle.com/code/kadirov0/casmi26-e006-solution-showcase
- **Full 24-Model GPU Inference Notebook (`e006`, best Private `0.382`):** https://www.kaggle.com/code/kadirov0/casmi26-e006-gold-final
- **RTX 5090 timsTOF Model Weights Dataset (`CC0-1.0`):** https://www.kaggle.com/datasets/kadirov0/casmi26-mslab-5090-models
- **GitHub Repository (`mslab`, 5090 training scripts, builders & 15 unit tests):** https://github.com/TriTetra/enveda-casmi26

---

## Ablation Table & Visual Progression (`0.363 -> 0.382` Private)

![LB Progression and Public vs Private Inversion](https://raw.githubusercontent.com/TriTetra/enveda-casmi26/main/docs/assets/lb_progression_public_vs_private.png)

| Variant | Key Changes | Public | Private |
| :--- | :--- | :---: | :---: |
| `e001` | Clean `mslab` baseline (`KEEP1=True`) | `0.520` | `0.363` |
| `e004 v4` | `cos8` + `jn4` + 5090 `ICEBERG-IntenGNN Full` + `GLACIER fold1` + `DreaMS` + `PhysBreak` + 5090 `CLIPv2`/`TCI` | `0.527` | `0.375` |
| `e004 v2` | Same 18-model base + initial R1 swap arms | `0.529` | `0.375` |
| `e005` | `+ V14` 56-ch Direct DAG `+ V18` 56-ch RRKM56 `+ PosUnanimous` R1 | `0.529` | `0.376` |
| **`e006`** | **Full 24-model: `+ V12` 2-ckpt (`v12c+v12b`) `+ NeuralRRKM V1` + Bemis-Murcko consensus + `PosUnanimous v2` + family-balanced wRRF** | `0.530` | **`0.382`** |
| `e008 v3` | Ablation removing 5090 `CLIPv2`/`TCI`/`NPX` & extra R1 arms (keeping `4-DAG/RRKM`, `Murcko`, `ICEBERG/GLACIER`, verbatim `C2_ARM='a'`) | **`0.531`** | `0.372` |

---

## Architecture & Polarity-Aware Weighting (`e006`)

![e006 24-Model Pipeline Architecture and Polarity-Aware Family Weights](https://raw.githubusercontent.com/TriTetra/enveda-casmi26/main/docs/assets/ensemble_architecture_and_weights.png)

---

## What Worked

![RTX 5090 Fold-1 Gains and Private LB Incremental Waterfall](https://raw.githubusercontent.com/TriTetra/enveda-casmi26/main/docs/assets/rtx5090_cv_and_ablation.png)

1. **Full 24-Model Orthogonal Stack (`e006`: `0.382` Private, `+0.019` vs Baseline):**
   Combining all four orthogonal DAG/RRKM forward-physics models (`V14 Direct 56-ch DAG`, `V18 Markov 56-ch RRKM56`, `V12` `v12c+v12b`, `NeuralRRKM V1`) lifted Private LB from `0.375 -> 0.376` (`e005`) -> **`0.382`** (`e006`).
2. **RTX 5090 `timsTOF`-Native Models + Cross-Family R1 Adjudication (`+0.010` Private over `e008`):**
   Our direct `e006` (`0.530 / 0.382`) vs `e008` (`0.531 / 0.372`) ablation proves that our custom `timsTOF` `ICEBERG-IntenGNN Full` (fold-1 isomer MRR `0.73727 -> 0.74308`, entropy sim `0.35385 -> 0.37918`), 2-seed `MS2-CLIP v2` (`val_mrr=0.90396`), 2-seed `TimsCrossIso` (`+0.06387` additive over CLIP), `NPX`, and polarity-aware R1 adjudication (`PosUnanimous v2` + `Arm B-NegDual`) generalized strongly to the Private split despite costing `-0.001` on Public LB.
3. **Ensemble-Posterior Bemis-Murcko & Topology Consensus:**
   Scoring Bemis-Murcko scaffolds, ring counts, aromatic rings, and `FractionCSP3` from the top-25 ensemble distribution itself gave a clean, zero-leakage signal for Ranks 2–25 without missing-SMILES external lookup bias.
4. **Strict `KEEP1=True` & Family-Balanced wRRF:**
   Normalizing within model families before hybrid Z-score + weighted RRF (`k=4`) prevented 8-model homogeneous clusters from drowning out orthogonal physical fragmentation scorers.

---

## Key Lessons / What Didn't Work

1. **Public-Chasing Ablation (`0.530 -> 0.531`) Cost `-0.010` Private LB:**
   In `e008`, pruning our `MS2-CLIP v2` / `TimsCrossIso` / `NPX` models and cross-family R1 adjudicator moved closer to the upstream `0.532` Public baseline (`0.531`), yet dropped Private LB from `0.382` down to `0.372`.
2. **Small-Panel Calibration Trap:**
   On a 52-molecule local benchmark (`eval_fold0_panel_v2_tci.json`), adding `TimsCrossIso` looked slightly negative (`-0.00481`), underestimating its out-of-distribution diversity value on the full Private test set.
3. **Late-Deadline Compute Constraints:**
   `~6–8.5h` hidden reruns severely limit late-day iteration cycles, making strict `KEEP1` ablations and fast fail-closed local unit tests essential.

Congrats to all winners!
