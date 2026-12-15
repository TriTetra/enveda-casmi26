# Orthogonal Forward-Physics (4-DAG/RRKM + timsTOF ICEBERG/GLACIER) & Bemis-Murcko Consensus — Private 0.382+ (What Worked & What Didn't)

First, huge thanks to the Enveda & Kaggle teams and everyone who shared CC0-1.0 models/baselines openly (`cosmorin`, `jnliang`, `hukumjailer`, `raykkretzschmar`, `saiprakashnayak`, `zjzdgrzh`). Our goal was to build a clean, leakage-free, reproducible ensemble (`mslab`) on top of strong community blocks, with honest validation on both **what helped** and **what hurt** on Public/Private LB.

- **GitHub Repository (full modular code, 5090 training scripts, notebook builders & 15 unit tests):** https://github.com/TriTetra/enveda-casmi26
- **Kaggle Notebook:** *(will link `kadirov0/casmi26-e006-gold-final` / `kadirov0/casmi26-e008-clean-keep1-4dag` once final rerun finishes)*

---

## Progression Table (Public -> Private LB)

| Variant | Key Changes | Status | Public | Private |
| :--- | :--- | :---: | :---: | :---: |
| `e001` | Clean `mslab` tabular/meta baseline (`KEEP1=True`) | Complete | `0.520` | `0.363` |
| `e004 v4` | `cos8` + `jn4` + 5090 `ICEBERG-IntenGNN Full` + `GLACIER fold1` + `DreaMS` + `PhysBreak` + 5090 `CLIPv2`/`TCI` | Complete | `0.527` | `0.375` |
| `e004 v2` | Same 18-model base + adjusted R1 swap arms | Complete | `0.529` | `0.375` |
| `e005` | `+ V14` 56-ch Direct DAG `+ V18` 56-ch RRKM56 `+ PosUnanimous` R1 | Complete | `0.529` | `0.376` |
| **`e006`** | **`+ V12` 2-ckpt (`v12c+v12b`) `+ NeuralRRKM V1` + Bemis-Murcko consensus + family-balanced wRRF** | Complete | **`0.530`** | **`0.382`** |
| `e008 v3` | Pruned `CLIPv2`/`TCI`/`NPX` noise + verbatim `C2_ARM='a'` + strict `KEEP1=True` across 10 families (`cos8+jn4+4-DAG/RRKM+DreaMS+PhysBreak+GLACIER+ICEBERG`) | `PENDING` | — | — |

---

## What Worked

1. **Combining All Four Orthogonal Combinatorial DAG / RRKM Physics Scorers (`+0.006` Private):**
   Adding the 56-channel `V14 Direct DAG` + `V18 Markov RRKM56` moved Private LB `0.375 -> 0.376` (`e005`), and completing the suite with 40-channel `V12` (`v12c+v12b`) + `NeuralRRKM V1` alongside `Bemis-Murcko` consensus in `e006` jumped Private LB **`0.376 -> 0.382`**.
2. **Ensemble-Posterior Bemis-Murcko & Ring/Fsp3 Topology Consensus:**
   Instead of external library lookups (which suffer missing-SMILES coverage bias), computing scaffold + ring-count + `FractionCSP3` posterior consensus purely over the top-25 ensemble distribution itself gave a clean, leakage-free signal for Ranks 2–25.
3. **Domain-Adapted `timsTOF` Forward Models (`ICEBERG-IntenGNN` & `GLACIER`):**
   Fine-tuning `ICEBERG` on `timsTOF` improved held-out fold-1 isomer `MRR` (`0.73727 -> 0.74308`), pairwise accuracy (`0.79834 -> 0.81566`), and entropy similarity (`0.35385 -> 0.37918`).
4. **Strict `KEEP1=True` & Family-Balanced wRRF:**
   Normalizing within model families (`cos8`, `jn4`, `4-DAG/RRKM`, `DreaMS`, `PhysBreak`) before hybrid Z-score + weighted RRF prevented any single 8-model block from drowning out genuine physical fragmentation diversity.

---

## What Didn't Work (Honest Failures)

1. **Over-Weighting Custom Dual-Encoder Retrieval (`MS2-CLIP v2` + `TimsCrossIso`) on Small Training Data:**
   On isolated `val_fold=0` (`500` mols), `MS2-CLIP v2` hit `0.90396` MRR and `TimsCrossIso` added `+0.06387` (`p=1.0`). Yet when added to a strong multi-arch panel (`panel_benchmark`), blending them actually **hurt** (`-0.00481` to `-0.02404`), and giving them `23–32%` weight in `e004` dragged Public LB down (`0.527–0.529` vs the `0.532` base). Strong local pair/fold retrieval metrics do **not** automatically mean marginal value over a stronger downstream ranker.
2. **Aggressive Uncalibrated Rank-1 Swaps (`Arm B-NegDual`, `Arm C-NPX`, `blind_rescue`):**
   Adding extra R1 override heuristics on top of upstream `C2_ARM='a'` dropped `e004` below the `0.532` upstream rank-1 accuracy. Because MRR heavily weights top-1, even 2–3 false Rank-1 swaps erase gains made across Ranks 2–25. This motivated `e008` (`KEEP1=True` + verbatim `C2_ARM='a'` + pruning `CLIPv2`/`TCI`/`NPX`).
3. **Last-Minute Compute Trap:**
   Long hidden-test reruns (~6–8.5 hours) meant several late-day insights couldn't finish a Public LB cycle before the final submission lock, making disciplined local `panel_benchmark` + `KEEP1` ablations far more important than late hyperparameter tweaks.

Good luck to everyone on the final Private leaderboard standings!
