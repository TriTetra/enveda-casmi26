"""Layer 4: Leak-Free Identity-Disjoint Multi-Cohort Validation (Class-1 / Class-2 / Class-3).

Why public test.parquet CANNOT be used directly as CV:
  369/400 molecules in public test.parquet appear inside train.parquet (`enveda-np-examples` / `enveda-180`)
  at cosine >= 0.995 (it is a format-check placeholder replaced during Kaggle's hidden scoring rerun).

This module constructs honest held-out cohorts from `train.parquet`:
  - Class 1 (Library Direct): query structure has reference spectra in another scan/CE.
  - Class 2 (Known Structure, Unseen Spectrum): ALL spectra of query `inchikey14` (and cohort) stripped
    from reference spectral library; structure exists only in candidate structure pool.
  - Class 3 (Novel Natural Product): query `inchikey14` stripped from BOTH spectral library AND structure
    pool — tests analog propagation, virtual natural-product tier, and de novo generation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence
import numpy as np
import pandas as pd

from mslab.metric import canonicalize_smiles_to_ik14, evaluate_predictions


def expand_tautomer_exclusion(
    st_df: pd.DataFrame,
    seed_ik14: frozenset[str],
    seed_smiles: Sequence[str],
    seed_formulas: Sequence[str],
) -> frozenset[str]:
    """Expand `seed_ik14` to include any catalogue `inchikey14` whose tautomer-canonical IK14 matches (fast /c prefilter)."""
    from rdkit import Chem

    def _inchi_skel(smi: str) -> str | None:
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        inc = Chem.MolToInchi(m)
        parts = inc.split("/") if inc else []
        # /formula/connectivity/ (parts[1], parts[2]) — tautomer-invariant skeleton computed in ~0.2 ms
        return f"{parts[1]}/{parts[2]}" if len(parts) >= 3 else inc

    target_tauts = {canonicalize_smiles_to_ik14(s) for s in seed_smiles if s}
    target_tauts.discard(None)
    target_skels = {_inchi_skel(s) for s in seed_smiles if s}
    target_skels.discard(None)
    if not target_tauts or "molecular_formula" not in st_df.columns:
        return seed_ik14
    formula_set = {str(f) for f in seed_formulas if f}
    sub = st_df.loc[
        st_df["molecular_formula"].astype(str).isin(formula_set)
        & (~st_df["inchikey14"].astype(str).isin(seed_ik14))
    ]
    extra: set[str] = set(seed_ik14)
    for ik, smi in zip(sub["inchikey14"].astype(str), sub["normalized_smiles"].astype(str)):
        sk = _inchi_skel(smi)
        if sk in target_skels and canonicalize_smiles_to_ik14(smi) in target_tauts:
            extra.add(ik)
    return frozenset(extra)


def build_fold_stratified_holdout(
    enveda_fold0_df: pd.DataFrame,
    st_df: pd.DataFrame,
    n_queries: int = 1000,
    cohort_mode: str = "class2",
    seed: int = 42,
    pos_only_share: float = 0.690,
    both_share: float = 0.242,
) -> ValidationSplit:
    """Build stratified 1,000-mol fold0 timsTOF holdout matching test mode mix & 100% tautomer-disjoint."""
    assert cohort_mode in ("class1", "class2", "class3"), cohort_mode
    work = enveda_fold0_df.copy()
    work["is_pos"] = work["ionization_mode"].astype(str).str.lower() == "positive"
    grp = work.groupby("inchikey14").agg(
        n_pos=("is_pos", "sum"),
        n_tot=("is_pos", "count"),
        smiles=("normalized_smiles", "first"),
        formula=("molecular_formula", "first"),
    )
    pos_only = sorted(grp.index[(grp["n_pos"] > 0) & (grp["n_pos"] == grp["n_tot"])].tolist())
    both = sorted(grp.index[(grp["n_pos"] > 0) & (grp["n_pos"] < grp["n_tot"])].tolist())
    neg_only = sorted(grp.index[grp["n_pos"] == 0].tolist())

    n_pos_only = min(len(pos_only), round(n_queries * pos_only_share))
    n_both = min(len(both), round(n_queries * both_share))
    n_neg_only = min(len(neg_only), n_queries - n_pos_only - n_both)

    rng = np.random.default_rng(seed)
    chosen = sorted(
        rng.choice(pos_only, size=n_pos_only, replace=False).tolist()
        + rng.choice(both, size=n_both, replace=False).tolist()
        + rng.choice(neg_only, size=n_neg_only, replace=False).tolist()
    )
    sub = work[work["inchikey14"].isin(chosen)].copy()
    sub["molecule_id"] = "f0_" + sub["inchikey14"].astype(str)
    sub["spectrum_id"] = [f"s_f0_{i:06d}" for i in range(len(sub))]
    truth = {f"f0_{ik}": ik for ik in chosen}
    truth_smi = {f"f0_{ik}": str(grp.loc[ik, "smiles"]) for ik in chosen}

    chosen_set = frozenset(chosen)
    chosen_smiles = [str(grp.loc[ik, "smiles"]) for ik in chosen]
    chosen_formulas = [str(grp.loc[ik, "formula"]) for ik in chosen]
    taut_excl = expand_tautomer_exclusion(st_df, chosen_set, chosen_smiles, chosen_formulas)

    if cohort_mode == "class1":
        excl_lib: frozenset[str] = frozenset()
        excl_pool: frozenset[str] = frozenset()
    elif cohort_mode == "class2":
        excl_lib = taut_excl
        excl_pool = frozenset()
    else:
        excl_lib = taut_excl
        excl_pool = taut_excl

    keep_cols = [
        c for c in (
            "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
            "base_peak_intensity", "adduct", "ionization_mode", "instrument_type",
            "precursor_mz", "collision_energy_orig", "collision_energy_ev", "collision_energy_orig_units",
        )
        if c in sub.columns
    ]
    return ValidationSplit(
        cohort_name=f"enveda_fold0_{cohort_mode}_{len(chosen)}",
        query_df=sub[keep_cols].reset_index(drop=True),
        truth_ik14=truth,
        excluded_lib_ik14=excl_lib,
        excluded_pool_ik14=excl_pool,
        truth_smiles=truth_smi,
    )


@dataclass(frozen=True)
class ValidationSplit:
    cohort_name: str
    query_df: pd.DataFrame          # test.parquet-compatible columns (`molecule_id`, `spectrum_id`, ...)
    truth_ik14: dict[str, str]      # {molecule_id: inchikey14}
    excluded_lib_ik14: frozenset[str]
    excluded_pool_ik14: frozenset[str]
    truth_smiles: dict[str, str] = field(default_factory=dict)  # {molecule_id: canonical SMILES for exact metric eval}


def build_enveda_np_holdout(
    train_df: pd.DataFrame,
    n_queries: int = 250,
    cohort_mode: str = "class2",
    seed: int = 42,
) -> ValidationSplit:
    """Build a test.parquet-compatible timsTOF natural-product benchmark from `enveda-np-examples`."""
    assert cohort_mode in ("class1", "class2", "class3"), cohort_mode
    np_rows = train_df[train_df["ingest_lib"] == "enveda-np-examples"].copy()
    all_np_iks = sorted(np_rows["inchikey14"].dropna().astype(str).unique())
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(all_np_iks, size=min(n_queries, len(all_np_iks)), replace=False).tolist())

    sub = np_rows[np_rows["inchikey14"].isin(chosen)].copy()
    sub["molecule_id"] = "val_" + sub["inchikey14"].astype(str)
    sub["spectrum_id"] = [f"s_val_{i:06d}" for i in range(len(sub))]
    truth = {f"val_{ik}": ik for ik in chosen}
    ik_to_smi = (
        sub.dropna(subset=["normalized_smiles"])
        .groupby("inchikey14")["normalized_smiles"]
        .first()
        .to_dict()
    )
    truth_smi = {f"val_{ik}": str(ik_to_smi[ik]) for ik in chosen if ik in ik_to_smi}

    if cohort_mode == "class1":
        excl_lib: frozenset[str] = frozenset()
        excl_pool: frozenset[str] = frozenset()
    elif cohort_mode == "class2":
        # Strip ALL enveda-np-examples from library so analogues aren't leaked from sibling panel molecules
        excl_lib = frozenset(all_np_iks)
        excl_pool = frozenset()
    else:
        excl_lib = frozenset(all_np_iks)
        excl_pool = frozenset(chosen)

    keep_cols = [
        c for c in (
            "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
            "base_peak_intensity", "adduct", "ionization_mode", "instrument_type",
            "precursor_mz", "collision_energy_orig", "collision_energy_ev", "collision_energy_orig_units",
        )
        if c in sub.columns
    ]
    return ValidationSplit(
        cohort_name=f"enveda_np_{cohort_mode}",
        query_df=sub[keep_cols].reset_index(drop=True),
        truth_ik14=truth,
        excluded_lib_ik14=excl_lib,
        excluded_pool_ik14=excl_pool,
        truth_smiles=truth_smi,
    )


def bootstrap_mrr_diff(
    rr_a: Sequence[float],
    rr_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap 95% confidence interval for MRR(B) - MRR(A) across molecules."""
    a = np.asarray(rr_a, dtype=np.float64)
    b = np.asarray(rr_b, dtype=np.float64)
    assert a.shape == b.shape and len(a) > 0
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mrr_a": float(a.mean()),
        "mrr_b": float(b.mean()),
        "delta": float(diff.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_b_gt_a": float((boot_means > 0).mean()),
    }
