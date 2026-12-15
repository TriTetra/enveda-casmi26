"""Layer 1: Authoritative CASMI 2026 metric identity & MRR@25 evaluation.

CRITICAL INVARIANT (verified against official metric source):
  `Chem.RemoveStereochemistry(mol)` MUST run BEFORE `TautomerEnumerator().Canonicalize(mol)`.
  Otherwise adjacent stereocenters freeze double-bond migration during tautomer canonicalization,
  mapping two drawings of the same connectivity skeleton to different InChIKey14 strings.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Iterable, Sequence
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

_TAUTOMER_CANONICALIZER = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=250_000)
def fast_ik14_from_smiles(smiles: str) -> str | None:
    """Fast skeleton InChIKey14 without slow tautomer enumeration (matches train.parquet `inchikey14`)."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        ik = Chem.MolToInchiKey(mol)
        return ik[:14] if ik else None
    except (ValueError, RuntimeError, TypeError):
        return None


@lru_cache(maxsize=250_000)
def canonicalize_smiles_to_ik14(smiles: str) -> str | None:
    """Return official skeleton-canonical InChIKey14, or None if invalid SMILES."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        canonical_mol = _TAUTOMER_CANONICALIZER.Canonicalize(mol)
        ik = Chem.MolToInchiKey(canonical_mol)
        return ik[:14] if ik else None
    except (ValueError, RuntimeError, TypeError):
        return None


@lru_cache(maxsize=250_000)
def heavy_atom_composition(smiles: str) -> tuple[tuple[str, int], ...] | None:
    """Cheap heavy-atom count signature (ignores H and formal charge so protomers/zwitterions match)."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    counts: dict[str, int] = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != "H":
            counts[sym] = counts.get(sym, 0) + 1
    return tuple(sorted(counts.items()))


@lru_cache(maxsize=250_000)
def metric_identity(smiles: str) -> tuple[str, tuple[tuple[str, int], ...]] | None:
    """Exact equivalence class key used by the competition metric."""
    ik14 = canonicalize_smiles_to_ik14(smiles)
    if ik14 is None:
        return None
    comp = heavy_atom_composition(smiles)
    return (ik14, comp) if comp is not None else None


@lru_cache(maxsize=250_000)
def fast_metric_identity(smiles: str) -> tuple[str, tuple[tuple[str, int], ...]] | None:
    """680x-faster intermediate dedup key (`fast_ik14_from_smiles` + `heavy_atom_composition`)."""
    ik14 = fast_ik14_from_smiles(smiles)
    if ik14 is None:
        return None
    comp = heavy_atom_composition(smiles)
    return (ik14, comp) if comp is not None else None


def dedup_smiles_by_metric(smiles_list: Iterable[str], limit: int = 25) -> list[str]:
    """Keep first valid occurrence of each official metric identity up to `limit`."""
    out: list[str] = []
    seen: set[tuple[str, tuple[tuple[str, int], ...]]] = set()
    for raw in smiles_list:
        s = str(raw).strip()
        if not s:
            continue
        ident = metric_identity(s)
        if ident is not None and ident not in seen:
            seen.add(ident)
            out.append(s)
            if len(out) >= limit:
                break
    return out


def safe_extend(primary: Sequence[str], backfill: Sequence[str], limit: int = 25) -> list[str]:
    """Preserve all unique identities from `primary` in exact order, filling free slots from `backfill`."""
    return dedup_smiles_by_metric(list(primary) + list(backfill), limit=limit)


def assert_monotone_identities(before: Sequence[str], after: Sequence[str]) -> None:
    """Assert `after` never drops or demotes the first occurrence of any metric identity in `before`."""
    old_ranks: dict[tuple, int] = {}
    for r, s in enumerate(before, 1):
        ident = metric_identity(s)
        if ident is not None:
            old_ranks.setdefault(ident, r)
    new_ranks: dict[tuple, int] = {}
    for r, s in enumerate(after, 1):
        ident = metric_identity(s)
        if ident is not None:
            new_ranks.setdefault(ident, r)
    for ident, old_r in old_ranks.items():
        assert ident in new_ranks and new_ranks[ident] <= old_r, (
            f"Identity {ident[0]} demoted from {old_r} to {new_ranks.get(ident)}"
        )


def reciprocal_rank_at_k(predicted_smiles: Sequence[str], truth_smiles_or_ik14: str, k: int = 25) -> tuple[float, int | None]:
    """Compute official reciprocal rank (1/r if r<=k else 0.0) and matched 1-based rank."""
    truth = str(truth_smiles_or_ik14).strip()
    # Accept either a 14-char InChIKey14 or a full SMILES as ground truth
    if len(truth) == 14 and truth.isalpha() and truth.isupper():
        truth_ik14 = truth
        truth_comp = None
    else:
        ident = metric_identity(truth)
        if ident is None:
            return 0.0, None
        truth_ik14, truth_comp = ident

    seen_ik14: set[str] = set()
    eff_rank = 0
    for s in predicted_smiles[:k]:
        # Cheap heavy-atom gate before slow tautomer canonicalization when truth_comp is known
        if truth_comp is not None and heavy_atom_composition(s) != truth_comp:
            ik = fast_ik14_from_smiles(s)
            if ik is not None and ik not in seen_ik14:
                seen_ik14.add(ik)
                eff_rank += 1
            continue
        ik = canonicalize_smiles_to_ik14(s)
        if ik is None or ik in seen_ik14:
            continue
        seen_ik14.add(ik)
        eff_rank += 1
        if ik == truth_ik14:
            return 1.0 / eff_rank, eff_rank
    return 0.0, None


def evaluate_predictions(
    sub_df: pd.DataFrame,
    truth_map: dict[str, str],
    k: int = 25,
) -> dict[str, float]:
    """Evaluate a submission DataFrame (`molecule_id, smiles`) against `{molecule_id: truth_smiles_or_ik14}`."""
    rrs, top1, top3, recall = [], [], [], []
    for mid, raw in zip(sub_df["molecule_id"].astype(str), sub_df["smiles"].astype(str)):
        if mid not in truth_map:
            continue
        preds = [x.strip() for x in raw.split(";") if x.strip()]
        rr, r = reciprocal_rank_at_k(preds, truth_map[mid], k=k)
        rrs.append(rr)
        top1.append(float(r == 1))
        top3.append(float(r is not None and r <= 3))
        recall.append(float(r is not None and r <= k))
    n = len(rrs)
    return {
        "n_molecules": float(n),
        "mrr25": float(np.mean(rrs)) if n else 0.0,
        "top1": float(np.mean(top1)) if n else 0.0,
        "top3": float(np.mean(top3)) if n else 0.0,
        "recall25": float(np.mean(recall)) if n else 0.0,
    }
