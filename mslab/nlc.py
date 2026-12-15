"""Layer 3: Neutral-Loss Consistency (NLC) Lego Block.

Detects labile functional groups directly on candidate molecular graphs (O-glycosides,
C-glycosides, acyl esters, sulfates, phosphates), predicts exact monoisotopic neutral losses
(including pairwise disjoint double losses), and scores candidates against observed MS/MS losses.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any, Sequence
import numpy as np

from mslab.chem import ATOM_MASSES, HCOOH, NH3, smiles_exact_mass_and_formula
from mslab.config import RuntimeEnv
from mslab.stage import register_stage
from mslab.types import PipelineState, SpectrumRecord
from rdkit import Chem

_H = ATOM_MASSES["H"]
_O = ATOM_MASSES["O"]
_C_GLYCOSIDE_CROSS_RING: tuple[float, float] = (120.04226, 90.03169)  # C4H8O4, C3H6O3


def _side_mass_and_atoms(mol: Chem.Mol, start_idx: int, cut_idx: int) -> tuple[float, frozenset[int]]:
    """Monoisotopic mass (neutralizing anions with +H) of atoms reachable from `start_idx` without crossing `cut_idx`."""
    pt = Chem.GetPeriodicTable()
    seen: set[int] = {start_idx}
    stack = [start_idx]
    while stack:
        atom = mol.GetAtomWithIdx(stack.pop())
        for nb in atom.GetNeighbors():
            j = nb.GetIdx()
            if j != cut_idx and j not in seen:
                seen.add(j)
                stack.append(j)
    mass = 0.0
    for j in seen:
        a = mol.GetAtomWithIdx(j)
        h_cnt = a.GetTotalNumHs() + (1 if a.GetFormalCharge() < 0 else 0)
        mass += pt.GetMostCommonIsotopeMass(a.GetSymbol()) + _H * h_cnt
    return mass, frozenset(seen)


def _is_anomeric_carbon(mol: Chem.Mol, atom: Chem.Atom, exclude_idx: int) -> bool:
    """Non-aromatic ring carbon bonded inside its ring to a ring oxygen (acetal / sugar C1)."""
    if atom.GetSymbol() != "C" or atom.GetIsAromatic() or not atom.IsInRing():
        return False
    for nb in atom.GetNeighbors():
        if nb.GetIdx() != exclude_idx and nb.GetSymbol() == "O" and nb.IsInRing():
            bond = mol.GetBondBetweenAtoms(atom.GetIdx(), nb.GetIdx())
            if bond is not None and bond.IsInRing():
                return True
    return False


@lru_cache(maxsize=100_000)
def compute_labile_losses(smiles: str, max_groups: int = 12) -> tuple[float, ...] | None:
    """Return sorted unique neutral-loss masses (Da) predicted from labile bonds of `smiles`."""
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    groups: list[tuple[tuple[float, ...], frozenset[int]]] = []
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
        for left, right in ((a1, a2), (a2, a1)):
            if left.GetSymbol() == "O" and left.GetDegree() == 2:
                if _is_anomeric_carbon(mol, right, left.GetIdx()):
                    m, side = _side_mass_and_atoms(mol, right.GetIdx(), left.GetIdx())
                    groups.append(((m - _H,), side))  # O-glycoside anhydro sugar loss
                elif right.GetSymbol() == "C" and any(
                    b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(right).GetSymbol() == "O"
                    for b in right.GetBonds()
                ):
                    m, side = _side_mass_and_atoms(mol, right.GetIdx(), left.GetIdx())
                    groups.append(((m - _H, m + _O + _H), side))  # acyl ketene or free acid
                elif right.GetSymbol() == "S":
                    m, side = _side_mass_and_atoms(mol, right.GetIdx(), left.GetIdx())
                    groups.append(((m - _H,), side))  # SO3
                elif right.GetSymbol() == "P":
                    m, side = _side_mass_and_atoms(mol, right.GetIdx(), left.GetIdx())
                    groups.append(((m - _H, m + _O + _H), side))  # HPO3 or H3PO4
            elif left.GetSymbol() == "C" and left.GetIsAromatic() and _is_anomeric_carbon(mol, right, left.GetIdx()):
                groups.append((_C_GLYCOSIDE_CROSS_RING, frozenset()))

    groups = groups[:max_groups]
    losses: list[float] = [d for g_losses, _ in groups for d in g_losses if d >= 50.0]
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            if groups[i][1] and groups[j][1] and not (groups[i][1] & groups[j][1]):
                losses.append(groups[i][0][0] + groups[j][0][0])
    if not losses:
        return ()
    arr = np.unique(np.round(np.asarray(losses, dtype=np.float64), 5))
    return tuple(float(x) for x in arr)


def extract_observed_loss_variants(
    spectra: Sequence[SpectrumRecord],
    min_loss_da: float = 75.0,
    min_rel_int: float = 0.02,
    tol_da: float = 0.004,
    tol_ppm: float = 8.0,
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Convert spectra into `(tol, rel_intensities, loss_variants_matrix)` accounting for NH4/HCOO shifts."""
    prepped: list[tuple[float, np.ndarray, np.ndarray]] = []
    for sp in spectra:
        if sp.adduct.endswith(("2+", "2-")) or not math.isfinite(sp.precursor_mz):
            continue
        mz = np.asarray(sp.mzs, dtype=np.float64)
        it = np.asarray(sp.intensities, dtype=np.float64)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        if not np.any(ok):
            continue
        mz, it = mz[ok], it[ok]
        it = it / it.max()
        loss = sp.precursor_mz - mz
        keep = (it >= min_rel_int) & (loss >= min_loss_da)
        if not np.any(keep):
            continue
        shifts = [0.0]
        if "NH4" in sp.adduct:
            shifts.append(NH3)
        if "FA" in sp.adduct or "HCOO" in sp.adduct or "CH2O2" in sp.adduct:
            shifts.append(HCOOH)
        variants = np.stack([loss[keep] - s for s in shifts], axis=1)
        tol = max(tol_da, tol_ppm * 1e-6 * sp.precursor_mz)
        prepped.append((tol, it[keep], variants))
    return prepped


def score_candidates_nlc(
    prepped_spectra: Sequence[tuple[float, np.ndarray, np.ndarray]],
    candidate_smiles: Sequence[str],
    min_diag_int: float = 0.05,
) -> tuple[np.ndarray | None, float]:
    """Return `(explained_share_per_candidate, max_diagnostic_strength)` or `(None, 0.0)`."""
    if not prepped_spectra or not candidate_smiles:
        return None, 0.0
    cand_losses = [compute_labile_losses(s) for s in candidate_smiles]
    per_spec: list[np.ndarray] = []
    max_strength = 0.0
    for tol, it, var in prepped_spectra:
        explained = np.zeros((len(candidate_smiles), len(it)), dtype=bool)
        for k, losses in enumerate(cand_losses):
            if losses:
                d_arr = np.asarray(losses, dtype=np.float64)
                explained[k] = (np.abs(var[:, :, None] - d_arr[None, None, :]) <= tol).any(axis=(1, 2))
        diag = explained.any(axis=0)
        total_diag = float(it[diag].sum())
        if total_diag < min_diag_int:
            continue
        max_strength = max(max_strength, total_diag)
        per_spec.append((explained[:, diag] * it[diag]).sum(axis=1) / total_diag)
    if not per_spec:
        return None, 0.0
    return np.mean(per_spec, axis=0), max_strength


@register_stage("neutral_loss_consistency")
@dataclass
class NeutralLossConsistencyBlock:
    """Re-ranks candidates (preserving Rank 1 by default) using labile neutral-loss consistency."""
    weight: float = 1.0
    allow_rank1_swap: bool = False
    lead_max: float = 0.10
    chal_min: float = 0.70
    min_strength: float = 0.15
    name: str = "neutral_loss_consistency"
    protect_rank1: bool = True
    session_guard_s: float | None = None

    def run(self, state: PipelineState, env: RuntimeEnv) -> dict[str, Any]:
        queries = state.artifacts.get("queries", {})
        with_losses, reordered = 0, 0
        for mid in state.molecule_ids:
            lst = state.candidates.get(mid, [])
            q = queries.get(mid)
            if len(lst) < 2 or q is None:
                continue
            prepped = extract_observed_loss_variants(q.spectra)
            scores, strength = score_candidates_nlc(prepped, [c.smiles for c in lst])
            if scores is None:
                continue
            with_losses += 1
            for c, sc in zip(lst, scores):
                c.scores["nlc_score"] = float(sc)
                c.scores["nlc_strength"] = float(strength)

            keys = [-math.log(i + 1) + self.weight * float(scores[i]) for i in range(len(lst))]
            order = [0] + sorted(range(1, len(lst)), key=lambda i: -keys[i])
            if (
                self.allow_rank1_swap
                and not self.protect_rank1
                and strength >= self.min_strength
                and scores[0] <= self.lead_max
            ):
                _, f0 = smiles_exact_mass_and_formula(lst[0].smiles)
                for idx in (1, 2):
                    if idx < len(lst) and scores[idx] >= self.chal_min:
                        _, fi = smiles_exact_mass_and_formula(lst[idx].smiles)
                        if f0 and fi == f0:
                            rest = [j for j in order if j not in (0, idx)]
                            order = [idx, 0] + rest
                            break
            if order != list(range(len(lst))):
                reordered += 1
                state.candidates[mid] = [lst[i] for i in order]
        return {"molecules_with_diag_losses": with_losses, "reordered": reordered}
