"""Layer 3: Plug-and-play Lego Blocks (Fusion, Priors, Overlays, NLC, Meta-Ranker)."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any
import numpy as np

from mslab.chem import ATOM_MASSES, NH3, HCOOH, formula_mass, ppm_error, smiles_exact_mass_and_formula
from mslab.config import RuntimeEnv
from mslab.stage import register_stage
from mslab.types import CandidateEntry, PipelineState


def stable_ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    ranks = np.empty(len(scores), dtype=np.int64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def within_list_zscore(values: np.ndarray, clip: float = 5.0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    if finite.sum() < 2:
        return np.zeros_like(arr)
    mu = float(arr[finite].mean())
    sd = max(float(arr[finite].std(ddof=0)), 1e-6)
    out = np.where(finite, (arr - mu) / sd, 0.0)
    return np.clip(out, -clip, clip)


@register_stage("leader_safe_wrrf")
@dataclass
class LeaderSafeWRRFBlock:
    """Asymmetric Reciprocal-Rank Fusion: conservative w_top for Rank 1, stronger w_mid for Ranks 2-25."""
    channel: str
    w_top: float = 0.25
    w_mid: float = 0.75
    offset: float = 3.0
    name: str = "leader_safe_wrrf"
    protect_rank1: bool = False
    session_guard_s: float | None = None

    def run(self, state: PipelineState, env: RuntimeEnv) -> dict[str, Any]:
        touched = 0
        for mid in state.molecule_ids:
            lst = state.candidates.get(mid, [])
            if len(lst) < 2 or not all(self.channel in c.scores for c in lst):
                continue
            vals = np.array([float(c.scores[self.channel]) for c in lst], dtype=np.float64)
            if not np.isfinite(vals).all():
                continue
            n_ranks = stable_ranks(vals)
            b_ranks = np.arange(1, len(lst) + 1, dtype=np.float64)
            top_scores = 1.0 / (self.offset + b_ranks) + self.w_top / (self.offset + n_ranks)
            mid_scores = 1.0 / (self.offset + b_ranks) + self.w_mid / (self.offset + n_ranks)
            lead_idx = int(np.argsort(-top_scores, kind="stable")[0])
            rest_idx = [int(i) for i in np.argsort(-mid_scores, kind="stable") if int(i) != lead_idx]
            order = [lead_idx] + rest_idx
            for pos, idx in enumerate(order):
                lst[idx].scores[f"{self.name}_score"] = float(mid_scores[idx])
                lst[idx].score = float(len(lst) - pos)
            state.candidates[mid] = [lst[i] for i in order]
            touched += 1
        return {"molecules_scored": touched}


@register_stage("timstof_mass_prior")
@dataclass
class TimsTOFMassPriorBlock:
    """timsTOF mass-accuracy calibration (centered at -1.5 ppm, free within +-3 ppm, ramp to 8 ppm)."""
    center_ppm: float = -1.5
    free_ppm: float = 3.0
    full_ppm: float = 8.0
    weight: float = 0.15
    leader_max_ppm: float = 5.0
    name: str = "timstof_mass_prior"
    protect_rank1: bool = False
    session_guard_s: float | None = None

    def _penalty(self, ppm: float) -> float:
        d = abs(ppm - self.center_ppm)
        if d <= self.free_ppm:
            return 0.0
        if d >= self.full_ppm:
            return -1.0
        return -(d - self.free_ppm) / (self.full_ppm - self.free_ppm)

    def run(self, state: PipelineState, env: RuntimeEnv) -> dict[str, Any]:
        scored = 0
        for mid in state.molecule_ids:
            neutral = state.query_meta.get(mid, {}).get("neutral_mass")
            lst = state.candidates.get(mid, [])
            if neutral is None or not math.isfinite(float(neutral)) or len(lst) < 2:
                continue
            neutral_f = float(neutral)
            keys: list[float] = []
            ppms: list[float] = []
            for idx, c in enumerate(lst):
                exact, form = smiles_exact_mass_and_formula(c.smiles)
                if form and not c.formula:
                    c.formula = form
                if exact is None:
                    pen, p = -1.0, 999.0
                else:
                    p = ppm_error(exact, neutral_f)
                    pen = self._penalty(p)
                c.scores["mass_ppm"] = float(p)
                c.scores["mass_pen"] = float(pen)
                ppms.append(abs(p - self.center_ppm))
                keys.append(-math.log(idx + 1) + self.weight * pen)

            # Leader rule: keep rank 1 unless its mass error exceeds leader_max_ppm
            if ppms[0] <= self.leader_max_ppm:
                order = [0] + sorted(range(1, len(lst)), key=lambda i: -keys[i])
            else:
                order = sorted(range(len(lst)), key=lambda i: -keys[i])
            state.candidates[mid] = [lst[i] for i in order]
            scored += 1
        return {"molecules_scored": scored}


@register_stage("formula_consensus")
@dataclass
class FormulaConsensusBlock:
    """Shortlist reranker combining precursor mass fit, top-10 formula consensus, and DB documentation."""
    scale: float = 1.35
    max_challenger_rank: int = 4  # 1-based: only ranks 2..4 may displace rank 1
    name: str = "formula_consensus"
    protect_rank1: bool = False
    session_guard_s: float | None = None

    def run(self, state: PipelineState, env: RuntimeEnv) -> dict[str, Any]:
        scored = 0
        for mid in state.molecule_ids:
            lst = state.candidates.get(mid, [])
            if len(lst) < 2:
                continue
            neutral = state.query_meta.get(mid, {}).get("neutral_mass")
            formulas: Counter[str] = Counter()
            for i, c in enumerate(lst[:10]):
                if not c.formula:
                    _, c.formula = smiles_exact_mass_and_formula(c.smiles)
                if c.formula:
                    formulas[c.formula] += 1.0 / math.sqrt(1.0 + i)
            f_tot = sum(formulas.values()) or 1.0

            keys: list[float] = []
            for i, c in enumerate(lst):
                if not c.formula:
                    _, c.formula = smiles_exact_mass_and_formula(c.smiles)
                fmass = formula_mass(c.formula)
                ppm = abs(ppm_error(fmass, float(neutral))) if (neutral and fmass) else None
                mass_sc = math.exp(-0.5 * (ppm / 5.0) ** 2) if ppm is not None else 0.5
                lsid = float(c.scores.get("lsid", 0.0))
                lpmid = float(c.scores.get("lpmid", 0.0))
                lotus = float(c.scores.get("lotus_refs", 0.0))
                src_bits = int(c.scores.get("src_mask", 0))
                citation = min(1.0, lpmid / 3.0)
                origin = min(1.0, math.log1p(lotus) / 2.0)
                breadth = min(1.0, src_bits.bit_count() / 4.0)
                docs = 0.46 * citation + 0.31 * origin + 0.13 * min(1.0, lsid / 5.0) + 0.10 * breadth
                cons = formulas[c.formula] / f_tot if c.formula else 0.0
                sig = 0.75 * mass_sc + 0.50 * cons + 1.10 * docs
                c.scores["formula_consensus_sig"] = float(sig)
                keys.append(-math.log1p(i) + self.scale * sig)

            order = sorted(range(len(lst)), key=lambda i: -keys[i])
            if order[0] != 0 and (order[0] + 1) > self.max_challenger_rank:
                order.remove(0)
                order.insert(0, 0)
            state.candidates[mid] = [lst[i] for i in order]
            scored += 1
        return {"molecules_scored": scored}


@register_stage("isomer_simulator_fusion")
@dataclass
class IsomerSimulatorFusionBlock:
    """Same-formula structural isomer reranking using forward MS/MS simulators (ICEBERG + GLACIER)."""
    sim_channels: tuple[str, ...] = ("ice_sim", "gl_sim")
    lambdas: tuple[float, ...] = (0.5, 0.5)
    min_covered: int = 2
    name: str = "isomer_simulator_fusion"
    protect_rank1: bool = False
    session_guard_s: float | None = None

    def run(self, state: PipelineState, env: RuntimeEnv) -> dict[str, Any]:
        reranked = 0
        for mid in state.molecule_ids:
            lst = state.candidates.get(mid, [])
            if len(lst) < 2:
                continue
            for c in lst:
                if not c.formula:
                    _, c.formula = smiles_exact_mass_and_formula(c.smiles)

            # Group indices by identical molecular formula so simulator noise never swaps different formulas!
            by_formula: dict[str, list[int]] = {}
            for idx, c in enumerate(lst):
                if c.formula:
                    by_formula.setdefault(c.formula, []).append(idx)

            base_scores = np.array([1.0 / (i + 1) for i in range(len(lst))], dtype=np.float64)
            final_scores = base_scores.copy()
            any_group = False
            for form, idxs in by_formula.items():
                if len(idxs) < self.min_covered:
                    continue
                grp_bonus = np.zeros(len(idxs), dtype=np.float64)
                used_ch = False
                for ch, lam in zip(self.sim_channels, self.lambdas):
                    vals = np.array([lst[i].scores.get(ch, np.nan) for i in idxs], dtype=np.float64)
                    if np.isfinite(vals).sum() >= self.min_covered:
                        grp_bonus += lam * within_list_zscore(vals)
                        used_ch = True
                if used_ch:
                    any_group = True
                    # Permute ONLY within the isomer group slots!
                    grp_keys = base_scores[idxs] + grp_bonus
                    sorted_local = [idxs[j] for j in np.argsort(-grp_keys, kind="stable")]
                    for slot, chosen_idx in zip(sorted(idxs), sorted_local):
                        final_scores[chosen_idx] = base_scores[slot]
            if any_group:
                order = list(np.argsort(-final_scores, kind="stable"))
                state.candidates[mid] = [lst[i] for i in order]
                reranked += 1
        return {"molecules_isomer_reranked": reranked}


@register_stage("tail_restore")
@dataclass
class TailRestoreBlock:
    """Restore pre-virtual-tier recall in ranks > cutoff while keeping top `cutoff` post-VT candidates."""
    snapshot_key: str = "pre_vt"
    cutoff: int = 4
    top_k: int = 25
    name: str = "tail_restore"
    protect_rank1: bool = True
    session_guard_s: float | None = None

    def run(self, state: PipelineState, env: RuntimeEnv) -> dict[str, Any]:
        prior_snap: dict[str, list[CandidateEntry]] = state.artifacts.get(self.snapshot_key, {})
        if not prior_snap:
            return {"restored": 0}
        restored = 0
        for mid in state.molecule_ids:
            cur = state.candidates.get(mid, [])
            old = prior_snap.get(mid, [])
            if not old or len(cur) <= self.cutoff:
                continue
            merged = cur[: self.cutoff] + old + cur[self.cutoff :]
            state.candidates[mid] = merged
            restored += 1
        return {"restored": restored}
