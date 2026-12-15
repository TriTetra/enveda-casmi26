"""Layer 0: Typed domain objects for spectra, molecule queries, and multi-channel candidate state."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SpectrumRecord:
    spectrum_id: str
    molecule_id: str
    precursor_mz: float
    adduct: str
    ionization_mode: str
    instrument_type: str
    collision_energy_orig: str
    mzs: np.ndarray
    intensities: np.ndarray


@dataclass(frozen=True)
class MoleculeQuery:
    molecule_id: str
    spectra: tuple[SpectrumRecord, ...]
    neutral_mass_median: float | None = None

    @property
    def adducts(self) -> frozenset[str]:
        return frozenset(s.adduct for s in self.spectra if s.adduct)

    @property
    def n_spectra(self) -> int:
        return len(self.spectra)


@dataclass
class CandidateEntry:
    """Single candidate structure for a query molecule with preserved multi-channel evidence."""
    smiles: str
    ik14: str = ""
    formula: str = ""
    score: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)
    sources: set[str] = field(default_factory=set)

    def copy(self) -> CandidateEntry:
        return CandidateEntry(
            smiles=self.smiles,
            ik14=self.ik14,
            formula=self.formula,
            score=self.score,
            scores=dict(self.scores),
            sources=set(self.sources),
        )


@dataclass
class PipelineState:
    """Mutable state passed cleanly from Lego block to Lego block (with O(1) snapshot/restore)."""
    molecule_ids: tuple[str, ...]
    candidates: dict[str, list[CandidateEntry]]
    query_meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)

    def snapshot_lists(self) -> dict[str, list[CandidateEntry]]:
        return {mid: [c.copy() for c in lst] for mid, lst in self.candidates.items()}

    def restore_lists(self, snap: dict[str, list[CandidateEntry]]) -> None:
        self.candidates = {mid: [c.copy() for c in lst] for mid, lst in snap.items()}

    def to_submission_df(self, top_k: int = 25, fallback_smiles: str = "CCO") -> pd.DataFrame:
        rows = []
        for mid in self.molecule_ids:
            lst = self.candidates.get(mid, [])
            smis = [c.smiles for c in lst[:top_k] if c.smiles]
            rows.append((mid, ";".join(smis) if smis else fallback_smiles))
        return pd.DataFrame(rows, columns=["molecule_id", "smiles"])

    @classmethod
    def from_submission_df(cls, df: pd.DataFrame) -> PipelineState:
        assert list(df.columns) == ["molecule_id", "smiles"], f"Unexpected columns: {list(df.columns)}"
        mids = tuple(df["molecule_id"].astype(str).tolist())
        cands: dict[str, list[CandidateEntry]] = {}
        for mid, raw in zip(mids, df["smiles"].astype(str)):
            parts = [s.strip() for s in raw.split(";") if s.strip()]
            cands[mid] = [
                CandidateEntry(smiles=s, score=1.0 / (i + 1), scores={"init_rr": 1.0 / (i + 1)})
                for i, s in enumerate(parts)
            ]
        return cls(molecule_ids=mids, candidates=cands)

    def to_evidence_df(self) -> pd.DataFrame:
        """Flatten all candidates and preserved channel scores for unified GBDT/neural meta-ranking."""
        rows = []
        for mid in self.molecule_ids:
            for rank, c in enumerate(self.candidates.get(mid, []), start=1):
                row: dict[str, Any] = {
                    "molecule_id": mid,
                    "rank": rank,
                    "smiles": c.smiles,
                    "ik14": c.ik14,
                    "formula": c.formula,
                    "score": c.score,
                    "n_sources": len(c.sources),
                }
                row.update(c.scores)
                rows.append(row)
        return pd.DataFrame(rows)
