"""Layer 3: Consensus Spectral Library Index, Biotransformations, Direct & Analog Retrieval Lego Blocks."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence
import numpy as np
import pandas as pd
from rdkit import Chem

from mslab.analog_gen import generate_analogs_for_delta
from mslab.chem import ATOM_MASSES, filter_nist_clean, neutral_mass_scalar, ppm_error
from mslab.config import RuntimeEnv
from mslab.metric import canonicalize_smiles_to_ik14, fast_ik14_from_smiles
from mslab.spectrum import build_consensus_spectrum, modified_cosine
from mslab.stage import register_stage
from mslab.types import CandidateEntry, MoleculeQuery, PipelineState

_C, _H, _O, _S = ATOM_MASSES["C"], ATOM_MASSES["H"], ATOM_MASSES["O"], ATOM_MASSES["S"]

# Common natural-product 1-step biotransformations: (name, exact_delta_mass_Da)
BIOTRANSFORMS: tuple[tuple[str, float], ...] = (
    ("dehydrogenation_-H2", -2 * _H),
    ("hydrogenation_+H2", +2 * _H),
    ("dehydration_-H2O", -(2 * _H + _O)),
    ("hydration_+H2O", +(2 * _H + _O)),
    ("demethylation_-CH2", -(_C + 2 * _H)),
    ("methylation_+CH2", +(_C + 2 * _H)),
    ("dehydroxylation_-O", -_O),
    ("hydroxylation_+O", +_O),
    ("demethoxylation_-CH2O", -(_C + 2 * _H + _O)),
    ("methoxylation_+CH2O", +(_C + 2 * _H + _O)),
    ("deacetylation_-C2H2O", -(2 * _C + 2 * _H + _O)),
    ("acetylation_+C2H2O", +(2 * _C + 2 * _H + _O)),
    ("prenylation_+C5H8", +(5 * _C + 8 * _H)),
    ("sulfation_+SO3", +(_S + 3 * _O)),
    ("malonylation_+C3H2O3", +(3 * _C + 2 * _H + 3 * _O)),
    ("pentosylation_+C5H8O4", +(5 * _C + 8 * _H + 4 * _O)),
    ("coumaroylation_+C9H6O2", +(9 * _C + 6 * _H + 2 * _O)),
    ("deoxyhexosylation_+C6H10O4", +(6 * _C + 10 * _H + 4 * _O)),
    ("galloylation_+C7H4O4", +(7 * _C + 4 * _H + 4 * _O)),
    ("caffeoylation_+C9H6O3", +(9 * _C + 6 * _H + 3 * _O)),
    ("hexosylation_+C6H10O5", +(6 * _C + 10 * _H + 5 * _O)),
    ("glucuronidation_+C6H8O6", +(6 * _C + 8 * _H + 6 * _O)),
    ("feruloylation_+C10H8O3", +(10 * _C + 8 * _H + 3 * _O)),
)

TRANSFORM_DELTAS = np.array([d for _, d in BIOTRANSFORMS], dtype=np.float64)


def match_biotransform(delta_mz: float, tol_da: float) -> list[str]:
    diffs = np.abs(TRANSFORM_DELTAS - delta_mz)
    return [BIOTRANSFORMS[int(i)][0] for i in np.flatnonzero(diffs <= tol_da)]


def generate_simple_site_analogs(smiles: str, transform_name: str, max_products: int = 32) -> list[str]:
    """Lightweight RDKit site-enumeration for ubiquitous natural-product edits (+CH2 on OH/NH, +O on ArH, +Ac)."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return []
    out: list[str] = []
    seen: set[str] = set()

    def _emit(rw: Chem.RWMol) -> None:
        try:
            Chem.SanitizeMol(rw)
            s = Chem.MolToSmiles(rw, canonical=True)
            ik = canonicalize_smiles_to_ik14(s)
            if ik and ik not in seen:
                seen.add(ik)
                out.append(s)
        except Exception:
            pass

    if transform_name == "methylation_+CH2":
        # O-methylation or N-methylation on heteroatoms carrying >=1 H
        for atom in mol.GetAtoms():
            if atom.GetSymbol() in ("O", "N") and atom.GetTotalNumHs() >= 1 and atom.GetFormalCharge() == 0:
                rw = Chem.RWMol(mol)
                c_idx = rw.AddAtom(Chem.Atom("C"))
                rw.AddBond(atom.GetIdx(), c_idx, Chem.BondType.SINGLE)
                _emit(rw)
                if len(out) >= max_products:
                    break
    elif transform_name == "hydroxylation_+O":
        # Aromatic C-H hydroxylation
        for atom in mol.GetAtoms():
            if atom.GetSymbol() == "C" and atom.GetIsAromatic() and atom.GetTotalNumHs() >= 1:
                rw = Chem.RWMol(mol)
                o_idx = rw.AddAtom(Chem.Atom("O"))
                rw.AddBond(atom.GetIdx(), o_idx, Chem.BondType.SINGLE)
                _emit(rw)
                if len(out) >= max_products:
                    break
    elif transform_name == "demethylation_-CH2":
        # Cleave terminal methyl on O-CH3 or N-CH3
        for atom in mol.GetAtoms():
            if atom.GetSymbol() == "C" and atom.GetDegree() == 1 and atom.GetTotalNumHs() == 3:
                nb = atom.GetNeighbors()[0]
                if nb.GetSymbol() in ("O", "N"):
                    rw = Chem.RWMol(mol)
                    rw.RemoveAtom(atom.GetIdx())
                    _emit(rw)
                    if len(out) >= max_products:
                        break
    return out


@dataclass
class StructureCatalogue:
    """Sorted neutral-mass structure index for fast O(log N) mass-window candidate retrieval."""
    masses: np.ndarray
    ik14s: list[str]
    smiles: list[str]
    formulas: list[str]
    prior_scores: np.ndarray

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        excluded_ik14: frozenset[str] = frozenset(),
    ) -> StructureCatalogue:
        df = filter_nist_clean(df)
        work = df.loc[~df["inchikey14"].astype(str).isin(excluded_ik14)].copy()
        # Count spectral / library breadth as an empirical prior when external PubChem prior is absent
        counts = work.groupby("inchikey14").size().rename("n_obs")
        np_libs = {"enveda-np-examples", "pluskal_ms2", "riken", "gnps", "msdial", "mona"}
        work["is_bio"] = work["ingest_lib"].astype(str).isin(np_libs).astype(int)
        dedup = (
            work.groupby("inchikey14", as_index=False)
            .agg(
                smiles=("normalized_smiles", "first"),
                formula=("molecular_formula", "first"),
                is_bio=("is_bio", "max"),
            )
            .merge(counts, on="inchikey14", how="left")
        )
        from mslab.chem import formula_mass, smiles_exact_mass_and_formula

        masses = []
        valid_mask = []
        for smi, form in zip(dedup["smiles"], dedup["formula"]):
            m = formula_mass(str(form)) if form else None
            if m is None:
                m, _ = smiles_exact_mass_and_formula(str(smi))
            valid_mask.append(m is not None and math.isfinite(m) and m > 0)
            masses.append(float(m) if m is not None else 0.0)

        dedup["neutral_mass"] = masses
        dedup = dedup.loc[valid_mask].sort_values("neutral_mass", kind="stable").reset_index(drop=True)
        prior = 0.5 * dedup["is_bio"].to_numpy(dtype=np.float64) + 0.15 * np.log1p(dedup["n_obs"].to_numpy(dtype=np.float64))
        return cls(
            masses=dedup["neutral_mass"].to_numpy(dtype=np.float64),
            ik14s=dedup["inchikey14"].astype(str).tolist(),
            smiles=dedup["smiles"].astype(str).tolist(),
            formulas=dedup["formula"].astype(str).tolist(),
            prior_scores=prior,
        )

    def query_mass_window(self, neutral_mass: float, ppm_tol: float = 10.0) -> list[tuple[str, str, str, float, float]]:
        """Return `(ik14, smiles, formula, exact_mass, prior)` within `+-ppm_tol`."""
        tol = max(0.003, neutral_mass * ppm_tol * 1e-6)
        lo = int(np.searchsorted(self.masses, neutral_mass - tol, side="left"))
        hi = int(np.searchsorted(self.masses, neutral_mass + tol, side="right"))
        return [
            (self.ik14s[i], self.smiles[i], self.formulas[i], float(self.masses[i]), float(self.prior_scores[i]))
            for i in range(lo, hi)
        ]


class ConsensusSpectralLibrary:
    """Adduct-bucketed consensus MS/MS library with O(log N) precursor lookup & strict holdout exclusion."""

    def __init__(
        self,
        by_adduct_precs: dict[str, np.ndarray],
        by_adduct_iks: dict[str, list[str]],
        spectra: dict[tuple[str, str], tuple[float, np.ndarray, np.ndarray]],
        ik_to_smiles: dict[str, str],
        ik_to_formula: dict[str, str],
    ) -> None:
        self.by_adduct_precs = by_adduct_precs
        self.by_adduct_iks = by_adduct_iks
        self.spectra = spectra
        self.ik_to_smiles = ik_to_smiles
        self.ik_to_formula = ik_to_formula

    @classmethod
    def build_from_dataframe(
        cls,
        df: pd.DataFrame,
        excluded_ik14: frozenset[str] = frozenset(),
        adducts: tuple[str, ...] = ("[M+H]+", "[M-H]-", "[M+Na]+", "[M+CH2O2-H]-", "[M+NH4]+"),
        max_scans_per_pair: int = 4,
    ) -> ConsensusSpectralLibrary:
        df = filter_nist_clean(df)
        sub = df.loc[
            df["adduct"].isin(adducts) & (~df["inchikey14"].astype(str).isin(excluded_ik14))
        ]
        scans: dict[tuple[str, str], list[tuple[float, np.ndarray, np.ndarray]]] = {}
        ik_to_smi: dict[str, str] = {}
        ik_to_form: dict[str, str] = {}

        for r in sub.itertuples(index=False):
            ik = str(r.inchikey14)
            ad = str(r.adduct)
            key = (ik, ad)
            lst = scans.setdefault(key, [])
            if len(lst) < max_scans_per_pair:
                lst.append((float(r.precursor_mz), r.ms2_mzs, r.ms2_normalized_intensities))
                ik_to_smi.setdefault(ik, str(r.normalized_smiles))
                if hasattr(r, "molecular_formula") and r.molecular_formula:
                    ik_to_form.setdefault(ik, str(r.molecular_formula))

        cons_map: dict[tuple[str, str], tuple[float, np.ndarray, np.ndarray]] = {}
        ad_items: dict[str, list[tuple[float, str]]] = {a: [] for a in adducts}
        for (ik, ad), raw_scans in scans.items():
            c = build_consensus_spectrum(raw_scans)
            if c is not None:
                cons_map[(ik, ad)] = c
                ad_items[ad].append((c[0], ik))

        by_prec: dict[str, np.ndarray] = {}
        by_iks: dict[str, list[str]] = {}
        for ad, pairs in ad_items.items():
            pairs.sort(key=lambda t: t[0])
            by_prec[ad] = np.array([p for p, _ in pairs], dtype=np.float64)
            by_iks[ad] = [ik for _, ik in pairs]
        return cls(by_prec, by_iks, cons_map, ik_to_smi, ik_to_form)


@register_stage("hybrid_library_pool_analog_retriever")
@dataclass
class HybridRetrieverBlock:
    """End-to-end modular retriever combining Direct Spectral Match + Structure Mass Pool + Biotransform Analogs."""
    library: ConsensusSpectralLibrary
    catalogue: StructureCatalogue
    ppm_window: float = 10.0
    ppm_fallback: float = 25.0
    min_matched_peaks: int = 4
    min_analog_cos: float = 0.35
    top_neighbours: int = 25
    enable_analog_vote: bool = True
    enable_analog_generation: bool = True
    top_k: int = 25
    name: str = "hybrid_library_pool_analog_retriever"
    protect_rank1: bool = False
    session_guard_s: float | None = None

    def run(self, state: PipelineState, env: RuntimeEnv) -> dict[str, Any]:
        queries: dict[str, MoleculeQuery] = state.artifacts["queries"]
        direct_hits, analog_boosts, generated_added = 0, 0, 0

        for mid in state.molecule_ids:
            q = queries[mid]
            # 1. Build consensus query spectrum per observed adduct & estimate neutral mass
            q_cons: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}
            by_ad: dict[str, list[tuple[float, np.ndarray, np.ndarray]]] = {}
            neutral_est: list[float] = []
            for sp in q.spectra:
                nm = neutral_mass_scalar(sp.precursor_mz, sp.adduct)
                if nm is not None:
                    neutral_est.append(nm)
                by_ad.setdefault(sp.adduct, []).append((sp.precursor_mz, sp.mzs, sp.intensities))
            for ad, scs in by_ad.items():
                c = build_consensus_spectrum(scs)
                if c is not None:
                    q_cons[ad] = c

            neutral_med = float(np.median(neutral_est)) if neutral_est else None
            state.query_meta.setdefault(mid, {})["neutral_mass"] = neutral_med

            cand_map: dict[str, CandidateEntry] = {}

            # 2. Structure Pool mass-window retrieval
            if neutral_med is not None:
                hits = self.catalogue.query_mass_window(neutral_med, ppm_tol=self.ppm_window)
                if not hits:
                    hits = self.catalogue.query_mass_window(neutral_med, ppm_tol=self.ppm_fallback)
                for ik, smi, form, ex_m, prior in hits:
                    p_err = abs(ppm_error(ex_m, neutral_med))
                    mass_fit = math.exp(-0.5 * (p_err / 4.0) ** 2)
                    cand_map[ik] = CandidateEntry(
                        smiles=smi,
                        ik14=ik,
                        formula=form,
                        scores={"pool_prior": prior, "mass_fit": mass_fit, "direct_cos": 0.0, "analog_share": 0.0},
                        sources={"pool"},
                    )

            # 3. Direct Spectral Library matching (same-adduct precursor window)
            lib_max = 0.0
            for ad, qc in q_cons.items():
                precs = self.library.by_adduct_precs.get(ad)
                iks = self.library.by_adduct_iks.get(ad, [])
                if precs is None or len(precs) == 0:
                    continue
                tol = max(0.005, qc[0] * self.ppm_window * 1e-6)
                lo = int(np.searchsorted(precs, qc[0] - tol, side="left"))
                hi = int(np.searchsorted(precs, qc[0] + tol, side="right"))
                for j in range(lo, hi):
                    ik = iks[j]
                    sc, n_pk = modified_cosine(qc, self.library.spectra[(ik, ad)])
                    if n_pk >= self.min_matched_peaks and sc > 0:
                        lib_max = max(lib_max, sc)
                        entry = cand_map.get(ik)
                        if entry is None:
                            entry = CandidateEntry(
                                smiles=self.library.ik_to_smiles[ik],
                                ik14=ik,
                                formula=self.library.ik_to_formula.get(ik, ""),
                                scores={"pool_prior": 0.3, "mass_fit": 0.9, "direct_cos": 0.0, "analog_share": 0.0},
                                sources={"direct_lib"},
                            )
                            cand_map[ik] = entry
                        entry.sources.add("direct_lib")
                        entry.scores["direct_cos"] = max(entry.scores.get("direct_cos", 0.0), float(sc))
            state.query_meta[mid]["library_max"] = lib_max
            if lib_max >= 0.80:
                direct_hits += 1

            # 4. Biotransformation Analog Channel (when no strong direct library match >= 0.85)
            if self.enable_analog_vote and lib_max < 0.85:
                neighbours: list[tuple[float, str, str]] = []  # (mod_cos, neighbour_ik, transform_name)
                for ad, qc in q_cons.items():
                    precs = self.library.by_adduct_precs.get(ad)
                    iks = self.library.by_adduct_iks.get(ad, [])
                    if precs is None or len(precs) == 0:
                        continue
                    tol = max(0.005, qc[0] * 12e-6)
                    for tf_name, tf_mass in BIOTRANSFORMS:
                        target_prec = qc[0] - tf_mass
                        if target_prec <= 50.0:
                            continue
                        lo = int(np.searchsorted(precs, target_prec - tol, side="left"))
                        hi = int(np.searchsorted(precs, target_prec + tol, side="right"))
                        for j in range(lo, hi):
                            nb_ik = iks[j]
                            sc, n_pk = modified_cosine(qc, self.library.spectra[(nb_ik, ad)])
                            if n_pk >= self.min_matched_peaks and sc >= self.min_analog_cos:
                                neighbours.append((float(sc), nb_ik, float(tf_mass)))

                neighbours.sort(reverse=True)
                neighbours = neighbours[: self.top_neighbours]
                if neighbours:
                    # Generate full biotransformation site edits via analog_gen & credit pool + novel products
                    for sc, nb_ik, tf_mass in neighbours:
                        nb_smi = self.library.ik_to_smiles.get(nb_ik, "")
                        prods = generate_analogs_for_delta(nb_smi, tf_mass, tol_da=0.008, max_steps=1, max_products=64) if nb_smi else []
                        if prods:
                            share_inc = sc / len(prods)
                            for prod_smi in prods:
                                pik = fast_ik14_from_smiles(prod_smi)
                                if not pik:
                                    continue
                                if pik in cand_map:
                                    cand_map[pik].scores["analog_share"] = cand_map[pik].scores.get("analog_share", 0.0) + share_inc
                                    cand_map[pik].scores["analog_total"] = cand_map[pik].scores.get("analog_total", 0.0) + sc
                                    cand_map[pik].sources.add("analog_agree")
                                    analog_boosts += 1
                                elif self.enable_analog_generation:
                                    cand_map[pik] = CandidateEntry(
                                        smiles=prod_smi,
                                        ik14=pik,
                                        scores={"pool_prior": 0.1, "mass_fit": 0.95, "direct_cos": 0.0, "analog_share": share_inc, "analog_total": sc},
                                        sources={"analog_novel"},
                                    )
                                    generated_added += 1

            # 5. Composite ranking across preserved channels
            ranked = list(cand_map.values())
            for c in ranked:
                c.score = (
                    4.0 * c.scores.get("direct_cos", 0.0)
                    + 1.5 * c.scores.get("analog_share", 0.0)
                    + 0.6 * c.scores.get("mass_fit", 0.0)
                    + 0.4 * c.scores.get("pool_prior", 0.0)
                )
            ranked.sort(key=lambda c: -c.score)
            state.candidates[mid] = ranked[: self.top_k]

        return {
            "direct_hits_ge_080": direct_hits,
            "analog_pool_agreements": analog_boosts,
            "analog_novel_candidates": generated_added,
        }
