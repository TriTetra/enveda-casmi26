"""e002: 1,000-Molecule Identity-Disjoint & Tautomer-Disjoint `fold_identity == 0` timsTOF Benchmark.

Stratifies 1,000 Enveda timsTOF molecules from `fold_identity == 0` matching test.parquet's exact
ionization mix (69.0% pos-only, 24.2% pos+neg, 6.8% neg-only), trains/builds the reference
ConsensusSpectralLibrary strictly from `fold_identity in {1, 2, 3, 4}` (0 NIST, 0 tautomer twins),
attaches `np_knowledge_table` + `pubchemlite_annotations` documentation priors to `StructureCatalogue`,
and evaluates:
  - Baseline Retriever
  - + Full 40+ Biotransform Analog Engine
  - + TimsTOF Mass Prior + NLC + Formula Consensus
  - + Pillar P1 5-fold OOF MetaRankerBlock
Across slices: Overall, Pos-Only, Pos+Neg, Neg-Only, Same-Formula Hard Isomers, Class 2 vs Class 3.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from mslab.analog import ConsensusSpectralLibrary, HybridRetrieverBlock, StructureCatalogue
from mslab.blocks import FormulaConsensusBlock, TimsTOFMassPriorBlock
from mslab.chem import filter_nist_clean, formula_mass, neutral_mass_scalar
from mslab.config import detect_runtime
from mslab.meta_ranker import train_meta_ranker_oof
from mslab.metric import evaluate_predictions, reciprocal_rank_at_k
from mslab.nlc import NeutralLossConsistencyBlock
from mslab.stage import PipelineRunner
from mslab.types import MoleculeQuery, PipelineState, SpectrumRecord
from mslab.validation import bootstrap_mrr_diff, build_fold_stratified_holdout

ADDUCTS: tuple[str, ...] = (
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+CH2O2-H]-", "[M+NH4]+",
    "[M-H2O+H]+", "[M+H-H2O]+", "[M+K]+", "[M+Cl]-",
)


def load_or_build_e002_cache(env, cache_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, ConsensusSpectralLibrary, pd.DataFrame]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    f0_path = cache_dir / "enveda_fold0.parquet"
    st_path = cache_dir / "struct_meta.parquet"
    cons_path = cache_dir / "lib_folds1to4.pkl"
    nk_path = cache_dir / "knowledge_docs.parquet"

    if f0_path.is_file() and st_path.is_file() and cons_path.is_file() and nk_path.is_file():
        t0 = time.time()
        f0_df = pd.read_parquet(f0_path)
        st_df = pd.read_parquet(st_path)
        nk_df = pd.read_parquet(nk_path)
        with open(cons_path, "rb") as f:
            lib = pickle.load(f)
        print(f"[e002] Loaded cached fold0/lib artifacts in {time.time() - t0:.1f}s", flush=True)
        return f0_df, st_df, lib, nk_df

    t0 = time.time()
    print("[e002] Building leak-free fold_identity==0 query pool & folds1-4 spectral library...", flush=True)
    folds_tbl = pq.read_table(
        env.root_dir / "data" / "external" / "panel_benchmark" / "casmi26-identity-disjoint-validation-folds" / "spectra_folds.parquet",
        columns=["row", "fold_identity", "inchikey14"],
    )
    row_arr = folds_tbl["row"].to_numpy()
    fold_arr = folds_tbl["fold_identity"].to_numpy()
    ik_check = folds_tbl["inchikey14"].to_pandas()

    cols = [
        "ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula",
        "ionization_mode", "instrument_type", "adduct", "precursor_mz",
        "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "collision_energy_orig",
    ]
    tbl = pq.read_table(env.train_parquet, columns=cols)
    df = tbl.to_pandas()
    assert len(df) == len(fold_arr) and bool((row_arr == np.arange(len(df))).all()), "spectra_folds row index mismatch"
    assert bool((df["inchikey14"].astype(str).values == ik_check.astype(str).values).all()), "inchikey14 fold alignment mismatch"
    df["fold_identity"] = fold_arr
    df = filter_nist_clean(df)

    # Fold-0 Enveda timsTOF queries
    is_enveda = df["ingest_lib"].astype(str).isin(["enveda-180", "enveda-np-examples"])
    f0_df = df.loc[(df["fold_identity"] == 0) & is_enveda].reset_index(drop=True)
    f0_df.to_parquet(f0_path, index=False)

    # Reference library strictly from fold_identity != 0 (keep <=4 scans per ik14,adduct)
    non_f0 = df.loc[df["fold_identity"] != 0]
    non_f0_obs = non_f0.groupby("inchikey14").size().to_dict()
    non_f0_bio = set(
        non_f0.loc[
            non_f0["ingest_lib"].astype(str).str.contains("enveda|gnps|lotus|riken|massbank", case=False, regex=True),
            "inchikey14",
        ].astype(str)
    )
    lib_df = non_f0.loc[non_f0["adduct"].isin(ADDUCTS)].copy()
    del df, non_f0

    # Knowledge documentation priors (external LOTUS/NPAtlas/PubChemLite only; 0 fold0 leakage)
    nk_np = pd.read_parquet(
        env.root_dir / "data" / "external" / "np_knowledge_table" / "natural_products.parquet",
        columns=["ik14", "n_organisms", "n_references", "in_lotus", "in_npatlas"],
    ).drop_duplicates("ik14")
    pcl = pd.read_parquet(
        env.root_dir / "data" / "external" / "panel_benchmark" / "pubchemlite_annotations.parquet",
        columns=["ik14", "lsid", "lpmid", "src_mask", "lotus_refs"],
    ).drop_duplicates("ik14")
    nk_df = nk_np.merge(pcl, on="ik14", how="outer").fillna(0.0)
    nk_df.to_parquet(nk_path, index=False)
    nk_bio_set = set(nk_np.loc[nk_np["in_lotus"].fillna(False) | nk_np["in_npatlas"].fillna(False), "ik14"].astype(str))

    # Structure catalogue using ONLY non-fold0 observations + external NP databases
    st_raw = pd.read_parquet(
        env.root_dir / "data" / "external" / "panel_benchmark" / "casmi26-identity-disjoint-validation-folds" / "structures.parquet",
        columns=["inchikey14", "smiles", "formula", "mono_mass", "fold_identity"],
    ).rename(columns={"smiles": "normalized_smiles", "formula": "molecular_formula"})
    st_raw["n_obs"] = st_raw["inchikey14"].astype(str).map(lambda k: float(non_f0_obs.get(k, 0)))
    st_raw["is_bio"] = st_raw["inchikey14"].astype(str).map(lambda k: float((k in non_f0_bio) or (k in nk_bio_set)))
    st_raw.to_parquet(st_path, index=False)

    lib_df = lib_df.groupby(["inchikey14", "adduct"], sort=False).head(4).reset_index(drop=True)
    lib = ConsensusSpectralLibrary.build_from_dataframe(lib_df, adducts=ADDUCTS, max_scans_per_pair=4)
    with open(cons_path, "wb") as f:
        pickle.dump(lib, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[e002] Cache ready in {time.time() - t0:.1f}s (f0_rows={len(f0_df)}, lib_spectra={len(lib.spectra)})", flush=True)
    return f0_df, st_raw, lib, nk_df


def build_catalogue_fast(st_df: pd.DataFrame, excluded_ik14: frozenset[str]) -> StructureCatalogue:
    work = st_df.loc[~st_df["inchikey14"].astype(str).isin(excluded_ik14)].copy()
    masses = work["mono_mass"].to_numpy(dtype=np.float64)
    ok = np.isfinite(masses) & (masses > 0.0)
    work = work.loc[ok].sort_values("mono_mass", kind="stable").reset_index(drop=True)
    prior = 0.5 * work["is_bio"].to_numpy(dtype=np.float64) + 0.15 * np.log1p(work["n_obs"].to_numpy(dtype=np.float64))
    return StructureCatalogue(
        masses=work["mono_mass"].to_numpy(dtype=np.float64),
        ik14s=work["inchikey14"].astype(str).tolist(),
        smiles=work["normalized_smiles"].astype(str).tolist(),
        formulas=work["molecular_formula"].astype(str).tolist(),
        prior_scores=prior,
    )


def filter_library(base_lib: ConsensusSpectralLibrary, excluded_ik14: frozenset[str]) -> ConsensusSpectralLibrary:
    if not excluded_ik14:
        return base_lib
    by_prec, by_iks = {}, {}
    for ad, iks in base_lib.by_adduct_iks.items():
        precs = base_lib.by_adduct_precs[ad]
        keep = [i for i, ik in enumerate(iks) if ik not in excluded_ik14]
        by_prec[ad] = precs[keep]
        by_iks[ad] = [iks[i] for i in keep]
    spectra = {k: v for k, v in base_lib.spectra.items() if k[0] not in excluded_ik14}
    return ConsensusSpectralLibrary(
        by_adduct_precs=by_prec,
        by_adduct_iks=by_iks,
        spectra=spectra,
        ik_to_smiles=base_lib.ik_to_smiles,
        ik_to_formula=base_lib.ik_to_formula,
    )


def to_queries(query_df: pd.DataFrame) -> tuple[tuple[str, ...], dict[str, MoleculeQuery], dict[str, dict[str, float]]]:
    mids = tuple(sorted(query_df["molecule_id"].astype(str).unique().tolist()))
    queries: dict[str, MoleculeQuery] = {}
    qmeta: dict[str, dict[str, float]] = {}
    for mid, g in query_df.groupby("molecule_id", sort=False):
        specs, neutrals, modes = [], [], set()
        for r in g.itertuples(index=False):
            nm = neutral_mass_scalar(float(r.precursor_mz), str(r.adduct))
            if nm is not None:
                neutrals.append(nm)
            m_str = str(r.ionization_mode).lower()
            modes.add(m_str)
            specs.append(
                SpectrumRecord(
                    spectrum_id=str(r.spectrum_id),
                    molecule_id=str(mid),
                    precursor_mz=float(r.precursor_mz),
                    adduct=str(r.adduct),
                    ionization_mode=str(r.ionization_mode),
                    instrument_type=str(r.instrument_type),
                    collision_energy_orig=str(getattr(r, "collision_energy_orig", "")),
                    mzs=np.asarray(r.ms2_mzs, dtype=np.float64),
                    intensities=np.asarray(r.ms2_normalized_intensities, dtype=np.float64),
                )
            )
        has_neg = float("negative" in modes)
        neg_only = float(modes == {"negative"})
        qmeta[str(mid)] = {"has_neg": has_neg, "neg_only": neg_only, "n_spectra": float(len(specs))}
        queries[str(mid)] = MoleculeQuery(
            molecule_id=str(mid),
            spectra=tuple(specs),
            neutral_mass_median=float(np.median(neutrals)) if neutrals else None,
        )
    return mids, queries, qmeta


def slice_metrics(sub_df: pd.DataFrame, truth_eval: dict[str, str], qmeta: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    slices = {
        "overall": list(truth_eval.keys()),
        "pos_only": [m for m in truth_eval if qmeta[m]["has_neg"] < 0.5],
        "pos_and_neg": [m for m in truth_eval if qmeta[m]["has_neg"] > 0.5 and qmeta[m]["neg_only"] < 0.5],
        "neg_only": [m for m in truth_eval if qmeta[m]["neg_only"] > 0.5],
    }
    out = {}
    for sname, s_mids in slices.items():
        if not s_mids:
            continue
        t_sub = {m: truth_eval[m] for m in s_mids}
        out[sname] = evaluate_predictions(sub_df[sub_df["molecule_id"].isin(t_sub)], t_sub, k=25)
    return out


class _AttachNKStage:
    name = "attach_nk_docs"
    protect_rank1 = True
    session_guard_s = None

    def __init__(self, nk_map: dict) -> None:
        self.nk_map = nk_map

    def run(self, state: PipelineState, env) -> dict:
        hits = 0
        for mid in state.molecule_ids:
            for c in state.candidates.get(mid, []):
                d = self.nk_map.get(c.ik14)
                if d:
                    c.scores.update(d)
                    hits += 1
        return {"docs_attached": hits}


def eval_cohort(mode: str, f0_df: pd.DataFrame, st_df: pd.DataFrame, base_lib: ConsensusSpectralLibrary, nk_map: dict, env) -> dict:
    split = build_fold_stratified_holdout(f0_df, st_df, n_queries=1000, cohort_mode=mode, seed=42)
    mids, queries, qmeta = to_queries(split.query_df)
    lib = filter_library(base_lib, split.excluded_lib_ik14)
    cat = build_catalogue_fast(st_df, excluded_ik14=split.excluded_pool_ik14)
    attach_nk = _AttachNKStage(nk_map)

    configs = [
        ("01_retriever_only", [HybridRetrieverBlock(library=lib, catalogue=cat, top_k=60, enable_analog_vote=False, enable_analog_generation=False)]),
        ("02_plus_analog", [HybridRetrieverBlock(library=lib, catalogue=cat, top_k=60, enable_analog_vote=True, enable_analog_generation=True)]),
        ("03_plus_mass_nlc_fc", [
            HybridRetrieverBlock(library=lib, catalogue=cat, top_k=60, enable_analog_vote=True, enable_analog_generation=True),
            attach_nk,
            TimsTOFMassPriorBlock(),
            NeutralLossConsistencyBlock(weight=1.0, protect_rank1=True),
            FormulaConsensusBlock(scale=0.75),
        ]),
    ]

    truth_eval = split.truth_smiles
    results, rr_vectors = {}, {}
    last_state = None
    for tag, stages in configs:
        state = PipelineState(molecule_ids=mids, candidates={m: [] for m in mids}, query_meta={m: dict(qmeta[m]) for m in mids}, artifacts={"queries": queries})
        runner = PipelineRunner(stages=stages, top_k=60, fail_closed=False)
        runner.run(state, env)
        sub = state.to_submission_df(top_k=25)
        sm = slice_metrics(sub, truth_eval, qmeta)
        rr_vec = [reciprocal_rank_at_k(raw.split(";"), truth_eval[m], k=25)[0] for m, raw in zip(sub["molecule_id"], sub["smiles"])]
        rr_vectors[tag] = rr_vec
        results[tag] = sm
        last_state = state
        ov = sm["overall"]
        neg = sm.get("neg_only", {})
        print(f"[{mode:6s} | {tag:20s}] ALL={ov['mrr25']:.4f} (Rec25={ov['recall25']:.3f}) | PosOnly={sm['pos_only']['mrr25']:.4f} | Pos+Neg={sm['pos_and_neg']['mrr25']:.4f} | NegOnly={neg.get('mrr25',0):.4f}", flush=True)

    # Pillar P1 5-fold OOF MetaRankerBlock on preserved multi-channel state
    assert last_state is not None
    ev_df = last_state.to_evidence_df()
    for mid in mids:
        lm = float(last_state.query_meta.get(mid, {}).get("library_max", 0.0))
        qmeta[mid]["library_max"] = lm
    ev_df["library_max"] = ev_df["molecule_id"].map(lambda m: qmeta[m]["library_max"])
    ev_df["has_neg"] = ev_df["molecule_id"].map(lambda m: qmeta[m]["has_neg"])
    ev_df["neg_only"] = ev_df["molecule_id"].map(lambda m: qmeta[m]["neg_only"])
    ev_df["n_spectra"] = ev_df["molecule_id"].map(lambda m: qmeta[m]["n_spectra"])
    from mslab.metric import canonicalize_smiles_to_ik14
    truth_canon = {m: canonicalize_smiles_to_ik14(s) for m, s in truth_eval.items()}
    ev_df["is_truth"] = [
        int(canonicalize_smiles_to_ik14(s) == truth_canon.get(m))
        for m, s in zip(ev_df["molecule_id"], ev_df["smiles"])
    ]
    fold_map = {m: i % 5 for i, m in enumerate(mids)}
    ev_df["cv_fold"] = ev_df["molecule_id"].map(fold_map)

    bundle = train_meta_ranker_oof(ev_df, fold_col="cv_fold", label_col="is_truth", group_col="molecule_id", seed=42)
    oof_df = bundle["oof_df"].sort_values(["molecule_id", "oof_blend"], ascending=[True, False], kind="stable")
    p1_rows = [(m, ";".join(g["smiles"].head(25).tolist())) for m, g in oof_df.groupby("molecule_id", sort=False)]
    p1_sub = pd.DataFrame(p1_rows, columns=["molecule_id", "smiles"])
    sm_p1 = slice_metrics(p1_sub, truth_eval, qmeta)
    rr_p1 = [reciprocal_rank_at_k(raw.split(";"), truth_eval[m], k=25)[0] for m, raw in zip(p1_sub["molecule_id"], p1_sub["smiles"])]
    results["04_pillar_p1_meta_oof"] = sm_p1
    results["boot_p1_vs_03"] = bootstrap_mrr_diff(rr_vectors["03_plus_mass_nlc_fc"], rr_p1)
    results["boot_analog_vs_base"] = bootstrap_mrr_diff(rr_vectors["01_retriever_only"], rr_vectors["02_plus_analog"])
    ov = sm_p1["overall"]
    print(f"[{mode:6s} | 04_pillar_p1_meta_oof] ALL={ov['mrr25']:.4f} (Rec25={ov['recall25']:.3f}) | PosOnly={sm_p1['pos_only']['mrr25']:.4f} | Pos+Neg={sm_p1['pos_and_neg']['mrr25']:.4f} | NegOnly={sm_p1['neg_only']['mrr25']:.4f} | p={results['boot_p1_vs_03']['p_b_gt_a']:.3f}", flush=True)
    return results


def main() -> None:
    env = detect_runtime()
    out_dir = env.root_dir / "runs" / "e002_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    f0_df, st_df, base_lib, nk_df = load_or_build_e002_cache(env, out_dir / "cache")
    nk_map = {
        str(r.ik14): {
            "lsid": float(r.lsid),
            "lpmid": float(r.lpmid),
            "lotus_refs": float(r.lotus_refs),
            "src_mask": float(r.src_mask),
            "n_organisms": float(r.n_organisms),
            "n_references": float(r.n_references),
        }
        for r in nk_df.itertuples(index=False)
    }
    summary = {}
    for mode in ("class2", "class3"):
        summary[mode] = eval_cohort(mode, f0_df, st_df, base_lib, nk_map, env)
    (out_dir / "e002_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved -> {out_dir / 'e002_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
