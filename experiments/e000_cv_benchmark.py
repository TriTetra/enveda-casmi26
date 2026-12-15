"""e000: Ultra-Fast & Leak-Free Class-1 / Class-2 / Class-3 Multi-Cohort CV Benchmark using `mslab`.

Pre-aggregates `(ik14, adduct)` consensus spectra once into `runs/e000_cv/cache/consensus_lib.pkl`
so all future CV runs across Class 1/2/3 finish in ~10 seconds total!
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from mslab.analog import (
    BIOTRANSFORMS,
    ConsensusSpectralLibrary,
    HybridRetrieverBlock,
    StructureCatalogue,
)
from mslab.blocks import FormulaConsensusBlock, TimsTOFMassPriorBlock
from mslab.chem import filter_nist_clean, neutral_mass_scalar
from mslab.config import detect_runtime
from mslab.metric import evaluate_predictions, reciprocal_rank_at_k
from mslab.nlc import NeutralLossConsistencyBlock
from mslab.stage import PipelineRunner
from mslab.types import MoleculeQuery, PipelineState, SpectrumRecord
from mslab.validation import bootstrap_mrr_diff, build_enveda_np_holdout


def load_or_build_consensus_cache(
    train_parquet: Path,
    cache_dir: Path,
    adducts: tuple[str, ...] = ("[M+H]+", "[M-H]-", "[M+Na]+", "[M+CH2O2-H]-", "[M+NH4]+"),
) -> tuple[pd.DataFrame, pd.DataFrame, ConsensusSpectralLibrary]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    np_path = cache_dir / "np_queries.parquet"
    st_path = cache_dir / "struct_dedup.parquet"
    lib_path = cache_dir / "relevant_lib.parquet"
    cons_path = cache_dir / "consensus_lib.pkl"

    if np_path.is_file() and st_path.is_file() and cons_path.is_file():
        t0 = time.time()
        np_df = pd.read_parquet(np_path)
        st_df = pd.read_parquet(st_path)
        with open(cons_path, "rb") as f:
            base_lib = pickle.load(f)
        print(f"[e000] Loaded cached CV artifacts in {time.time() - t0:.1f}s", flush=True)
        return np_df, st_df, base_lib

    t0 = time.time()
    if not (np_path.is_file() and st_path.is_file() and lib_path.is_file()):
        raise RuntimeError("Run missing raw cache; unexpected state")

    np_df = pd.read_parquet(np_path)
    st_df = pd.read_parquet(st_path)
    print("[e000] Building consensus spectral library once (keeping <=4 scans per ik14,adduct)...", flush=True)
    # Read relevant_lib.parquet without keeping unnecessary rows
    lib_df = pd.read_parquet(lib_path)
    # Pre-limit to 4 scans per (ik14, adduct) vectorized in pandas before consensus math
    lib_df = lib_df.groupby(["inchikey14", "adduct"], sort=False).head(4).reset_index(drop=True)
    print(f"[e000] Deduplicated lib rows: {len(lib_df)} ({time.time() - t0:.1f}s)", flush=True)
    base_lib = ConsensusSpectralLibrary.build_from_dataframe(lib_df, adducts=adducts, max_scans_per_pair=4)
    with open(cons_path, "wb") as f:
        pickle.dump(base_lib, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[e000] Consensus library ready: {len(base_lib.spectra)} spectra in {time.time() - t0:.1f}s", flush=True)
    return np_df, st_df, base_lib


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


def build_catalogue_fast(st_df: pd.DataFrame, excluded_ik14: frozenset[str]) -> StructureCatalogue:
    from mslab.chem import formula_mass

    work = st_df.loc[~st_df["inchikey14"].astype(str).isin(excluded_ik14)].copy()
    masses = np.array([formula_mass(str(f)) or 0.0 for f in work["molecular_formula"]], dtype=np.float64)
    ok = np.isfinite(masses) & (masses > 0.0)
    work = work.loc[ok].copy()
    work["neutral_mass"] = masses[ok]
    work = work.sort_values("neutral_mass", kind="stable").reset_index(drop=True)
    prior = 0.5 * work["is_bio"].to_numpy(dtype=np.float64) + 0.15 * np.log1p(work["n_obs"].to_numpy(dtype=np.float64))
    return StructureCatalogue(
        masses=work["neutral_mass"].to_numpy(dtype=np.float64),
        ik14s=work["inchikey14"].astype(str).tolist(),
        smiles=work["normalized_smiles"].astype(str).tolist(),
        formulas=work["molecular_formula"].astype(str).tolist(),
        prior_scores=prior,
    )


def to_queries(query_df: pd.DataFrame) -> tuple[tuple[str, ...], dict[str, MoleculeQuery]]:
    mids = tuple(sorted(query_df["molecule_id"].astype(str).unique().tolist()))
    queries: dict[str, MoleculeQuery] = {}
    for mid, g in query_df.groupby("molecule_id", sort=False):
        specs, neutrals = [], []
        for r in g.itertuples(index=False):
            nm = neutral_mass_scalar(float(r.precursor_mz), str(r.adduct))
            if nm is not None:
                neutrals.append(nm)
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
        queries[str(mid)] = MoleculeQuery(
            molecule_id=str(mid),
            spectra=tuple(specs),
            neutral_mass_median=float(np.median(neutrals)) if neutrals else None,
        )
    return mids, queries


def eval_cohort(mode: str, np_df: pd.DataFrame, st_df: pd.DataFrame, base_lib: ConsensusSpectralLibrary, env) -> dict:
    split = build_enveda_np_holdout(np_df, n_queries=250, cohort_mode=mode, seed=42)
    mids, queries = to_queries(split.query_df)

    lib = filter_library(base_lib, split.excluded_lib_ik14)
    cat = build_catalogue_fast(st_df, excluded_ik14=split.excluded_pool_ik14)

    configs = [
        ("01_retriever_only", [HybridRetrieverBlock(library=lib, catalogue=cat, enable_analog_vote=False, enable_analog_generation=False)]),
        ("02_plus_analog", [HybridRetrieverBlock(library=lib, catalogue=cat, enable_analog_vote=True, enable_analog_generation=True)]),
        ("03_plus_mass_nlc_fc", [
            HybridRetrieverBlock(library=lib, catalogue=cat, enable_analog_vote=True, enable_analog_generation=True),
            TimsTOFMassPriorBlock(),
            NeutralLossConsistencyBlock(weight=1.0, protect_rank1=True),
            FormulaConsensusBlock(scale=0.5),
        ]),
    ]

    truth_eval = split.truth_smiles if len(split.truth_smiles) == len(split.truth_ik14) else split.truth_ik14
    results, rr_vectors = {}, {}
    for tag, stages in configs:
        state = PipelineState(molecule_ids=mids, candidates={m: [] for m in mids}, artifacts={"queries": queries})
        runner = PipelineRunner(stages=stages, top_k=25, fail_closed=False)
        runner.run(state, env)
        sub = state.to_submission_df(top_k=25)
        metrics = evaluate_predictions(sub, truth_eval, k=25)
        rr_vec = [reciprocal_rank_at_k(raw.split(";"), truth_eval[m], k=25)[0] for m, raw in zip(sub["molecule_id"], sub["smiles"])]
        rr_vectors[tag] = rr_vec
        results[tag] = {**metrics, "telemetry": [{k: v for k, v in t.__dict__.items() if k != "error"} for t in runner.telemetry]}
        print(f"[{mode:6s} | {tag:20s}] MRR@25={metrics['mrr25']:.4f}  Top1={metrics['top1']:.3f}  Top3={metrics['top3']:.3f}  Recall@25={metrics['recall25']:.3f}", flush=True)

    results["boot_analog_vs_base"] = bootstrap_mrr_diff(rr_vectors["01_retriever_only"], rr_vectors["02_plus_analog"])
    results["boot_priors_vs_analog"] = bootstrap_mrr_diff(rr_vectors["02_plus_analog"], rr_vectors["03_plus_mass_nlc_fc"])
    return results


def main() -> None:
    env = detect_runtime()
    out_dir = env.root_dir / "runs" / "e000_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    np_df, st_df, base_lib = load_or_build_consensus_cache(env.train_parquet, out_dir / "cache")

    summary = {}
    for mode in ("class1", "class2", "class3"):
        summary[mode] = eval_cohort(mode, np_df, st_df, base_lib, env)

    (out_dir / "cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved -> {out_dir / 'cv_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
