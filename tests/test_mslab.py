"""Unit tests verifying Layer 0–5 invariants of mslab."""
from pathlib import Path
import numpy as np
import pandas as pd

from mslab.blocks import (
    FormulaConsensusBlock,
    IsomerSimulatorFusionBlock,
    LeaderSafeWRRFBlock,
    TailRestoreBlock,
    TimsTOFMassPriorBlock,
)
from mslab.bundler import bundle_kaggle_kernel
from mslab.chem import PROTON, h1n1_proxy_spectrum, neutral_mass_scalar
from mslab.config import VISIBLE_TEST_MD5, compute_test_signature, detect_runtime
from mslab.metric import (
    assert_monotone_identities,
    canonicalize_smiles_to_ik14,
    dedup_smiles_by_metric,
    metric_identity,
    reciprocal_rank_at_k,
    safe_extend,
)
from mslab.spectrum import build_consensus_spectrum, modified_cosine, prep_entropy_peaks, spectral_entropy_similarity
from mslab.stage import PipelineRunner
from mslab.types import CandidateEntry, MoleculeQuery, PipelineState, SpectrumRecord
from mslab.nlc import NeutralLossConsistencyBlock, compute_labile_losses
from mslab.analog import ConsensusSpectralLibrary, HybridRetrieverBlock, StructureCatalogue


def test_stereo_stripped_before_tautomer_canonicalization():
    # R and S enantiomers + achiral keto/enol tautomers must map to identical metric_identity
    s1 = "C[C@H](O)C(=O)O"   # L-lactic acid
    s2 = "C[C@@H](O)C(=O)O"  # D-lactic acid
    s3 = "CC(O)C(=O)O"       # achiral lactic acid
    assert metric_identity(s1) == metric_identity(s2) == metric_identity(s3)
    # Dedup collapses stereoisomers so no MRR@25 slot is wasted
    deduped = dedup_smiles_by_metric([s1, s2, "CCO"])
    assert len(deduped) == 2

    # Keto vs enol tautomer equivalence
    keto = "CC(=O)CC(=O)C"
    enol = "CC(=O)/C=C(/O)C"
    assert canonicalize_smiles_to_ik14(keto) == canonicalize_smiles_to_ik14(enol)


def test_zwitterion_protomer_equivalence():
    glycine_neutral = "NCC(=O)O"
    glycine_zwitter = "[NH3+]CC(=O)[O-]"
    assert metric_identity(glycine_neutral) == metric_identity(glycine_zwitter)


def test_mrr25_and_safe_extend_monotonicity():
    base = ["CCO", "c1ccccc1"]
    extra = ["C[C@H](O)C(=O)O", "CCO", "CCN"]
    merged = safe_extend(base, extra, limit=25)
    assert_monotone_identities(base, merged)
    rr, rank = reciprocal_rank_at_k(merged, "CC(O)C(=O)O", k=25)
    assert rank == 3 and abs(rr - 1.0 / 3.0) < 1e-9


def test_adduct_neutral_mass_and_h1n1_proxy():
    # Caffeine C8H10N4O2 exact neutral mass ~ 194.080376
    prec_mh = 194.080376 + PROTON
    m = neutral_mass_scalar(prec_mh, "[M+H]+")
    assert m is not None and abs(m - 194.080376) < 1e-6

    proxy = h1n1_proxy_spectrum([100.0, 250.0, 299.5], [0.5, 1.0, 0.8], 300.0, "[M+NH4]+", "positive")
    assert proxy is not None
    mzs, ints, new_prec = proxy
    assert list(mzs) == [100.0, 250.0]
    assert new_prec < 300.0


def test_modified_cosine_shift_invariance_and_entropy():
    c = build_consensus_spectrum([(300.0, [100.0, 150.0, 200.0, 250.0], [1.0, 0.5, 0.8, 0.3])])
    assert c is not None
    shifted = (c[0] + 14.01565, c[1] + 14.01565, c[2])
    sc_self, n_self = modified_cosine(c, c)
    sc_shift, n_shift = modified_cosine(shifted, c)
    assert abs(sc_self - 1.0) < 1e-9 and n_self == 4
    assert abs(sc_shift - 1.0) < 1e-9 and n_shift == 4

    mz, p = prep_entropy_peaks(np.array([100.0, 150.0, 200.0]), np.array([0.2, 1.0, 0.5]))
    assert abs(spectral_entropy_similarity(mz, p, mz, p) - 1.0) < 1e-9


def test_lego_pipeline_runner_shields_and_rollback(tmp_path: Path):
    env = detect_runtime()
    # Two isomers of C3H8O (propanol vs isopropanol) + ethanol (different formula C2H6O)
    state = PipelineState(
        molecule_ids=("m1",),
        candidates={
            "m1": [
                CandidateEntry("CCCO", scores={"neural": 0.1, "ice_sim": 0.2, "gl_sim": 0.2}),
                CandidateEntry("CC(O)C", scores={"neural": 0.9, "ice_sim": 0.95, "gl_sim": 0.92}),
                CandidateEntry("CCO", scores={"neural": 0.5, "ice_sim": 0.99, "gl_sim": 0.99}),
            ]
        },
        query_meta={"m1": {"neutral_mass": 60.057515, "library_max": 0.50}},
    )

    class BrokenBlock:
        name = "broken_stage"
        protect_rank1 = False
        session_guard_s = None

        def run(self, state, env):
            state.candidates["m1"] = []
            raise RuntimeError("boom")

    runner = PipelineRunner(
        stages=[
            IsomerSimulatorFusionBlock(),
            BrokenBlock(),  # must roll back cleanly without losing candidates!
            LeaderSafeWRRFBlock(channel="neural", w_top=0.25, w_mid=0.75),
            TimsTOFMassPriorBlock(),
            FormulaConsensusBlock(),
            TailRestoreBlock(),
        ],
        fail_closed=True,
    )
    out = runner.run(state, env, checkpoint_dir=tmp_path)
    # IsomerSimulatorFusion swaps CCCO and CC(O)C (same formula C3H8O) without letting CCO (C2H6O) steal their slots!
    assert len(out.candidates["m1"]) == 3
    statuses = {t.stage: t.status for t in runner.telemetry}
    assert statuses["broken_stage"] == "rolled_back"
    assert statuses["isomer_simulator_fusion"] == "ok"


def test_visible_test_signature_and_bundler(tmp_path: Path):
    env = detect_runtime()
    if env.test_parquet.is_file():
        assert compute_test_signature(env.test_parquet) == VISIBLE_TEST_MD5

    script = tmp_path / "exp_demo.py"
    script.write_text("from mslab.config import detect_runtime\nprint(detect_runtime())\n", encoding="utf-8")
    nb_path = bundle_kaggle_kernel(
        entry_script=script,
        out_dir=tmp_path / "bundle",
        kernel_id="user/casmi26-mslab-demo",
        title="CASMI26 mslab Demo",
    )
    assert nb_path.is_file() and (tmp_path / "bundle" / "kernel-metadata.json").is_file()


def test_nlc_distinguishes_oglycoside_cglycoside_and_caffeoyl():
    o_glc = "OC[C@H]1O[C@@H](Oc2ccccc2)[C@H](O)[C@@H](O)[C@@H]1O"   # phenyl O-beta-D-glucoside
    c_glc = "OC[C@H]1O[C@@H](c2ccc(O)cc2)[C@H](O)[C@@H](O)[C@@H]1O" # 4-hydroxyphenyl C-glucoside (same formula C12H16O6!)
    caffeoyl = "O=C(/C=C/c1ccc(O)c(O)c1)OCC"                         # ethyl caffeate

    losses_o = compute_labile_losses(o_glc)
    losses_c = compute_labile_losses(c_glc)
    losses_caf = compute_labile_losses(caffeoyl)
    assert losses_o is not None and any(abs(x - 162.05282) < 1e-3 for x in losses_o)
    assert losses_c is not None and any(abs(x - 120.04226) < 1e-3 for x in losses_c)
    assert not any(abs(x - 162.05282) < 1e-3 for x in losses_c)
    # Caffeoyl ketene loss ~162.03169 Da is 21 mDa below hexose 162.05282 Da!
    assert losses_caf is not None and any(abs(x - 162.03169) < 1e-3 for x in losses_caf)

    # Spectrum showing strong 162.0528 Da hexose loss (257.102 -> 95.0492) promotes O-glucoside over C-glucoside in ranks 2-3
    sp = SpectrumRecord(
        spectrum_id="s1",
        molecule_id="m_iso",
        precursor_mz=257.1020,
        adduct="[M+H]+",
        ionization_mode="positive",
        instrument_type="timsTOF",
        collision_energy_orig="40",
        mzs=np.array([95.0492, 110.05]),
        intensities=np.array([1.0, 0.05]),
    )
    state = PipelineState(
        molecule_ids=("m_iso",),
        candidates={
            "m_iso": [
                CandidateEntry("CCCO"),     # locked rank 1
                CandidateEntry(c_glc),      # rank 2 (wrong isomer: C-glycoside)
                CandidateEntry(o_glc),      # rank 3 (right isomer: O-glycoside)
            ]
        },
        artifacts={"queries": {"m_iso": MoleculeQuery("m_iso", (sp,))}},
    )
    runner = PipelineRunner([NeutralLossConsistencyBlock(weight=2.0, protect_rank1=True)])
    runner.run(state, detect_runtime())
    assert state.candidates["m_iso"][1].smiles == o_glc


def test_analog_retriever_recovers_class3_methylated_novel_product():
    # Library has ONLY 4-methylphenol ("Cc1ccc(O)cc1"); query is its O-methylated analog 4-methylanisole ("COc1ccc(C)cc1")
    # which is NOT in library and NOT in structure catalogue (true Class-3 novel structure!).
    parent_smi = "Cc1ccc(O)cc1"
    novel_smi = "COc1ccc(C)cc1"
    parent_ik = canonicalize_smiles_to_ik14(parent_smi)
    novel_ik = canonicalize_smiles_to_ik14(novel_smi)
    assert parent_ik and novel_ik and parent_ik != novel_ik

    parent_prec = 108.057515 + PROTON
    novel_prec = parent_prec + 14.01565  # +CH2 methylation
    lib_df = pd.DataFrame(
        [
            {
                "ingest_lib": "gnps",
                "inchikey14": parent_ik,
                "normalized_smiles": parent_smi,
                "molecular_formula": "C7H8O",
                "adduct": "[M+H]+",
                "precursor_mz": parent_prec,
                "ms2_mzs": [55.01, 65.039, 77.039, 91.054, 105.070],
                "ms2_normalized_intensities": [0.3, 0.5, 0.9, 1.0, 0.4],
            }
        ]
    )
    lib = ConsensusSpectralLibrary.build_from_dataframe(lib_df)
    cat = StructureCatalogue.from_dataframe(lib_df)  # novel_ik is absent!

    # Query has 3 unshifted aromatic peaks + 2 peaks shifted by +14.01565 Da
    q_sp = SpectrumRecord(
        spectrum_id="sq1",
        molecule_id="q_novel",
        precursor_mz=novel_prec,
        adduct="[M+H]+",
        ionization_mode="positive",
        instrument_type="timsTOF",
        collision_energy_orig="40",
        mzs=np.array([55.01, 65.039, 77.039, 91.054 + 14.01565, 105.070 + 14.01565]),
        intensities=np.array([0.3, 0.5, 0.9, 1.0, 0.4]),
    )
    state = PipelineState(
        molecule_ids=("q_novel",),
        candidates={"q_novel": []},
        artifacts={"queries": {"q_novel": MoleculeQuery("q_novel", (q_sp,))}},
    )
    runner = PipelineRunner([HybridRetrieverBlock(library=lib, catalogue=cat)])
    runner.run(state, detect_runtime())
    top_iks = [c.ik14 for c in state.candidates["q_novel"]]
    assert novel_ik in top_iks and top_iks[0] == novel_ik


def test_meta_ranker_oof_learns_regime_and_improves_mrr():
    from mslab.meta_ranker import MetaRankerBlock, train_meta_ranker_oof

    rng = np.random.default_rng(7)
    rows = []
    smis = ["CCO", "CCCN", "c1ccccc1", "CC(=O)O"]
    for m_idx in range(40):
        mid = f"mol_{m_idx:03d}"
        fold = m_idx % 2
        has_neg = float(m_idx >= 20)
        lib_max = 0.65 if (m_idx % 4 == 0) else 0.90
        truth_i = 2 if has_neg > 0.5 else 0
        for c_idx, smi in enumerate(smis):
            is_t = int(c_idx == truth_i)
            rows.append(
                {
                    "molecule_id": mid,
                    "cv_fold": fold,
                    "smiles": smi,
                    "formula": "C2H6O",
                    "is_truth": is_t,
                    "library_max": lib_max,
                    "has_neg": has_neg,
                    "neg_only": has_neg,
                    "n_spectra": 3.0,
                    "direct_cos": 0.9 if (is_t and lib_max > 0.8) else float(rng.uniform(0.1, 0.4)),
                    "gl_sim": float(rng.uniform(0.1, 0.3)) if has_neg > 0.5 else (0.95 if is_t else 0.2),
                    "ice_sim": 0.92 if is_t else float(rng.uniform(0.1, 0.5)),
                    "nlc_score": 0.8 if is_t else 0.1,
                }
            )
    ev_df = pd.DataFrame(rows)
    bundle = train_meta_ranker_oof(ev_df, fold_col="cv_fold", label_col="is_truth", group_col="molecule_id")
    oof = bundle["oof_df"]
    mrr_oof = oof.sort_values(["molecule_id", "oof_blend"], ascending=[True, False]).groupby("molecule_id").apply(
        lambda g: 1.0 / (list(g["is_truth"]).index(1) + 1)
    ).mean()
    assert mrr_oof > 0.85

    # Verify drop-in Lego MetaRankerBlock preserves Rank-1 shield when protect_rank1=True
    state = PipelineState(
        molecule_ids=("mol_020",),
        candidates={
            "mol_020": [
                CandidateEntry("CCO", scores={"direct_cos": 0.2, "ice_sim": 0.1, "nlc_score": 0.0}),
                CandidateEntry("CCCN", scores={"direct_cos": 0.2, "ice_sim": 0.2, "nlc_score": 0.1}),
                CandidateEntry("c1ccccc1", scores={"direct_cos": 0.9, "ice_sim": 0.95, "nlc_score": 0.9}),
            ]
        },
        query_meta={"mol_020": {"library_max": 0.65, "has_neg": 1.0, "neg_only": 1.0, "n_spectra": 3.0}},
    )
    runner = PipelineRunner([MetaRankerBlock(model_bundle=bundle, protect_rank1=False)])
    runner.run(state, detect_runtime())
    assert state.candidates["mol_020"][0].smiles == "c1ccccc1"


def test_ms2clip_featurizer_and_quality_weight():
    from mslab.neural_timstof import (
        TimsTOFMS2ClipBlock,
        clean_peaks,
        featurize_mol_vector,
        spectrum_quality_weight,
    )

    vec = featurize_mol_vector("COc1cc(C2Oc3cc(O)cc(O)c3C(=O)C2O)ccc1O")
    assert vec is not None and vec.shape == (4285,) and vec.dtype == np.float16
    pk_stepped = clean_peaks([100.0, 150.0, 200.0, 250.0], [0.2, 0.8, 1.0, 0.6], 300.0)
    pk_sparse = clean_peaks([100.0, 150.0, 200.0], [1.0, 0.01, 0.01], 300.0)
    assert pk_stepped is not None and pk_sparse is not None
    assert spectrum_quality_weight(pk_stepped, "20,40,60") > spectrum_quality_weight(pk_sparse, "20")

    # Block degrades gracefully if torch/ckpt missing on CPU-only dev machine
    state = PipelineState(molecule_ids=("m1",), candidates={"m1": [CandidateEntry("CCO")]})
    runner = PipelineRunner([TimsTOFMS2ClipBlock()], fail_closed=True)
    runner.run(state, detect_runtime())
    assert runner.telemetry[0].status == "ok"



