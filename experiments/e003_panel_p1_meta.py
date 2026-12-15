"""e003: Pillar P1 Benchmark on Leak-Free `panel_benchmark` (`fold0_full` + PubChem + Knowledge + NLC).

Strictly avoids leaky `ab_full` / `main_candidates.ranker_score`; uses identity-disjoint `fold0_full` & `fold0_partial`
scores alongside PubChem signals and `np_knowledge_table` descriptors, evaluated via 5-fold OOF `MetaRankerBlock`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from mslab.config import detect_runtime
from mslab.meta_ranker import train_meta_ranker_oof
from mslab.validation import bootstrap_mrr_diff


def eval_ranked_mrr(df: pd.DataFrame, score_col: str, k: int = 25) -> tuple[dict[str, float], list[float]]:
    ordered = df.sort_values(["molecule", score_col], ascending=[True, False], kind="stable").copy()
    ordered["_rank"] = ordered.groupby("molecule", sort=False).cumcount() + 1
    mols = sorted(df["molecule"].unique().tolist())
    hits = ordered[(ordered["is_truth"] == 1) & (ordered["_rank"] <= k)].groupby("molecule")["_rank"].min().to_dict()
    rr_vec = [1.0 / hits[m] if m in hits else 0.0 for m in mols]
    arr = np.asarray(rr_vec, dtype=np.float64)
    return {
        "n_molecules": float(len(mols)),
        "mrr25": float(arr.mean()),
        "top1": float((arr == 1.0).mean()),
        "top3": float((arr >= 1.0 / 3.0 - 1e-9).mean()),
        "recall25": float((arr > 0.0).mean()),
    }, rr_vec


def main() -> None:
    t0 = time.time()
    env = detect_runtime()
    pb_dir = env.root_dir / "data" / "external" / "panel_benchmark"
    nk_dir = env.root_dir / "data" / "external" / "np_knowledge_table"

    pc = pd.read_parquet(pb_dir / "pubchem_candidates.parquet")
    ps = pd.read_parquet(pb_dir / "pubchem_signals.parquet")
    fp = pd.read_parquet(pb_dir / "panel_fpnet_scores.parquet")
    panel = pd.read_parquet(pb_dir / "panel.parquet")

    df = pc.merge(
        ps[["molecule", "tier_row", "lotus_refs", "lsid", "lpmid", "np", "src_mask", "pop", "np_member", "prior_v10", "same_formula"]],
        on=["molecule", "tier_row"],
        how="left",
    ).merge(
        fp[["molecule", "tier_row", "fold0_full", "fold0_partial"]],
        on=["molecule", "tier_row"],
        how="left",
    )

    # Restrict to molecules where fold0_full exists & keep top 120 candidates per molecule by fold0_full + pool flag
    df = df[df["fold0_full"].notna()].copy()
    df["in_pool_f"] = df["in_pool"].astype(np.float64)
    df["same_formula_f"] = df["same_formula"].astype(np.float64)
    df["np_member_f"] = df["np_member"].astype(np.float64)
    df["src_bits"] = df["src_mask"].fillna(0).astype(int).map(lambda x: x.bit_count()).astype(np.float64)

    # Pre-shortlist top 100 per molecule by fold0_full (preserving truth pool coverage cleanly)
    df = (
        df.sort_values(["molecule", "fold0_full"], ascending=[True, False], kind="stable")
        .groupby("molecule", sort=False)
        .head(100)
        .reset_index(drop=True)
    )

    # Join NP Knowledge Table descriptors on connectivity (ik14)
    nk_np = pd.read_parquet(
        nk_dir / "natural_products.parquet",
        columns=["ik14", "n_organisms", "n_references", "in_lotus", "in_npatlas"],
    ).drop_duplicates("ik14")
    nk_desc = pd.read_parquet(
        nk_dir / "descriptors.parquet",
        columns=["ik14", "np_likeness", "fsp3", "tpsa", "rings", "aromatic_rings"],
    ).drop_duplicates("ik14")
    df = df.merge(nk_np, left_on="connectivity", right_on="ik14", how="left").drop(columns=["ik14"], errors="ignore")
    df = df.merge(nk_desc, left_on="connectivity", right_on="ik14", how="left").drop(columns=["ik14"], errors="ignore")
    for col in ("in_lotus", "in_npatlas"):
        if col in df.columns:
            df[col] = df[col].fillna(False).astype(np.float64)

    # Query context from panel.parquet
    q_info = panel.set_index("molecule")[["n_spectra", "modes", "n_pool_window"]].to_dict("index")
    df["n_spectra"] = df["molecule"].map(lambda m: float(q_info.get(m, {}).get("n_spectra", 1.0)))
    df["has_neg"] = df["molecule"].map(lambda m: float("negative" in str(q_info.get(m, {}).get("modes", "")).lower()))
    df["neg_only"] = df["molecule"].map(lambda m: float(str(q_info.get(m, {}).get("modes", "")).lower().strip() == "negative"))
    df["library_max"] = 0.0  # pure Class-2/de-novo candidate regime (fold0_full only)
    df["molecule_id"] = df["molecule"]
    df["formula"] = np.where(df["same_formula_f"] > 0.5, "TRUTH_FORMULA", "OTHER_FORMULA")
    df["is_truth"] = df["is_truth"].astype(np.int32)

    # Deterministic 5-fold split by molecule
    mols = sorted(df["molecule_id"].unique().tolist())
    fold_map = {m: i % 5 for i, m in enumerate(mols)}
    df["cv_fold"] = df["molecule_id"].map(fold_map)

    # Baseline 1: Raw fold0_full
    m_fpnet, rr_fpnet = eval_ranked_mrr(df, "fold0_full")
    # Baseline 2: Standard Pool + Prior_v10 heuristic blend (within-molecule z)
    fp_z = (df["fold0_full"] - df.groupby("molecule")["fold0_full"].transform("mean")) / np.maximum(
        df.groupby("molecule")["fold0_full"].transform("std").fillna(0.0), 1e-6
    )
    pr_z = (df["prior_v10"].fillna(0) - df.groupby("molecule")["prior_v10"].transform("mean").fillna(0)) / np.maximum(
        df.groupby("molecule")["prior_v10"].transform("std").fillna(0.0), 1e-6
    )
    df["heur_fp_prior"] = fp_z + 0.35 * pr_z + 0.6 * df["in_pool_f"] + 0.5 * df["same_formula_f"]
    m_heur, rr_heur = eval_ranked_mrr(df, "heur_fp_prior")

    # Pillar P1: Leak-free 5-fold OOF Meta-Ranker (NO ab_full, NO in_casmi_train, NO main_candidates)
    channels = (
        "fold0_full", "fold0_partial", "in_pool_f", "same_formula_f", "np_member_f",
        "prior_v10", "lotus_refs", "lsid", "lpmid", "src_bits", "pop",
        "log_substances", "log_pubmed", "log_patents",
        "n_organisms", "n_references", "in_lotus", "in_npatlas", "np_likeness", "fsp3", "tpsa",
    )
    bundle = train_meta_ranker_oof(
        df, fold_col="cv_fold", label_col="is_truth", group_col="molecule_id", channels=channels, seed=42
    )
    oof_df = bundle["oof_df"]
    m_p1, rr_p1 = eval_ranked_mrr(oof_df, "oof_blend")
    boot_vs_fp = bootstrap_mrr_diff(rr_fpnet, rr_p1)
    boot_vs_heur = bootstrap_mrr_diff(rr_heur, rr_p1)

    imp = pd.Series(
        np.mean([m["ranker"].feature_importances_ for m in bundle["models"]], axis=0),
        index=bundle["feature_cols"],
    ).sort_values(ascending=False)
    print(f"[e003 | fold0_full raw   ] {m_fpnet}")
    print(f"[e003 | heuristic blend  ] {m_heur}")
    print(f"[e003 | Pillar P1 OOF    ] {m_p1}")
    print(f"[e003 | P1 vs heur boot  ] {boot_vs_heur}")
    print("[e003 | Top-12 features  ]", imp.head(12).round(1).to_dict())

    out_dir = env.root_dir / "runs" / "e003_panel_p1"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_rows": int(len(df)),
        "fold0_full": m_fpnet,
        "heuristic_blend": m_heur,
        "pillar_p1_oof": m_p1,
        "boot_p1_vs_fold0_full": boot_vs_fp,
        "boot_p1_vs_heuristic": boot_vs_heur,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
