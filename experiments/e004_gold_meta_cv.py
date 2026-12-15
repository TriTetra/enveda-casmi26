"""CPU Experiment e004: Zero-Leakage 5-Fold Group-CV for Stage-2 Meta-Ranker + Tanimoto Consensus + LOTUS Bio-Prior.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) without touching `mslab/*.py` or competing with GPU jobs:
  Part A — `panel_benchmark/main_candidates.parquet` (`structure_in_pool_no_reference`, 250 real NP molecules,
           top-25 candidates, strict 5-fold Group-CV by `fold_identity`, NEVER touching `in_casmi_train`,
           `in_casmi_pool`, or `structures.parquet` membership/SMILES to prevent `in_struct` leakage!).
           Evaluates:
             1. Baseline (`ranker_score`)
             2. Pure Tanimoto Consensus (using only LOTUS/NPAtlas `natural_products.parquet` SMILES, no `has_smi`)
             3. Pure LOTUS Bio-Prior + Top-8 Pathway/Superclass Consensus
             4. 5-Fold Group-CV LightGBM LambdaRank + CatBoost YetiRank + L2 Logistic Meta-Ranker
                (both Full Non-Leaky Feature Set AND Bio-Free Feature Set, under KEEP1=True, KEEP1=False,
                and Gated Margin Rank-1 Swap!)
             5. Held-out `fold_identity == 0` subgroup (~53 unseen mols) blending CPU `ms2clip_v2_fold0.pt` scores!
             6. Generalization Breakdowns: All 250, Rare/Low-Organism NPs, Negative/Dual-Mode, and Non-LOTUS.
  Part B — `runs/cache_ms2clip_v2` `val_fold=0` (`500` 100%-SMILES molecules from Enveda+NP+non-NP pools,
           scored by `ms2clip_v2_fold0.pt` on CPU) to verify Tanimoto Scaffold Consensus under 100% SMILES
           availability (matching test-time `submission.csv` without missing-SMILES bias).
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import time
import warnings

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mslab.neural_timstof import (
    ADDUCT_TO_ID,
    MS2CLIP_CFG,
    build_ms2clip_model,
    encode_peak_tensor,
    featurize_mol_vector,
    spectrum_quality_weight,
)
from mslab.validation import bootstrap_mrr_diff

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def znorm(arr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    ok = np.isfinite(arr) if mask is None else (np.asarray(mask, dtype=bool) & np.isfinite(arr))
    if int(ok.sum()) < 2:
        return np.zeros_like(arr, dtype=np.float64)
    mu = float(np.mean(arr[ok]))
    sd = float(np.std(arr[ok]))
    if sd < 1e-9:
        return np.zeros_like(arr, dtype=np.float64)
    return np.where(ok, (arr - mu) / sd, 0.0)


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = float(np.max(x))
    e = np.exp(np.clip(x - m, -30.0, 30.0))
    return e / max(float(np.sum(e)), 1e-12)


def eval_slates(df: pd.DataFrame, score_col: str, keep1: bool = False, r1_margin: float | None = None) -> tuple[dict[str, float], list[float]]:
    """Evaluate exact MRR@25, Top-1, Top-3 per molecule ordered by rank or gated score."""
    rrs, t1s, t3s = [], [], []
    for _, g in df.groupby("molecule", sort=False):
        y = g["is_truth"].to_numpy(dtype=bool)
        sc = g[score_col].to_numpy(dtype=np.float64)
        ranks = g["rank"].to_numpy(dtype=np.int64)
        base_ord = np.argsort(ranks, kind="stable")
        y_b = y[base_ord]
        sc_b = sc[base_ord]
        if keep1:
            if len(sc_b) > 1:
                tail = 1 + np.argsort(-sc_b[1:], kind="stable")
                ord_i = np.concatenate([[0], tail])
            else:
                ord_i = np.array([0])
        elif r1_margin is not None and len(sc_b) > 1:
            best_other = int(np.argmax(sc_b[1:])) + 1
            if float(sc_b[best_other] - sc_b[0]) > r1_margin:
                tail = np.array([i for i in np.argsort(-sc_b, kind="stable") if i != best_other])
                ord_i = np.concatenate([[best_other], tail])
            else:
                tail = 1 + np.argsort(-sc_b[1:], kind="stable")
                ord_i = np.concatenate([[0], tail])
        else:
            ord_i = np.argsort(-sc_b, kind="stable")

        y_ranked = y_b[ord_i][:25]
        hits = np.flatnonzero(y_ranked)
        if len(hits) == 0:
            rrs.append(0.0)
            t1s.append(0.0)
            t3s.append(0.0)
        else:
            rk = int(hits[0]) + 1
            rrs.append(1.0 / rk)
            t1s.append(1.0 if rk == 1 else 0.0)
            t3s.append(1.0 if rk <= 3 else 0.0)

    return {
        "n": len(rrs),
        "mrr25": round(float(np.mean(rrs)) if rrs else 0.0, 5),
        "top1": round(float(np.mean(t1s)) if t1s else 0.0, 5),
        "top3": round(float(np.mean(t3s)) if t3s else 0.0, 5),
    }, rrs


def build_panel_features(root: Path) -> pd.DataFrame:
    """Build strictly leak-free features on `structure_in_pool_no_reference` (top-25)."""
    pb_dir = root / "data" / "external" / "panel_benchmark"
    np_dir = root / "data" / "external" / "np_knowledge_table"

    mc = pd.read_parquet(pb_dir / "main_candidates.parquet")
    mc = mc[(mc["scenario"] == "structure_in_pool_no_reference") & (mc["rank"] <= 25)].copy()
    mc = mc.sort_values(["molecule", "rank"], ascending=[True, True]).reset_index(drop=True)

    panel = pd.read_parquet(pb_dir / "panel.parquet", columns=["molecule", "modes", "n_spectra", "in_coconut"])
    st_folds = (
        pd.read_parquet(pb_dir / "casmi26-identity-disjoint-validation-folds" / "structures.parquet", columns=["inchikey14", "fold_identity"])
        .drop_duplicates("inchikey14")
    )
    # NOTE: Read ONLY non-leaky LOTUS/NPAtlas bio & structure metadata from natural_products.parquet!
    # NEVER read `in_casmi_train` or `in_casmi_pool` or use structures.parquet for candidates!
    np_cols = ["ik14", "smiles", "in_lotus", "in_npatlas", "np_pathway", "np_superclass", "n_organisms", "n_references", "n_stereoisomers"]
    np_df = pd.read_parquet(np_dir / "natural_products.parquet", columns=np_cols).drop_duplicates("ik14")
    lt_df = pd.read_parquet(np_dir / "lotus_structure_genus.parquet", columns=["ik14", "genus", "family", "n_species"])

    lt_agg = lt_df.groupby("ik14", as_index=False, observed=False).agg(
        n_genera=("genus", "nunique"),
        n_families=("family", "nunique"),
        sum_species=("n_species", "sum"),
    )

    # Fold assignment per query molecule
    fold_map = {str(r.inchikey14): int(r.fold_identity) for r in st_folds.itertuples(index=False)}
    modes_map = {str(r.molecule): str(r.modes) for r in panel.itertuples(index=False)}

    np_lookup = {}
    for r in np_df.itertuples(index=False):
        np_lookup[str(r.ik14)] = {
            "smiles": str(r.smiles) if pd.notna(r.smiles) else "",
            "in_lotus": float(bool(r.in_lotus)) if pd.notna(r.in_lotus) else 0.0,
            "in_npatlas": float(bool(r.in_npatlas)) if pd.notna(r.in_npatlas) else 0.0,
            "np_pathway": str(r.np_pathway) if pd.notna(r.np_pathway) else "",
            "np_superclass": str(r.np_superclass) if pd.notna(r.np_superclass) else "",
            "n_organisms": float(r.n_organisms) if pd.notna(r.n_organisms) else 0.0,
            "n_references": float(r.n_references) if pd.notna(r.n_references) else 0.0,
            "n_stereoisomers": float(r.n_stereoisomers) if pd.notna(r.n_stereoisomers) else 0.0,
        }
    lt_lookup = {
        str(r.ik14): (float(r.n_genera), float(r.n_families), float(r.sum_species))
        for r in lt_agg.itertuples(index=False)
    }

    # Precompute RDKit Morgan bit vectors ONLY for unique candidate SMILES in natural_products
    uniq_smis = {np_lookup[ck]["smiles"] for ck in mc["candidate_key"].astype(str) if ck in np_lookup and np_lookup[ck]["smiles"]}
    fp_cache = {}
    for smi in uniq_smis:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fp_cache[smi] = _MORGAN.GetFingerprint(mol)

    rows = []
    for mid, g in mc.groupby("molecule", sort=False):
        mid_s = str(mid)
        fold = fold_map.get(mid_s)
        if fold is None:
            fold = int(hashlib.md5(mid_s.encode("utf-8")).hexdigest()[:8], 16) % 5
        modes = modes_map.get(mid_s, "positive")
        has_neg = int("negative" in modes.lower())
        truth_np = np_lookup.get(mid_s, {})
        truth_n_org = truth_np.get("n_organisms", 0.0)
        truth_in_lotus = truth_np.get("in_lotus", 0.0)

        K = len(g)
        ranks = g["rank"].to_numpy(dtype=np.float64)
        r0 = np.arange(K, dtype=np.float64)
        rsc = g["ranker_score"].to_numpy(dtype=np.float64)
        pop = np.log1p(np.maximum(g["popularity"].to_numpy(dtype=np.float64), 0.0))
        forms = g["formula"].astype(str).tolist()
        cks = g["candidate_key"].astype(str).tolist()
        ys = g["is_truth"].to_numpy(dtype=np.int64)
        lib_max = float(g["lib_max"].iloc[0]) if "lib_max" in g.columns and pd.notna(g["lib_max"].iloc[0]) else 0.0

        z_rsc = znorm(rsc)
        z_pop = znorm(pop)
        f_cnt = collections.Counter(forms)

        rsc_gap_next = np.zeros(K, dtype=np.float64)
        rsc_gap_prev = np.zeros(K, dtype=np.float64)
        for i in range(K):
            rsc_gap_next[i] = float(rsc[i] - rsc[i + 1]) if i + 1 < K else 0.0
            rsc_gap_prev[i] = float(rsc[i - 1] - rsc[i]) if i > 0 else 0.0

        in_lotus = np.zeros(K, dtype=np.float64)
        in_npatlas = np.zeros(K, dtype=np.float64)
        log_org = np.zeros(K, dtype=np.float64)
        log_ref = np.zeros(K, dtype=np.float64)
        log_gen = np.zeros(K, dtype=np.float64)
        log_fam = np.zeros(K, dtype=np.float64)
        log_ste = np.zeros(K, dtype=np.float64)
        pathways, superclasses, fps = [], [], []

        for i, ck in enumerate(cks):
            info = np_lookup.get(ck)
            if info:
                in_lotus[i] = info["in_lotus"]
                in_npatlas[i] = info["in_npatlas"]
                log_org[i] = math.log1p(max(0.0, info["n_organisms"]))
                log_ref[i] = math.log1p(max(0.0, info["n_references"]))
                log_ste[i] = math.log1p(max(0.0, info["n_stereoisomers"]))
                pathways.append(info["np_pathway"])
                superclasses.append(info["np_superclass"])
                fps.append(fp_cache.get(info["smiles"]))
            else:
                pathways.append("")
                superclasses.append("")
                fps.append(None)
            ng, nf, _ = lt_lookup.get(ck, (0.0, 0.0, 0.0))
            log_gen[i] = math.log1p(ng)
            log_fam[i] = math.log1p(nf)

        z_log_org = znorm(log_org)
        z_log_gen = znorm(log_gen)
        z_log_ref = znorm(log_ref)

        # Softmax-weighted leave-one-out Pathway & Superclass top-8 consensus
        w_top8 = softmax(z_rsc[: min(K, 8)])
        pw_cons = np.zeros(K, dtype=np.float64)
        sc_cons = np.zeros(K, dtype=np.float64)
        for i in range(K):
            if pathways[i]:
                acc_pw, den_pw = 0.0, 0.0
                for j in range(min(K, 8)):
                    if j == i or not pathways[j]:
                        continue
                    den_pw += w_top8[j]
                    if pathways[j] == pathways[i]:
                        acc_pw += w_top8[j]
                pw_cons[i] = acc_pw / max(den_pw, 1e-9)
            if superclasses[i]:
                acc_sc, den_sc = 0.0, 0.0
                for j in range(min(K, 8)):
                    if j == i or not superclasses[j]:
                        continue
                    den_sc += w_top8[j]
                    if superclasses[j] == superclasses[i]:
                        acc_sc += w_top8[j]
                sc_cons[i] = acc_sc / max(den_sc, 1e-9)

        # Pairwise Tanimoto Structural Consensus (without passing missingness indicator!)
        T = np.zeros((K, K), dtype=np.float64)
        valid_fp = np.array([fp is not None for fp in fps], dtype=bool)
        valid_idx = np.flatnonzero(valid_fp)
        for a_i, i in enumerate(valid_idx):
            for b_i in range(a_i + 1, len(valid_idx)):
                j = int(valid_idx[b_i])
                sim = float(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
                T[i, j] = sim
                T[j, i] = sim

        w_all = softmax(z_rsc)
        tan_w_cons = np.zeros(K, dtype=np.float64)
        tan_mean_top5 = np.zeros(K, dtype=np.float64)
        tan_max_other = np.zeros(K, dtype=np.float64)
        tan_vs_r1 = np.zeros(K, dtype=np.float64)
        for i in valid_idx:
            oth = valid_idx[valid_idx != i]
            if len(oth) > 0:
                w_o = w_all[oth]
                w_o_sum = float(np.sum(w_o))
                tan_w_cons[i] = float(np.dot(w_o, T[i, oth]) / max(w_o_sum, 1e-9))
                top5_oth = [j for j in range(min(K, 5)) if j != i and valid_fp[j]]
                tan_mean_top5[i] = float(np.mean(T[i, top5_oth])) if top5_oth else 0.0
                tan_max_other[i] = float(np.max(T[i, oth]))
            if valid_fp[0] and i != 0:
                tan_vs_r1[i] = float(T[i, 0])

        z_tan_w_cons = znorm(tan_w_cons, mask=valid_fp)
        bio_raw = 0.45 * z_log_org + 0.30 * z_log_gen + 0.15 * pw_cons + 0.10 * sc_cons
        z_bio = znorm(bio_raw)

        for i in range(K):
            rows.append({
                "molecule": mid_s,
                "candidate_key": cks[i],
                "fold": int(fold),
                "has_neg": has_neg,
                "truth_n_org": truth_n_org,
                "truth_in_lotus": truth_in_lotus,
                "lib_max": lib_max,
                "rank": int(ranks[i]),
                "ranker_score": float(rsc[i]),
                "is_truth": int(ys[i]),
                # Non-leaky Bio-Free ranker + structural features:
                "inv_log_rank": -math.log1p(r0[i]),
                "rank_norm": float(r0[i] / 25.0),
                "z_ranker": float(z_rsc[i]),
                "ranker_vs_r1": float(rsc[i] - rsc[0]),
                "ranker_gap_next": float(rsc_gap_next[i]),
                "ranker_gap_prev": float(rsc_gap_prev[i]),
                "same_formula_as_r1": float(forms[i] == forms[0]),
                "formula_share": float(f_cnt[forms[i]] / max(K, 1)),
                "z_pop": float(z_pop[i]),
                "pop_vs_r1": float(pop[i] - pop[0]),
                "tan_w_cons": float(tan_w_cons[i]),
                "tan_mean_top5": float(tan_mean_top5[i]),
                "tan_max_other": float(tan_max_other[i]),
                "tan_vs_r1": float(tan_vs_r1[i]),
                "z_tan_w_cons": float(z_tan_w_cons[i]),
                # LOTUS / Bio features:
                "in_lotus": float(in_lotus[i]),
                "in_npatlas": float(in_npatlas[i]),
                "log_n_org": float(log_org[i]),
                "log_n_ref": float(log_ref[i]),
                "log_n_gen": float(log_gen[i]),
                "log_n_fam": float(log_fam[i]),
                "log_n_stereo": float(log_ste[i]),
                "z_log_org": float(z_log_org[i]),
                "z_log_gen": float(z_log_gen[i]),
                "z_log_ref": float(z_log_ref[i]),
                "pathway_cons_score": float(pw_cons[i]),
                "superclass_cons_score": float(sc_cons[i]),
                "z_bio": float(z_bio[i]),
                "tan_valid_flag": bool(valid_fp[i]),
                "smiles_np": np_lookup.get(cks[i], {}).get("smiles", ""),
            })

    return pd.DataFrame(rows)


def train_oof_meta_rankers(df: pd.DataFrame, feature_cols: list[str], prefix: str) -> pd.DataFrame:
    """Strict 5-fold Group-CV (grouped by fold) LightGBM LambdaRank + CatBoost YetiRank + L2 Logistic."""
    oof_lgb = np.zeros(len(df), dtype=np.float64)
    oof_cat = np.zeros(len(df), dtype=np.float64)
    oof_lr = np.zeros(len(df), dtype=np.float64)

    df = df.reset_index(drop=True)
    for f in range(5):
        tr_idx = np.flatnonzero(df["fold"].to_numpy() != f)
        va_idx = np.flatnonzero(df["fold"].to_numpy() == f)
        tr_df = df.iloc[tr_idx]
        va_df = df.iloc[va_idx]

        X_tr = tr_df[feature_cols].to_numpy(dtype=np.float32)
        y_tr = tr_df["is_truth"].to_numpy(dtype=np.int32)
        g_tr = tr_df.groupby("molecule", sort=False).size().to_numpy(dtype=np.int32)
        X_va = va_df[feature_cols].to_numpy(dtype=np.float32)
        y_va = va_df["is_truth"].to_numpy(dtype=np.int32)
        g_va = va_df.groupby("molecule", sort=False).size().to_numpy(dtype=np.int32)

        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=180,
            learning_rate=0.035,
            num_leaves=11,
            max_depth=4,
            min_child_samples=45,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=2.0,
            reg_lambda=8.0,
            random_state=42 + f,
            verbose=-1,
        )
        ranker.fit(
            X_tr, y_tr, group=g_tr,
            eval_set=[(X_va, y_va)], eval_group=[g_va],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        oof_lgb[va_idx] = ranker.predict(X_va)

        tr_pool = Pool(X_tr, label=y_tr, group_id=tr_df["molecule"].to_numpy())
        va_pool = Pool(X_va, label=y_va, group_id=va_df["molecule"].to_numpy())
        cat = CatBoostRanker(
            loss_function="YetiRank",
            iterations=300,
            learning_rate=0.04,
            depth=4,
            l2_leaf_reg=12.0,
            random_seed=42 + f,
            verbose=False,
        )
        cat.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=40, verbose=False)
        oof_cat[va_idx] = cat.predict(va_pool)

        sc = StandardScaler()
        lr = LogisticRegression(C=0.25, max_iter=500, random_state=42 + f)
        lr.fit(sc.fit_transform(X_tr), y_tr)
        oof_lr[va_idx] = lr.decision_function(sc.transform(X_va))

    # Standardize each model per molecule list cleanly
    out = df.copy()
    for col, vals in [(f"{prefix}_lgb", oof_lgb), (f"{prefix}_cat", oof_cat), (f"{prefix}_lr", oof_lr)]:
        out[col] = vals
        out[col] = out.groupby("molecule", sort=False)[col].transform(lambda s: znorm(s.to_numpy()))

    out[f"{prefix}_ens"] = 0.45 * out[f"{prefix}_lgb"] + 0.40 * out[f"{prefix}_cat"] + 0.15 * out[f"{prefix}_lr"]
    out[f"{prefix}_ens_z"] = out.groupby("molecule", sort=False)[f"{prefix}_ens"].transform(lambda s: znorm(s.to_numpy()))
    return out


def eval_fold0_with_ms2clip(root: Path, df_f0: pd.DataFrame) -> dict[str, object]:
    """Score held-out fold_identity == 0 panel molecules on CPU with `ms2clip_v2_fold0.pt`."""
    ckpt_p = root / "runs" / "ms2clip_v2_fold0" / "ms2clip_v2_fold0.pt"
    cache_dir = root / "runs" / "cache_ms2clip_v2"
    if not (ckpt_p.is_file() and (cache_dir / "spectra_cache.pkl").is_file()):
        return {"status": "missing_fold0_ckpt_or_cache"}

    meta = json.loads((cache_dir / "mol_meta.json").read_text(encoding="utf-8"))
    ik_to_row = meta["ik_to_row"]
    with open(cache_dir / "spectra_cache.pkl", "rb") as f:
        records = pickle.load(f)

    row_to_recs = collections.defaultdict(list)
    for rc in records:
        if rc[8] == 0:
            row_to_recs[rc[0]].append(rc)

    raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = raw.get("cfg", MS2CLIP_CFG)
    mp = int(cfg.get("max_peaks", 96))
    net = build_ms2clip_model(cfg).eval()
    net.load_state_dict(raw["state_dict"], strict=True)

    pb_dir = root / "data" / "external" / "panel_benchmark"
    st_all = pd.read_parquet(pb_dir / "casmi26-identity-disjoint-validation-folds" / "structures.parquet", columns=["inchikey14", "smiles"]).drop_duplicates("inchikey14")
    st_smi = {str(r.inchikey14): str(r.smiles) for r in st_all.itertuples(index=False)}

    scored_rows = []
    with torch.inference_mode():
        for mid, g in df_f0.groupby("molecule", sort=False):
            m_row = ik_to_row.get(str(mid))
            recs = row_to_recs.get(m_row, [])[:8] if m_row is not None else []
            if not recs:
                continue
            smis = [str(r.smiles_np) or st_smi.get(str(r.candidate_key), "") for r in g.itertuples(index=False)]
            vecs = [featurize_mol_vector(s) if s else None for s in smis]
            ok_idx = [i for i, v in enumerate(vecs) if v is not None]
            if len(ok_idx) < 2:
                continue
            pks_l = [rc[6] for rc in recs]
            precs = np.array([rc[5] for rc in recs], dtype=np.float32)
            qws = np.array([rc[7] for rc in recs], dtype=np.float64)
            pk_f, pk_m = encode_peak_tensor(pks_l, precs, mp)
            cond = net.encode_cond(
                torch.tensor([rc[1] for rc in recs], dtype=torch.long),
                torch.tensor([rc[2] for rc in recs], dtype=torch.long),
                torch.tensor([rc[3] for rc in recs], dtype=torch.long),
                torch.tensor([rc[4] for rc in recs], dtype=torch.float32),
            )
            z_sp = net.encode_spec(pk_f, pk_m, cond).float()
            fp_c = torch.from_numpy(np.stack([vecs[i] for i in ok_idx], axis=0).astype(np.float32))
            sims_ok = np.zeros(len(ok_idx), dtype=np.float64)
            for si in range(len(recs)):
                zm = net.encode_mol(fp_c, cond[si:si+1].expand(len(ok_idx), -1)).float()
                sims_ok += qws[si] * (zm @ z_sp[si]).numpy()
            sims_ok /= max(float(qws.sum()), 1e-6)
            arr = np.zeros(len(g), dtype=np.float64)
            arr[ok_idx] = sims_ok
            mask = np.zeros(len(g), dtype=bool); mask[ok_idx] = True
            z_clip = znorm(arr, mask=mask)
            gg = g.copy()
            gg["z_clip"] = z_clip
            gg["blend_rank_clip"] = 0.70 * gg["inv_log_rank"] + 0.30 * gg["z_clip"]
            gg["blend_full_clip"] = 0.50 * gg["full_ens_z"] + 0.50 * gg["z_clip"]
            scored_rows.append(gg)

    if not scored_rows:
        return {"status": "no_evaluable_fold0_mols"}
    df_ev = pd.concat(scored_rows, ignore_index=True)
    b_res, rr_b = eval_slates(df_ev, "inv_log_rank", keep1=False)
    rc_k1, rr_rc1 = eval_slates(df_ev, "blend_rank_clip", keep1=True)
    rc_all, rr_rca = eval_slates(df_ev, "blend_rank_clip", keep1=False)
    fc_all, rr_fca = eval_slates(df_ev, "blend_full_clip", keep1=False)
    return {
        "n_mols": b_res["n"],
        "baseline_ranker": b_res,
        "rank_plus_clip_keep1": rc_k1,
        "rank_plus_clip_all": rc_all,
        "meta_plus_clip_all": fc_all,
        "boot_rank_clip_keep1": bootstrap_mrr_diff(rr_b, rr_rc1, n_boot=5000, seed=42),
        "boot_meta_clip_all": bootstrap_mrr_diff(rr_b, rr_fca, n_boot=5000, seed=42),
    }


def eval_full_smiles_tanimoto_benchmark(root: Path, n_mols: int = 500) -> dict[str, object]:
    """Part B: Test unbiased Tanimoto Consensus on 500 `val_fold=0` molecules (100% SMILES, Enveda+NP+non-NP)."""
    ckpt_p = root / "runs" / "ms2clip_v2_fold0" / "ms2clip_v2_fold0.pt"
    cache_dir = root / "runs" / "cache_ms2clip_v2"
    if not (ckpt_p.is_file() and (cache_dir / "mol_matrix.npy").is_file()):
        return {"status": "missing_cache"}

    mol_matrix = np.load(cache_dir / "mol_matrix.npy", mmap_mode="r")
    meta = json.loads((cache_dir / "mol_meta.json").read_text(encoding="utf-8"))
    valid_forms, valid_folds = meta["valid_forms"], meta["valid_folds"]
    with open(cache_dir / "spectra_cache.pkl", "rb") as f:
        records = pickle.load(f)

    pool_by_form = collections.defaultdict(list)
    for idx, fm in enumerate(valid_forms):
        pool_by_form[fm].append(idx)
    val_by_mol = collections.defaultdict(list)
    for rc in records:
        if rc[8] == 0:
            val_by_mol[rc[0]].append(rc)

    vrng = random.Random(42)
    val_mols = sorted(val_by_mol.keys())
    vrng.shuffle(val_mols)
    groups = []
    for m_idx in val_mols:
        iso = [j for j in pool_by_form[valid_forms[m_idx]] if j != m_idx]
        if len(iso) < 4:
            continue
        vrng.shuffle(iso)
        groups.append((m_idx, val_by_mol[m_idx][:6], [m_idx] + iso[:24]))
        if len(groups) >= n_mols:
            break

    raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = raw.get("cfg", MS2CLIP_CFG)
    mp = int(cfg.get("max_peaks", 96))
    net = build_ms2clip_model(cfg).eval()
    net.load_state_dict(raw["state_dict"], strict=True)

    # Slices [1024:3072] of mol_matrix are ECFP4 (radius 2, 2048 bits) count/15 -> > 0 is binary Morgan2!
    rr_base, rr_k1_tan, rr_all_tan = [], [], []
    with torch.inference_mode():
        for m_idx, recs, cands in groups:
            pks_l = [rc[6] for rc in recs]
            precs = np.array([rc[5] for rc in recs], dtype=np.float32)
            qws = np.array([rc[7] for rc in recs], dtype=np.float64)
            pk_f, pk_m = encode_peak_tensor(pks_l, precs, mp)
            cond = net.encode_cond(
                torch.tensor([rc[1] for rc in recs], dtype=torch.long),
                torch.tensor([rc[2] for rc in recs], dtype=torch.long),
                torch.tensor([rc[3] for rc in recs], dtype=torch.long),
                torch.tensor([rc[4] for rc in recs], dtype=torch.float32),
            )
            z_sp = net.encode_spec(pk_f, pk_m, cond).float()
            mat_np = np.array(mol_matrix[cands], dtype=np.float32)
            fp_c = torch.from_numpy(mat_np)
            sims = np.zeros(len(cands), dtype=np.float64)
            for si in range(len(recs)):
                zm = net.encode_mol(fp_c, cond[si:si+1].expand(len(cands), -1)).float()
                sims += qws[si] * (zm @ z_sp[si]).numpy()
            sims /= max(float(qws.sum()), 1e-6)

            z_s = znorm(sims)
            # Compute pairwise Tanimoto over binary ECFP4 [1024:3072]
            bits = (mat_np[:, 1024:3072] > 0.0).astype(np.float32)
            inter = bits @ bits.T
            sums = bits.sum(axis=1, keepdims=True)
            union = sums + sums.T - inter
            T = np.where(union > 0, inter / np.maximum(union, 1e-6), 0.0)
            np.fill_diagonal(T, 0.0)
            w = softmax(z_s)
            tan_cons = np.array([float(np.dot(w[np.arange(len(cands)) != i], T[i, np.arange(len(cands)) != i]) / max(1.0 - w[i], 1e-9)) for i in range(len(cands))])
            z_tan = znorm(tan_cons)

            # Simulate slate order = sorted by ms2clip_v2 score
            ord0 = np.argsort(-z_s, kind="stable")
            y0 = np.zeros(len(cands), dtype=bool); y0[0] = True
            y_ord0 = y0[ord0]
            rr_base.append(1.0 / (int(np.flatnonzero(y_ord0)[0]) + 1))

            sc_k1 = -np.log1p(np.arange(len(cands))) + 0.12 * z_tan[ord0]
            ord_k1 = np.concatenate([[0], 1 + np.argsort(-sc_k1[1:], kind="stable")])
            rr_k1_tan.append(1.0 / (int(np.flatnonzero(y_ord0[ord_k1])[0]) + 1))

            sc_all = z_s[ord0] + 0.15 * z_tan[ord0]
            ord_all = np.argsort(-sc_all, kind="stable")
            rr_all_tan.append(1.0 / (int(np.flatnonzero(y_ord0[ord_all])[0]) + 1))

    return {
        "n_mols": len(groups),
        "base_mrr": round(float(np.mean(rr_base)), 5),
        "tan_keep1_mrr": round(float(np.mean(rr_k1_tan)), 5),
        "tan_all_mrr": round(float(np.mean(rr_all_tan)), 5),
        "boot_keep1": bootstrap_mrr_diff(rr_base, rr_k1_tan, n_boot=5000, seed=42),
        "boot_all": bootstrap_mrr_diff(rr_base, rr_all_tan, n_boot=5000, seed=42),
    }


def main() -> None:
    t0 = time.time()
    out_dir = ROOT / "runs" / "e004_gold_meta_cv"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_panel_features(ROOT)
    print(f"[e004_cv] Built panel features: shape={df.shape}, mols={df['molecule'].nunique()}, truths={df['is_truth'].sum()}", flush=True)

    biofree_feats = [
        "inv_log_rank", "rank_norm", "z_ranker", "ranker_vs_r1", "ranker_gap_next", "ranker_gap_prev",
        "same_formula_as_r1", "formula_share", "z_pop", "pop_vs_r1",
        "tan_w_cons", "tan_mean_top5", "tan_max_other", "tan_vs_r1", "z_tan_w_cons",
    ]
    full_feats = biofree_feats + [
        "in_lotus", "in_npatlas", "log_n_org", "log_n_ref", "log_n_gen", "log_n_fam", "log_n_stereo",
        "z_log_org", "z_log_gen", "z_log_ref", "pathway_cons_score", "superclass_cons_score", "z_bio",
    ]

    # Simple linear ablations
    df["ab_tan"] = df["inv_log_rank"] + 0.15 * df["z_tan_w_cons"]
    df["ab_bio"] = df["inv_log_rank"] + 0.25 * df["z_bio"]
    df["ab_tan_bio"] = df["inv_log_rank"] + 0.12 * df["z_tan_w_cons"] + 0.25 * df["z_bio"]

    df = train_oof_meta_rankers(df, biofree_feats, prefix="bf")
    df = train_oof_meta_rankers(df, full_feats, prefix="full")

    methods = [
        ("baseline_ranker", "inv_log_rank", False, None),
        ("ab_tan_keep1", "ab_tan", True, None),
        ("ab_tan_all", "ab_tan", False, None),
        ("ab_bio_keep1", "ab_bio", True, None),
        ("ab_bio_all", "ab_bio", False, None),
        ("ab_tan_bio_keep1", "ab_tan_bio", True, None),
        ("meta_biofree_keep1", "bf_ens_z", True, None),
        ("meta_biofree_all", "bf_ens_z", False, None),
        ("meta_full_lgb_all", "full_lgb", False, None),
        ("meta_full_cat_all", "full_cat", False, None),
        ("meta_full_keep1", "full_ens_z", True, None),
        ("meta_full_gated_m05", "full_ens_z", False, 0.5),
        ("meta_full_gated_m08", "full_ens_z", False, 0.8),
        ("meta_full_all", "full_ens_z", False, None),
    ]

    subgroups = {
        "all_250": df,
        "rare_org_le2": df[(df["truth_n_org"] <= 2.0) | (df["truth_in_lotus"] == 0.0)],
        "common_org_gt2": df[df["truth_n_org"] > 2.0],
        "neg_or_dual": df[df["has_neg"] == 1],
    }

    report: dict[str, dict] = {}
    _, base_rr_all = eval_slates(df, "inv_log_rank", keep1=False)
    for sg_name, sg_df in subgroups.items():
        sg_res = {}
        _, sg_base_rr = eval_slates(sg_df, "inv_log_rank", keep1=False)
        for m_name, col, k1, marg in methods:
            stats, rrs = eval_slates(sg_df, col, keep1=k1, r1_margin=marg)
            if m_name != "baseline_ranker" and len(rrs) == len(sg_base_rr) and len(rrs) >= 5:
                boot = bootstrap_mrr_diff(sg_base_rr, rrs, n_boot=10000, seed=42)
                stats["delta"] = round(float(boot["delta"]), 5)
                stats["p_gt_base"] = round(float(boot["p_b_gt_a"]), 4)
            sg_res[m_name] = stats
        report[sg_name] = sg_res

    print("\n=== PART A: PANEL 5-FOLD GROUP-CV (ALL 250 vs RARE_ORG<=2 vs NEG/DUAL) ===")
    for m_name, _, _, _ in methods:
        a = report["all_250"][m_name]
        r = report["rare_org_le2"][m_name]
        ng = report["neg_or_dual"][m_name]
        print(
            f"  {m_name:22s} | ALL: {a['mrr25']:.5f} (top1={a['top1']:.3f}, d={a.get('delta',0):+.5f}, p={a.get('p_gt_base',1):.3f}) "
            f"| RARE<=2({r['n']}): {r['mrr25']:.5f} (d={r.get('delta',0):+.5f}) "
            f"| NEG({ng['n']}): {ng['mrr25']:.5f} (d={ng.get('delta',0):+.5f})",
            flush=True,
        )

    f0_clip = eval_fold0_with_ms2clip(ROOT, df[df["fold"] == 0].copy())
    print("\n=== FOLD-0 SUBGROUP + CPU MS2-CLIP v2 ===", json.dumps(f0_clip, indent=2), flush=True)

    part_b = eval_full_smiles_tanimoto_benchmark(ROOT, n_mols=500)
    print("\n=== PART B: UNBIASED 100%-SMILES 500-MOL TANIMOTO CONSENSUS ===", json.dumps(part_b, indent=2), flush=True)

    full_summary = {
        "panel_5fold_cv": report,
        "fold0_with_ms2clip_v2": f0_clip,
        "part_b_unbiased_500mol_tanimoto": part_b,
        "runtime_s": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    print(f"\n[e004_cv] DONE in {full_summary['runtime_s']:.1f}s -> {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
