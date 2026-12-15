"""Layer 3: Pillar P1 — Lossless Unified Query-Grouped Meta-Ranker (LambdaMART + Binary Ensemble)."""
from __future__ import annotations

from dataclasses import dataclass, field
import pickle
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import pandas as pd

from mslab.chem import smiles_exact_mass_and_formula
from mslab.config import RuntimeEnv
from mslab.stage import register_stage
from mslab.types import PipelineState

DEFAULT_CHANNELS: tuple[str, ...] = (
    "direct_cos",
    "analog_share",
    "analog_total",
    "mass_fit",
    "mass_pen",
    "pool_prior",
    "nlc_score",
    "formula_consensus_sig",
    "ice_sim",
    "gl_sim",
    "ms2clip_all",
    "ms2clip_max",
    "ms2clip_pos",
    "ms2clip_neg",
    "neural",
    "fold0_full",
    "fold0_partial",
    "partial_score",
    "fpnet_score",
    "lsid",
    "lpmid",
    "lotus_refs",
    "src_mask",
    "log_substances",
    "log_pubmed",
    "log_patents",
    "prior_v10",
    "n_organisms",
    "n_references",
    "np_likeness",
    "init_rr",
    "score",
)


def featurize_evidence_df(
    df: pd.DataFrame,
    channels: Sequence[str] | None = None,
    query_meta: dict[str, dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build lossless query-normalized + same-formula isomer features preserving all continuous channels."""
    work = df.copy()
    if "formula" not in work.columns and "smiles" in work.columns:
        work["formula"] = [smiles_exact_mass_and_formula(str(s))[1] for s in work["smiles"]]
    work["formula"] = work["formula"].fillna("").astype(str)

    # Inject query-level metadata if provided
    qmeta = query_meta or {}
    if "library_max" not in work.columns:
        work["library_max"] = [float(qmeta.get(str(m), {}).get("library_max", 0.0)) for m in work["molecule_id"]]
    if "has_neg" not in work.columns:
        work["has_neg"] = [float(qmeta.get(str(m), {}).get("has_neg", 0.0)) for m in work["molecule_id"]]
    if "neg_only" not in work.columns:
        work["neg_only"] = [float(qmeta.get(str(m), {}).get("neg_only", 0.0)) for m in work["molecule_id"]]
    if "n_spectra" not in work.columns:
        work["n_spectra"] = [float(qmeta.get(str(m), {}).get("n_spectra", 1.0)) for m in work["molecule_id"]]

    cand_cols = list(channels) if channels is not None else [c for c in DEFAULT_CHANNELS if c in work.columns]
    # Ensure deterministic column list even if some channels are all-zero
    active_cols: list[str] = []
    feats: dict[str, np.ndarray] = {}

    mol_grp = work.groupby("molecule_id", sort=False)
    cand_cnt = mol_grp["molecule_id"].transform("count").to_numpy(dtype=np.float64)
    feats["cand_count_log"] = np.log1p(cand_cnt)
    feats["library_max"] = pd.to_numeric(work["library_max"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    feats["has_neg"] = pd.to_numeric(work["has_neg"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    feats["neg_only"] = pd.to_numeric(work["neg_only"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    feats["n_spectra_log"] = np.log1p(pd.to_numeric(work["n_spectra"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64))
    feats["is_direct_regime"] = (feats["library_max"] >= 0.825).astype(np.float64)
    feats["is_weak_pos_regime"] = ((feats["library_max"] < 0.825) & (feats["has_neg"] < 0.5)).astype(np.float64)

    iso_cnt = work.groupby(["molecule_id", "formula"], sort=False)["molecule_id"].transform("count").to_numpy(dtype=np.float64)
    feats["same_formula_cnt_log"] = np.log1p(iso_cnt)
    feats["same_formula_share"] = iso_cnt / np.maximum(cand_cnt, 1.0)
    if "n_sources" in work.columns:
        feats["n_sources"] = pd.to_numeric(work["n_sources"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
    if "abs_ppm" not in work.columns and "mass_ppm" in work.columns:
        feats["abs_ppm"] = np.clip(np.abs(pd.to_numeric(work["mass_ppm"], errors="coerce").fillna(99.0).to_numpy(dtype=np.float64)), 0.0, 50.0)
        feats["centered_ppm"] = np.clip(np.abs(pd.to_numeric(work["mass_ppm"], errors="coerce").fillna(99.0).to_numpy(dtype=np.float64) + 1.5), 0.0, 50.0)

    for col in cand_cols:
        if col in work.columns:
            arr = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=np.float64)
        else:
            arr = np.full(len(work), np.nan, dtype=np.float64)
        missing = (~np.isfinite(arr)).astype(np.float64)
        fill_val = np.nanmin(arr) if np.isfinite(arr).any() else 0.0
        clean = np.where(np.isfinite(arr), arr, fill_val)
        s = pd.Series(clean, index=work.index)
        mu = s.groupby(work["molecule_id"], sort=False).transform("mean").to_numpy(dtype=np.float64)
        sd = np.maximum(s.groupby(work["molecule_id"], sort=False).transform("std").fillna(0.0).to_numpy(dtype=np.float64), 1e-6)
        mx = s.groupby(work["molecule_id"], sort=False).transform("max").to_numpy(dtype=np.float64)
        rnk = s.groupby(work["molecule_id"], sort=False).rank(ascending=False, method="min").to_numpy(dtype=np.float64)

        iso_mu = s.groupby([work["molecule_id"], work["formula"]], sort=False).transform("mean").to_numpy(dtype=np.float64)
        iso_sd = np.maximum(s.groupby([work["molecule_id"], work["formula"]], sort=False).transform("std").fillna(0.0).to_numpy(dtype=np.float64), 1e-6)
        iso_mx = s.groupby([work["molecule_id"], work["formula"]], sort=False).transform("max").to_numpy(dtype=np.float64)

        feats[f"{col}__raw"] = clean
        feats[f"{col}__miss"] = missing
        feats[f"{col}__z"] = np.clip((clean - mu) / sd, -5.0, 5.0)
        feats[f"{col}__gap"] = clean - mx
        feats[f"{col}__rr"] = 1.0 / (2.0 + rnk)
        feats[f"{col}__isoz"] = np.clip((clean - iso_mu) / iso_sd, -5.0, 5.0)
        feats[f"{col}__isogap"] = clean - iso_mx
        active_cols.append(col)

    feat_df = pd.DataFrame(feats, index=work.index)
    return feat_df, sorted(feat_df.columns.tolist())


def train_meta_ranker_oof(
    evidence_df: pd.DataFrame,
    fold_col: str = "cv_fold",
    label_col: str = "is_truth",
    group_col: str = "molecule_id",
    channels: Sequence[str] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train leak-free query-grouped LambdaMART + Binary LGBM meta-ranker ensemble with OOF scores."""
    import lightgbm as lgb

    work = evidence_df.sort_values([fold_col, group_col], kind="stable").reset_index(drop=True)
    feat_df, feat_cols = featurize_evidence_df(work, channels=channels)
    X = feat_df[feat_cols].to_numpy(dtype=np.float32)
    y = work[label_col].to_numpy(dtype=np.int32)
    folds = work[fold_col].to_numpy()
    uniq_folds = sorted(np.unique(folds).tolist())

    oof_ranker = np.zeros(len(work), dtype=np.float64)
    oof_clf = np.zeros(len(work), dtype=np.float64)
    models: list[dict[str, Any]] = []

    for vf in uniq_folds:
        tr_idx = np.flatnonzero(folds != vf)
        va_idx = np.flatnonzero(folds == vf)
        tr_groups = work.iloc[tr_idx].groupby(group_col, sort=False).size().to_numpy(dtype=np.int32)
        va_groups = work.iloc[va_idx].groupby(group_col, sort=False).size().to_numpy(dtype=np.int32)

        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=500,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_alpha=1.0,
            reg_lambda=2.0,
            lambdarank_truncation_level=25,
            random_state=seed + int(vf),
            n_jobs=4,
            verbose=-1,
        )
        ranker.fit(
            X[tr_idx],
            y[tr_idx],
            group=tr_groups,
            eval_set=[(X[va_idx], y[va_idx])],
            eval_group=[va_groups],
            eval_at=[1, 5, 25],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        oof_ranker[va_idx] = ranker.predict(X[va_idx])

        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=450,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_alpha=1.0,
            reg_lambda=2.0,
            is_unbalance=True,
            random_state=seed + 100 + int(vf),
            n_jobs=4,
            verbose=-1,
        )
        clf.fit(
            X[tr_idx],
            y[tr_idx],
            eval_set=[(X[va_idx], y[va_idx])],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        oof_clf[va_idx] = clf.predict_proba(X[va_idx])[:, 1]
        models.append({"fold": int(vf), "ranker": ranker, "clf": clf})

    # z-score blend within each molecule so scales of LambdaMART and logit align cleanly
    tmp = work[[group_col]].copy()
    tmp["r"] = oof_ranker
    tmp["p"] = np.log(np.clip(oof_clf, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - oof_clf, 1e-6, 1.0))
    rz = (tmp["r"] - tmp.groupby(group_col)["r"].transform("mean")) / np.maximum(
        tmp.groupby(group_col)["r"].transform("std").fillna(0.0), 1e-6
    )
    pz = (tmp["p"] - tmp.groupby(group_col)["p"].transform("mean")) / np.maximum(
        tmp.groupby(group_col)["p"].transform("std").fillna(0.0), 1e-6
    )
    oof_blend = (0.65 * rz + 0.35 * pz).to_numpy(dtype=np.float64)

    return {
        "feature_cols": feat_cols,
        "channels": list(channels) if channels is not None else [c for c in DEFAULT_CHANNELS if c in work.columns],
        "models": models,
        "oof_df": work.assign(oof_ranker=oof_ranker, oof_clf=oof_clf, oof_blend=oof_blend),
    }


def score_with_meta_bundle(bundle: dict[str, Any], evidence_df: pd.DataFrame, query_meta: dict[str, dict[str, Any]] | None = None) -> np.ndarray:
    """Score candidates using a trained `train_meta_ranker_oof` bundle."""
    feat_df, _ = featurize_evidence_df(evidence_df, channels=bundle["channels"], query_meta=query_meta)
    for col in bundle["feature_cols"]:
        if col not in feat_df.columns:
            feat_df[col] = 0.0
    X = feat_df[bundle["feature_cols"]].to_numpy(dtype=np.float32)

    r_preds = np.mean([m["ranker"].predict(X) for m in bundle["models"]], axis=0)
    c_preds = np.mean([m["clf"].predict_proba(X)[:, 1] for m in bundle["models"]], axis=0)
    tmp = pd.DataFrame({"molecule_id": evidence_df["molecule_id"].values, "r": r_preds, "p": np.log(np.clip(c_preds, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - c_preds, 1e-6, 1.0))})
    rz = (tmp["r"] - tmp.groupby("molecule_id", sort=False)["r"].transform("mean")) / np.maximum(
        tmp.groupby("molecule_id", sort=False)["r"].transform("std").fillna(0.0), 1e-6
    )
    pz = (tmp["p"] - tmp.groupby("molecule_id", sort=False)["p"].transform("mean")) / np.maximum(
        tmp.groupby("molecule_id", sort=False)["p"].transform("std").fillna(0.0), 1e-6
    )
    return (0.65 * rz + 0.35 * pz).to_numpy(dtype=np.float64)


@register_stage("meta_ranker")
@dataclass
class MetaRankerBlock:
    """Drop-in Pillar P1 Lego Stage scoring all preserved channels with a trained Meta-Ranker bundle."""
    model_bundle: dict[str, Any] | None = None
    model_path: str | None = None
    residual_init_weight: float = 0.0
    top_k: int = 25
    name: str = "meta_ranker"
    protect_rank1: bool = False
    session_guard_s: float | None = None
    _loaded: dict[str, Any] | None = field(default=None, init=False, repr=False)

    def _get_bundle(self) -> dict[str, Any] | None:
        if self.model_bundle is not None:
            return self.model_bundle
        if self._loaded is None and self.model_path:
            p = Path(self.model_path)
            if p.is_file():
                with open(p, "rb") as f:
                    self._loaded = pickle.load(f)
        return self._loaded

    def run(self, state: PipelineState, env: RuntimeEnv) -> dict[str, Any]:
        bundle = self._get_bundle()
        if bundle is None:
            return {"status": "no_model_bundle_passthrough", "reranked": 0}
        ev_df = state.to_evidence_df()
        if ev_df.empty:
            return {"reranked": 0}
        scores = score_with_meta_bundle(bundle, ev_df, query_meta=state.query_meta)
        ev_df["meta_score"] = scores

        reranked = 0
        for mid, grp in ev_df.groupby("molecule_id", sort=False):
            lst = state.candidates.get(str(mid), [])
            if len(lst) < 2:
                continue
            sc = grp["meta_score"].to_numpy(dtype=np.float64)
            if self.residual_init_weight > 0.0:
                ranks = np.arange(1, len(lst) + 1, dtype=np.float64)
                sc = sc + self.residual_init_weight / (3.0 + ranks)
            order = np.argsort(-sc, kind="stable")
            for pos, idx in enumerate(order):
                lst[idx].scores["meta_ranker"] = float(sc[idx])
                lst[idx].score = float(len(lst) - pos)
            state.candidates[str(mid)] = [lst[int(i)] for i in order[: self.top_k]]
            reranked += 1
        return {"molecules_reranked": reranked, "n_features": len(bundle["feature_cols"])}
