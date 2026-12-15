"""Pillar P3 v2: Train `timsTOF-Native` Pos+Neg Hard-Isomer Contrastive Dual-Encoder (`MS2-CLIP v2`).

Uses `mslab.neural_timstof` directly for 100% training-serving parity (`build_ms2clip_model`,
`featurize_mol_vector`, `clean_peaks`, `encode_peak_tensor`, `spectrum_quality_weight`),
upgrades capacity to `MS2CLIP_V2_CFG` (`d_spec=512, d_emb=512, n_layers=6, n_heads=8`),
adds symmetric peak dropout/jitter augmentation, trains in `bf16` with 16-way hard-isomer
contrastive negatives + SWA, validates on 1,000 Fold-0 Enveda timsTOF slates AND Fold-0
`panel_benchmark`, and saves `fp16` checkpoints (~54 MB).
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import multiprocessing as mp
import os
import pickle
import queue
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mslab.neural_timstof import (
    ADDUCT_TO_ID,
    ADDUCT_VOCAB,
    INSTR_VOCAB,
    build_ms2clip_model,
    clean_peaks,
    encode_peak_tensor,
    featurize_mol_vector,
    instr_id,
    parse_ce,
    spectrum_quality_weight,
)
from mslab.validation import bootstrap_mrr_diff

MS2CLIP_V2_CFG: dict[str, Any] = {
    "max_peaks": 96,
    "fp_dim": 4285,
    "d_spec": 512,
    "d_emb": 512,
    "n_layers": 6,
    "n_heads": 8,
}


def build_or_load_cache(
    train_parquet: Path,
    folds_parquet: Path,
    structs_parquet: Path,
    cache_dir: Path,
    max_peaks: int = 96,
    n_workers: int = 16,
) -> tuple[np.ndarray, list[str], list[str], list[int], dict[str, int], list[tuple]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    mol_mat_p = cache_dir / "mol_matrix.npy"
    mol_meta_p = cache_dir / "mol_meta.json"
    spec_pkl_p = cache_dir / "spectra_cache.pkl"

    if mol_mat_p.is_file() and mol_meta_p.is_file():
        t0 = time.time()
        mol_matrix = np.load(mol_mat_p, mmap_mode="r")
        meta = json.loads(mol_meta_p.read_text(encoding="utf-8"))
        valid_iks = meta["valid_iks"]
        valid_forms = meta["valid_forms"]
        valid_folds = meta["valid_folds"]
        ik_to_row = meta["ik_to_row"]
        print(
            f"[P3v2] Loaded mmap structure cache ({len(mol_matrix):,} mols) in {time.time() - t0:.1f}s",
            flush=True,
        )
    else:
        t0 = time.time()
        print(f"[P3v2] Building structure matrix from {structs_parquet}...", flush=True)
        st = pd.read_parquet(structs_parquet, columns=["inchikey14", "smiles", "formula", "fold_identity"])
        st["ik14"] = st["inchikey14"].astype(str)
        st_unique = st.drop_duplicates("ik14").reset_index(drop=True)
        smis = st_unique["smiles"].astype(str).tolist()

        workers = max(1, min(n_workers, os.cpu_count() or 4))
        with mp.Pool(processes=workers) as pool:
            vecs = pool.map(featurize_mol_vector, smis, chunksize=512)

        ik_to_row = {}
        valid_vecs: list[np.ndarray] = []
        valid_iks = []
        valid_forms = []
        valid_folds = []

        for r, v in zip(st_unique.itertuples(index=False), vecs):
            if v is None:
                continue
            idx = len(valid_vecs)
            ik_to_row[r.ik14] = idx
            valid_vecs.append(v)
            valid_iks.append(r.ik14)
            valid_forms.append(str(r.formula))
            valid_folds.append(int(r.fold_identity))

        arr = np.stack(valid_vecs, axis=0)
        np.save(mol_mat_p, arr)
        del arr, valid_vecs, st, st_unique, vecs
        gc.collect()
        mol_meta_p.write_text(
            json.dumps(
                {
                    "valid_iks": valid_iks,
                    "valid_forms": valid_forms,
                    "valid_folds": valid_folds,
                    "ik_to_row": ik_to_row,
                }
            ),
            encoding="utf-8",
        )
        mol_matrix = np.load(mol_mat_p, mmap_mode="r")
        print(f"[P3v2] Featurized {len(mol_matrix):,} structures in {time.time() - t0:.1f}s", flush=True)

    if spec_pkl_p.is_file():
        t1 = time.time()
        with open(spec_pkl_p, "rb") as f:
            records = pickle.load(f)
        print(f"[P3v2] Loaded cached spectra ({len(records):,}) in {time.time() - t1:.1f}s", flush=True)
        return mol_matrix, valid_iks, valid_forms, valid_folds, ik_to_row, records

    t1 = time.time()
    print(f"[P3v2] Streaming & cleaning spectra row-group by row-group from {train_parquet}...", flush=True)
    f_arr = pq.read_table(folds_parquet, columns=["fold_identity"])["fold_identity"].to_numpy()
    cols = [
        "ingest_lib",
        "inchikey14",
        "ionization_mode",
        "instrument_type",
        "adduct",
        "precursor_mz",
        "collision_energy_ev",
        "collision_energy_orig",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    pf = pq.ParquetFile(train_parquet)
    assert pf.metadata.num_rows == len(f_arr), f"Row count mismatch: {pf.metadata.num_rows} vs {len(f_arr)}"

    pair_counts: collections.Counter[tuple[int, int]] = collections.Counter()
    records: list[tuple] = []
    row_offset = 0
    for rg in range(pf.num_row_groups):
        df_rg = pf.read_row_group(rg, columns=cols).to_pandas()
        n_rg = len(df_rg)
        nist_n = int(df_rg["ingest_lib"].astype(str).str.lower().str.contains("nist", na=False).sum())
        assert nist_n == 0, f"NIST detected in row_group {rg}: {nist_n}"
        df_rg["fold_identity"] = f_arr[row_offset : row_offset + n_rg]
        row_offset += n_rg

        df_rg = df_rg[df_rg["inchikey14"].astype(str).isin(ik_to_row)]
        for r in df_rg.itertuples(index=False):
            m_idx = ik_to_row[str(r.inchikey14)]
            ad_i = ADDUCT_TO_ID.get(str(r.adduct).strip(), 0)
            if pair_counts[(m_idx, ad_i)] >= 10:
                continue
            prec = float(r.precursor_mz)
            pks = clean_peaks(r.ms2_mzs, r.ms2_normalized_intensities, prec, max_peaks=max_peaks)
            if pks is None:
                continue
            pair_counts[(m_idx, ad_i)] += 1
            mode_i = 1 if "neg" in str(r.ionization_mode).lower() else 0
            in_i = instr_id(r.instrument_type)
            ce_f = parse_ce(r.collision_energy_ev, r.collision_energy_orig)
            qw = float(spectrum_quality_weight(pks, str(r.collision_energy_orig or "")))
            fold_i = int(r.fold_identity)
            is_env = int("enveda" in str(r.ingest_lib).lower())
            records.append((m_idx, ad_i, mode_i, in_i, ce_f, prec, pks, qw, fold_i, is_env))

        del df_rg
        if (rg + 1) % 10 == 0:
            gc.collect()
        if (rg + 1) % 20 == 0 or rg + 1 == pf.num_row_groups:
            print(
                f"  [P3v2 stream] rg {rg + 1}/{pf.num_row_groups} | rows={row_offset:,} | kept={len(records):,} | elapsed={time.time() - t1:.1f}s",
                flush=True,
            )

    assert row_offset == len(f_arr), f"Streamed rows {row_offset} != {len(f_arr)}"
    tmp_pkl = spec_pkl_p.with_suffix(".pkl.tmp")
    with open(tmp_pkl, "wb") as f:
        pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_pkl, spec_pkl_p)
    print(f"[P3v2] Cached {len(records):,} cleaned spectra in {time.time() - t1:.1f}s", flush=True)
    return mol_matrix, valid_iks, valid_forms, valid_folds, ik_to_row, records


def maybe_load_mol_gpu(mol_matrix: np.ndarray, device):
    import torch

    if device.type != "cuda":
        return None
    free_b, _ = torch.cuda.mem_get_info(device)
    need_b = int(mol_matrix.shape[0]) * int(mol_matrix.shape[1]) * 2
    if free_b < need_b + 10 * (1024**3):
        print(f"[P3v2] Keeping mol_matrix on mmap (free_vram={free_b/1e9:.1f}GB)", flush=True)
        return None
    t0 = time.time()
    mol_gpu = torch.empty(mol_matrix.shape, dtype=torch.float16, device=device)
    for st in range(0, len(mol_matrix), 32768):
        en = min(st + 32768, len(mol_matrix))
        mol_gpu[st:en].copy_(torch.from_numpy(np.array(mol_matrix[st:en], dtype=np.float16)))
    print(f"[P3v2] Preloaded mol_matrix onto GPU VRAM ({need_b/1e9:.2f} GB) in {time.time()-t0:.1f}s!", flush=True)
    return mol_gpu


def augment_peaks(pks: np.ndarray, np_rng: np.random.Generator) -> np.ndarray:
    """Symmetric peak dropout (weak peaks) + 3 ppm m/z jitter + intensity scaling."""
    n = len(pks)
    if n <= 4:
        return pks
    mz = pks[:, 0]
    it = pks[:, 1]
    weak = it < 0.10
    if weak.any() and n > 5:
        keep = (~weak) | (np_rng.random(n) >= 0.15)
        if int(keep.sum()) >= 4:
            mz, it = mz[keep], it[keep]
    m = len(mz)
    mz = mz * (1.0 + np_rng.uniform(-3e-6, 3e-6, size=m).astype(np.float32))
    it = np.clip(it * np_rng.uniform(0.85, 1.15, size=m).astype(np.float32), 1e-4, None)
    mx = float(it.max())
    if mx > 0.0:
        it = it / mx
    return np.stack([mz, it], axis=-1).astype(np.float32)


def eval_panel_fold0(
    model,
    device,
    panel_dir: Path,
    records: list[tuple],
    ik_to_row: dict[str, int],
    mol_matrix: np.ndarray,
    val_fold: int,
    max_peaks: int,
) -> dict[str, Any]:
    """Evaluate zero-leakage additive MRR@25 on Fold-0 `panel_benchmark` molecules whose pool SMILES exist in structures."""
    import torch

    panel_p = panel_dir / "panel.parquet"
    pc_p = panel_dir / "pubchem_candidates.parquet"
    fp_p = panel_dir / "panel_fpnet_scores.parquet"
    if not (panel_p.is_file() and pc_p.is_file() and fp_p.is_file()):
        return {"status": "panel_files_missing"}

    val_specs: dict[str, list[tuple]] = collections.defaultdict(list)
    row_to_recs: dict[int, list[tuple]] = collections.defaultdict(list)
    for rc in records:
        if rc[8] == val_fold:
            row_to_recs[rc[0]].append(rc)

    panel = pd.read_parquet(panel_p, columns=["molecule"])
    f0_mols = [str(m) for m in panel["molecule"].tolist() if str(m) in ik_to_row and row_to_recs.get(ik_to_row[str(m)])]
    if len(f0_mols) < 10:
        return {"status": "too_few_fold0_panel_mols", "n_mols": len(f0_mols)}

    pc = pd.read_parquet(pc_p, columns=["molecule", "tier_row", "scorer_key", "connectivity", "is_truth", "in_pool"])
    pc = pc[(pc["molecule"].isin(f0_mols)) & (pc["in_pool"] == True)].copy()
    fp = pd.read_parquet(fp_p, columns=["molecule", "tier_row", "fold0_full"])
    df = pc.merge(fp, on=["molecule", "tier_row"], how="inner")
    df = df[df["fold0_full"].notna()].copy()

    def _resolve_row(sk: str, conn: str) -> int:
        if sk in ik_to_row:
            return ik_to_row[sk]
        if conn in ik_to_row:
            return ik_to_row[conn]
        return -1

    df["m_row"] = [_resolve_row(str(s), str(c)) for s, c in zip(df["scorer_key"], df["connectivity"])]
    df = df[df["m_row"] >= 0].copy()
    df = df.drop_duplicates(["molecule", "m_row"]).reset_index(drop=True)

    rr_fp_only, rr_blend = [], []
    per_alpha_mrr: dict[str, list[float]] = {f"{a:.2f}": [] for a in (0.15, 0.30, 0.45, 0.60)}

    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        for mid, g in df.groupby("molecule", sort=False, observed=False):
            if len(g) < 3 or int(g["is_truth"].max()) == 0:
                continue
            q_row = ik_to_row[str(mid)]
            recs = row_to_recs[q_row][:8]
            if not recs:
                continue
            c_rows = g["m_row"].to_numpy(dtype=np.int64)
            fpnet_sc = g["fold0_full"].to_numpy(dtype=np.float64)
            y_true = g["is_truth"].to_numpy(dtype=bool)

            pks_l = [rc[6] for rc in recs]
            precs = np.array([rc[5] for rc in recs], dtype=np.float32)
            qws = np.array([rc[7] for rc in recs], dtype=np.float64)
            pk_f, pk_m = encode_peak_tensor(pks_l, precs, max_peaks)
            cond = model.encode_cond(
                torch.tensor([rc[1] for rc in recs], device=device, dtype=torch.long),
                torch.tensor([rc[2] for rc in recs], device=device, dtype=torch.long),
                torch.tensor([rc[3] for rc in recs], device=device, dtype=torch.long),
                torch.tensor([rc[4] for rc in recs], device=device, dtype=torch.float32),
            )
            z_sp = model.encode_spec(pk_f.to(device), pk_m.to(device), cond)
            fp_c = torch.from_numpy(np.array(mol_matrix[c_rows], dtype=np.float32)).to(device)
            sims = np.zeros(len(c_rows), dtype=np.float64)
            for s_i in range(len(recs)):
                z_m = model.encode_mol(fp_c, cond[s_i : s_i + 1].expand(len(c_rows), -1))
                sims += qws[s_i] * (z_m @ z_sp[s_i]).float().cpu().numpy()
            sims /= max(float(qws.sum()), 1e-6)

            def _z(v):
                sd = float(np.std(v))
                return (v - float(np.mean(v))) / sd if sd > 1e-8 else np.zeros_like(v)

            zf, zm = _z(fpnet_sc), _z(sims)

            def _rr(sc):
                ord_i = np.argsort(-sc, kind="stable")
                hits = np.flatnonzero(y_true[ord_i])
                if len(hits) == 0 or int(hits[0]) >= 25:
                    return 0.0
                return 1.0 / (int(hits[0]) + 1)

            rr_fp_only.append(_rr(zf))
            for a in (0.15, 0.30, 0.45, 0.60):
                per_alpha_mrr[f"{a:.2f}"].append(_rr(zf + a * zm))

    if not rr_fp_only:
        return {"status": "no_evaluable_panel_mols"}

    best_a = max(per_alpha_mrr, key=lambda k: float(np.mean(per_alpha_mrr[k])))
    boot = bootstrap_mrr_diff(rr_fp_only, per_alpha_mrr[best_a], n_boot=5000, seed=42)
    return {
        "n_panel_mols": len(rr_fp_only),
        "fold0_full_mrr25": round(float(np.mean(rr_fp_only)), 5),
        "best_alpha": float(best_a),
        "blended_mrr25": round(float(np.mean(per_alpha_mrr[best_a])), 5),
        "delta_mrr25": round(float(boot["delta"]), 5),
        "p_positive": round(float(boot["p_b_gt_a"]), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", type=Path, default=ROOT / "data" / "train.parquet")
    ap.add_argument(
        "--folds-parquet",
        type=Path,
        default=ROOT / "data" / "external" / "panel_benchmark" / "casmi26-identity-disjoint-validation-folds" / "spectra_folds.parquet",
    )
    ap.add_argument(
        "--structs-parquet",
        type=Path,
        default=ROOT / "data" / "external" / "panel_benchmark" / "casmi26-identity-disjoint-validation-folds" / "structures.parquet",
    )
    ap.add_argument("--panel-dir", type=Path, default=ROOT / "data" / "external" / "panel_benchmark")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "runs" / "cache_ms2clip_v2")
    ap.add_argument("--val-fold", type=int, default=0, help="0 for Fold-0 CV, -1 for Full Data")
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "ms2clip_v2_fold0")
    ap.add_argument("--ckpt-name", type=str, default="")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--steps-per-epoch", type=int, default=600)
    ap.add_argument("--batch-queries", type=int, default=256)
    ap.add_argument("--n-iso-decoys", type=int, default=15)
    ap.add_argument("--swa-start-epoch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--hard-iso-weight", type=float, default=0.80)
    ap.add_argument("--neg-sample-prob", type=float, default=0.40)
    ap.add_argument("--enveda-sample-prob", type=float, default=0.75)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F

    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    mol_matrix, _, valid_forms, valid_folds, ik_to_row, records = build_or_load_cache(
        args.train_parquet,
        args.folds_parquet,
        args.structs_parquet,
        args.cache_dir,
        max_peaks=MS2CLIP_V2_CFG["max_peaks"],
        n_workers=16,
    )

    train_by_formula: dict[str, list[int]] = collections.defaultdict(list)
    pool_by_formula: dict[str, list[int]] = collections.defaultdict(list)
    for idx, (form, fld) in enumerate(zip(valid_forms, valid_folds)):
        pool_by_formula[form].append(idx)
        if args.val_fold < 0 or fld != args.val_fold:
            train_by_formula[form].append(idx)

    train_buckets: dict[str, list[tuple]] = {"env_pos": [], "env_neg": [], "other_pos": [], "other_neg": []}
    val_by_mol: dict[int, list[tuple]] = collections.defaultdict(list)
    for rc in records:
        m_idx, _, mode_i, _, _, _, _, _, fold_i, is_env = rc
        if args.val_fold >= 0 and fold_i == args.val_fold:
            if is_env == 1:
                val_by_mol[m_idx].append(rc)
        else:
            key = f"{'env' if is_env == 1 else 'other'}_{'neg' if mode_i == 1 else 'pos'}"
            train_buckets[key].append(rc)

    val_groups = []
    if args.val_fold >= 0:
        val_rng = random.Random(20261214)
        val_mols = sorted(val_by_mol.keys())
        val_rng.shuffle(val_mols)
        for m_idx in val_mols:
            form = valid_forms[m_idx]
            iso = [d for d in pool_by_formula[form] if d != m_idx]
            if not iso:
                continue
            val_rng.shuffle(iso)
            cands = [m_idx] + iso[:15]
            recs = val_by_mol[m_idx][:6]
            modes = {rc[2] for rc in recs}
            has_neg = 1 in modes
            neg_only = modes == {1}
            val_groups.append((m_idx, has_neg, neg_only, recs, cands))
            if len(val_groups) >= 1000:
                break

    bucket_sizes = {k: len(v) for k, v in train_buckets.items()}
    print(
        f"[P3v2 val_fold={args.val_fold}] Buckets={bucket_sizes} | "
        f"val_groups={len(val_groups)} (has_neg={sum(g[1] for g in val_groups)}, neg_only={sum(g[2] for g in val_groups)})",
        flush=True,
    )

    model = build_ms2clip_model(MS2CLIP_V2_CFG).to(device)
    mol_gpu = maybe_load_mol_gpu(mol_matrix, device)

    def fetch_mol(indices) -> "torch.Tensor":
        if mol_gpu is not None:
            idx_t = torch.as_tensor(indices, device=device, dtype=torch.long)
            return mol_gpu.index_select(0, idx_t).float()
        return torch.from_numpy(np.array(mol_matrix[indices])).to(device, non_blocking=True).float()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = min(300, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.025 + 0.975 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)

    def sample_rec() -> tuple:
        use_env = rng.random() < args.enveda_sample_prob
        use_neg = rng.random() < args.neg_sample_prob
        key = f"{'env' if use_env else 'other'}_{'neg' if use_neg else 'pos'}"
        b = train_buckets[key] or train_buckets["env_pos"]
        return b[rng.randrange(len(b))]

    @torch.no_grad()
    def eval_val() -> dict[str, float]:
        if not val_groups:
            return {}
        model.eval()
        mrr_all, mrr_pos, mrr_neg, mrr_no, r1_all, r1_neg = [], [], [], [], [], []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for _, has_neg, neg_only, recs, cands in val_groups:
                pks_l = [rc[6] for rc in recs]
                precs = np.array([rc[5] for rc in recs], dtype=np.float32)
                qws = np.array([rc[7] for rc in recs], dtype=np.float64)
                pk_f, pk_m = encode_peak_tensor(pks_l, precs, MS2CLIP_V2_CFG["max_peaks"])
                cond = model.encode_cond(
                    torch.tensor([rc[1] for rc in recs], device=device, dtype=torch.long),
                    torch.tensor([rc[2] for rc in recs], device=device, dtype=torch.long),
                    torch.tensor([rc[3] for rc in recs], device=device, dtype=torch.long),
                    torch.tensor([rc[4] for rc in recs], device=device, dtype=torch.float32),
                )
                z_sp = model.encode_spec(pk_f.to(device), pk_m.to(device), cond)
                fp_c = fetch_mol(cands)
                sims = np.zeros(len(cands), dtype=np.float64)
                for s_i in range(len(recs)):
                    z_m = model.encode_mol(fp_c, cond[s_i : s_i + 1].expand(len(cands), -1))
                    sims += qws[s_i] * (z_m @ z_sp[s_i]).float().cpu().numpy()
                sims /= max(float(qws.sum()), 1e-6)
                rank = 1 + int(np.sum(sims[1:] >= sims[0]))
                rr = 1.0 / rank
                mrr_all.append(rr)
                r1_all.append(float(rank == 1))
                if neg_only:
                    mrr_no.append(rr)
                if has_neg:
                    mrr_neg.append(rr)
                    r1_neg.append(float(rank == 1))
                else:
                    mrr_pos.append(rr)
        return {
            "val_mrr_all": round(float(np.mean(mrr_all)), 5),
            "val_r1_all": round(float(np.mean(r1_all)), 5),
            "val_mrr_pos": round(float(np.mean(mrr_pos)) if mrr_pos else 0.0, 5),
            "val_mrr_neg": round(float(np.mean(mrr_neg)) if mrr_neg else 0.0, 5),
            "val_mrr_negonly": round(float(np.mean(mrr_no)) if mrr_no else 0.0, 5),
            "val_r1_neg": round(float(np.mean(r1_neg)) if r1_neg else 0.0, 5),
        }

    best_mrr, best_sd = 0.0, None
    swa_sd, swa_n = None, 0
    k_iso = 1 + args.n_iso_decoys

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        loss_sum = 0.0
        q_batches: queue.Queue = queue.Queue(maxsize=4)

        def _producer() -> None:
            for _ in range(args.steps_per_epoch):
                batch = [sample_rec() for _ in range(args.batch_queries)]
                q_mols = [b[0] for b in batch]
                ad_a = np.array([b[1] for b in batch], dtype=np.int64)
                mo_a = np.array([b[2] for b in batch], dtype=np.int64)
                in_a = np.array([b[3] for b in batch], dtype=np.int64)
                ce_a = np.array([b[4] for b in batch], dtype=np.float32)
                precs = np.array([b[5] for b in batch], dtype=np.float32)
                aug_pks = [augment_peaks(b[6], np_rng) for b in batch]
                pk_f, pk_m = encode_peak_tensor(aug_pks, precs, MS2CLIP_V2_CFG["max_peaks"])

                hard_idx = []
                for m_idx in q_mols:
                    iso = train_by_formula[valid_forms[m_idx]]
                    n_iso = len(iso)
                    if n_iso <= 1:
                        picks = [m_idx] * args.n_iso_decoys
                    else:
                        picks = []
                        for _ in range(args.n_iso_decoys):
                            d = iso[rng.randrange(n_iso)]
                            if d == m_idx:
                                d = iso[rng.randrange(n_iso)]
                                if d == m_idx and n_iso >= 2:
                                    d = iso[0] if iso[0] != m_idx else iso[1]
                            picks.append(d)
                    hard_idx.extend([m_idx] + picks)
                q_batches.put((
                    ad_a, mo_a, in_a, ce_a, pk_f, pk_m,
                    np.asarray(q_mols, dtype=np.int64), np.asarray(hard_idx, dtype=np.int64),
                ))

        prod_t = threading.Thread(target=_producer, daemon=True)
        prod_t.start()

        for _ in range(args.steps_per_epoch):
            ad_a, mo_a, in_a, ce_a, pk_f, pk_m, q_mols_np, hard_idx_np = q_batches.get()
            ad_t = torch.from_numpy(ad_a).to(device, non_blocking=True)
            mo_t = torch.from_numpy(mo_a).to(device, non_blocking=True)
            in_t = torch.from_numpy(in_a).to(device, non_blocking=True)
            ce_t = torch.from_numpy(ce_a).to(device, non_blocking=True)
            fp_q = fetch_mol(q_mols_np)
            fp_h = fetch_mol(hard_idx_np)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                cond = model.encode_cond(ad_t, mo_t, in_t, ce_t)
                z_sp = model.encode_spec(pk_f.to(device, non_blocking=True), pk_m.to(device, non_blocking=True), cond)
                z_m_q = model.encode_mol(fp_q, cond)
                scale = model.logit_scale.clamp(max=math.log(100.0)).exp()
                logits_g = scale * (z_sp.float() @ z_m_q.float().T)
                labels_g = torch.arange(len(q_mols_np), device=device)
                l_clip = 0.5 * (F.cross_entropy(logits_g, labels_g) + F.cross_entropy(logits_g.T, labels_g))

                cond_rep = cond.unsqueeze(1).expand(-1, k_iso, -1).reshape(-1, cond.size(-1))
                z_m_h = model.encode_mol(fp_h, cond_rep).view(len(q_mols_np), k_iso, -1)
                logits_h = scale * torch.einsum("bd,bkd->bk", z_sp.float(), z_m_h.float())
                l_hard = F.cross_entropy(logits_h, torch.zeros(len(q_mols_np), device=device, dtype=torch.long))
                loss = l_clip + args.hard_iso_weight * l_hard

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
        prod_t.join()

        ev = eval_val() if args.val_fold >= 0 else {}
        print(
            f"[P3v2 ep {ep:02d}/{args.epochs}] loss={loss_sum/args.steps_per_epoch:.4f} | "
            f"ep_s={time.time()-ep_t0:.1f}s | elapsed={time.time()-t_start:.0f}s | {ev}",
            flush=True,
        )
        if ev and ev["val_mrr_all"] > best_mrr:
            best_mrr = ev["val_mrr_all"]
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep >= args.swa_start_epoch:
            cur = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if swa_sd is None:
                swa_sd = cur
            else:
                for k in swa_sd:
                    if swa_sd[k].is_floating_point():
                        swa_sd[k] = (swa_sd[k] * swa_n + cur[k]) / (swa_n + 1)
            swa_n += 1

    final_sd = swa_sd if (swa_sd is not None and swa_n >= 2) else (best_sd or {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(final_sd, strict=True)

    fp16_sd = {k: (v.half() if v.is_floating_point() else v) for k, v in final_sd.items()}
    if args.ckpt_name:
        ckpt_fname = args.ckpt_name
    elif args.val_fold >= 0:
        ckpt_fname = f"ms2clip_v2_fold{args.val_fold}.pt"
    else:
        ckpt_fname = f"ms2clip_v2_full_s{args.seed}.pt"
    ckpt_path = args.out_dir / ckpt_fname
    train_meta = vars(args).copy()
    for k, v in list(train_meta.items()):
        if isinstance(v, Path):
            train_meta[k] = str(v)

    torch.save(
        {
            "state_dict": fp16_sd,
            "cfg": MS2CLIP_V2_CFG,
            "train_cfg": train_meta,
            "adduct_vocab": ADDUCT_VOCAB,
            "instr_vocab": INSTR_VOCAB,
        },
        ckpt_path,
    )

    swa_eval = eval_val() if args.val_fold >= 0 else {}
    panel_eval = (
        eval_panel_fold0(model, device, args.panel_dir, records, ik_to_row, mol_matrix, args.val_fold, MS2CLIP_V2_CFG["max_peaks"])
        if args.val_fold >= 0
        else {}
    )
    summary = {
        "val_fold": args.val_fold,
        "seed": args.seed,
        "ckpt": str(ckpt_path),
        "ckpt_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 2),
        "best_epoch_mrr": best_mrr,
        "swa_eval": swa_eval,
        "panel_fold0_eval": panel_eval,
        "runtime_s": round(time.time() - t_start, 1),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[P3v2] DONE -> {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
