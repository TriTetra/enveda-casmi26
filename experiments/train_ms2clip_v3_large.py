"""Wave-2B: Train MS2-CLIP v3-Large (8-layer Dual-Head Contrastive + Fingerprint + ExtLib v3) on RTX 5090.

Reuses `runs/cache_ms2clip_v2/` (`mol_matrix.npy`, `mol_meta.json`, `spectra_cache.pkl`), optionally mixes
<=15% external clean spectra from `extlib_v3.parquet` (0 NIST, 0 val_fold overlap), trains with Infonce
hard-isomer loss (20 decoys) + binary FP BCE + continuous descriptor SmoothL1, saves fp16 checkpoint BEFORE
evaluating 1000-group Fold-0 MRR, panel Fold-0 delta, and 10k paired bootstrap vs MS2-CLIP v2.
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import queue
import random
import sys
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from mslab.neural_timstof import (
    ADDUCT_TO_ID,
    ADDUCT_VOCAB,
    INSTR_VOCAB,
    MS2CLIP_CFG,
    build_ms2clip_model,
    encode_peak_tensor,
    featurize_mol_vector,
    instr_id,
    spectrum_quality_weight,
)
from mslab.validation import bootstrap_mrr_diff
from ms2clip_v3_infer import (
    ADDUCT_TO_ID_V3,
    MS2CLIP_V3_CFG,
    MS2ClipV3LargeNet,
    clean_peaks_v3,
    encode_peak_tensor_v3,
)


def load_base_cache(cache_dir: Path):
    t0 = time.time()
    mol_mat_p = cache_dir / "mol_matrix.npy"
    mol_meta_p = cache_dir / "mol_meta.json"
    spec_pkl_p = cache_dir / "spectra_cache.pkl"
    assert mol_mat_p.is_file() and mol_meta_p.is_file() and spec_pkl_p.is_file(), (
        f"Missing MS2-CLIP v2 cache under {cache_dir}"
    )
    mol_matrix = np.load(mol_mat_p, mmap_mode="r")
    meta = json.loads(mol_meta_p.read_text(encoding="utf-8"))
    with open(spec_pkl_p, "rb") as f:
        records = pickle.load(f)
    print(
        f"[V3] Loaded base cache ({len(mol_matrix):,} mols, {len(records):,} spectra) in {time.time()-t0:.1f}s",
        flush=True,
    )
    return (
        mol_matrix,
        meta["valid_iks"],
        meta["valid_forms"],
        meta["valid_folds"],
        meta["ik_to_row"],
        records,
    )


def build_or_load_extlib_cache(
    extlib_parquet: Path,
    extlib_cache_dir: Path,
    base_ik_to_row: dict[str, int],
    max_peaks: int = 64,
    n_workers: int = 16,
):
    """Stream extlib_v3.parquet cleanly (zero OOM) and cache featurized structures & cleaned spectra."""
    if not str(extlib_parquet) or not extlib_parquet.is_file():
        return None
    extlib_cache_dir.mkdir(parents=True, exist_ok=True)
    ext_mol_p = extlib_cache_dir / "ext_mol_matrix.npy"
    ext_meta_p = extlib_cache_dir / "ext_mol_meta.json"
    ext_spec_p = extlib_cache_dir / "ext_spectra_cache.pkl"

    if ext_mol_p.is_file() and ext_meta_p.is_file() and ext_spec_p.is_file():
        t0 = time.time()
        ext_mol = np.load(ext_mol_p, mmap_mode="r")
        ext_meta = json.loads(ext_meta_p.read_text(encoding="utf-8"))
        with open(ext_spec_p, "rb") as f:
            ext_recs = pickle.load(f)
        print(
            f"[V3] Loaded extlib_v3 cache ({len(ext_mol):,} new mols, {len(ext_recs):,} spectra) in {time.time()-t0:.1f}s",
            flush=True,
        )
        return ext_mol, ext_meta["ext_iks"], ext_meta["ext_forms"], ext_meta["ext_ik_to_row"], ext_recs

    t0 = time.time()
    print(f"[V3] Building extlib_v3 cache from {extlib_parquet}...", flush=True)
    pf = pq.ParquetFile(extlib_parquet)
    unique_mols: dict[str, tuple[str, str]] = {}
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=["inchikey14", "smiles", "molecular_formula", "licentie"]).to_pandas()
        lic_l = df["licentie"].astype(str).str.lower()
        assert not lic_l.str.contains("nist", na=False).any(), "NIST found in extlib_v3"
        df = df.drop_duplicates("inchikey14")
        for r in df.itertuples(index=False):
            ik = str(r.inchikey14)
            if ik not in base_ik_to_row and ik not in unique_mols:
                unique_mols[ik] = (str(r.smiles), str(r.molecular_formula))
        del df
    gc.collect()

    ext_ik_list = list(unique_mols.keys())
    ext_smis = [unique_mols[ik][0] for ik in ext_ik_list]
    workers = max(1, min(n_workers, os.cpu_count() or 4))
    with mp.Pool(processes=workers) as pool:
        vecs = pool.map(featurize_mol_vector, ext_smis, chunksize=512)

    valid_vecs, ext_iks, ext_forms = [], [], []
    ext_ik_to_row: dict[str, int] = {}
    for ik, v in zip(ext_ik_list, vecs):
        if v is None:
            continue
        ext_ik_to_row[ik] = len(valid_vecs)
        valid_vecs.append(v)
        ext_iks.append(ik)
        ext_forms.append(unique_mols[ik][1])

    arr = np.stack(valid_vecs, axis=0) if valid_vecs else np.zeros((0, 4285), dtype=np.float16)
    np.save(ext_mol_p, arr)
    del arr, valid_vecs, vecs, unique_mols, ext_smis
    gc.collect()
    ext_meta_p.write_text(
        json.dumps({"ext_iks": ext_iks, "ext_forms": ext_forms, "ext_ik_to_row": ext_ik_to_row}),
        encoding="utf-8",
    )
    ext_mol = np.load(ext_mol_p, mmap_mode="r")
    print(f"[V3] Featurized {len(ext_mol):,} extlib molecules in {time.time()-t0:.1f}s", flush=True)

    # Stream & clean up to 4 spectra per (mol, adduct)
    t1 = time.time()
    pair_cnt: collections.Counter[tuple[int, int]] = collections.Counter()
    ext_recs = []
    cols = ["inchikey14", "adduct", "ion_mode", "instrument", "precursor_mz", "mzs", "ints"]
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        for r in df.itertuples(index=False):
            ik = str(r.inchikey14)
            is_base = ik in base_ik_to_row
            local_i = base_ik_to_row[ik] if is_base else ext_ik_to_row.get(ik, -1)
            if local_i < 0:
                continue
            ad_i = ADDUCT_TO_ID_V3.get(str(r.adduct).strip(), 0)
            key_i = (0 if is_base else 1, local_i, ad_i)
            if pair_cnt[key_i] >= 4:
                continue
            prec = float(r.precursor_mz)
            pks = clean_peaks_v3(r.mzs, r.ints, prec, max_peaks=max_peaks)
            if pks is None:
                continue
            pair_cnt[key_i] += 1
            mode_i = 1 if "neg" in str(r.ion_mode).lower() else 0
            in_i = instr_id(r.instrument)
            qw = float(spectrum_quality_weight(pks, ""))
            ext_recs.append((bool(is_base), local_i, ad_i, mode_i, in_i, 35.0, prec, pks, qw, ik))
        del df
    gc.collect()
    tmp_p = ext_spec_p.with_suffix(".pkl.tmp")
    with open(tmp_p, "wb") as f:
        pickle.dump(ext_recs, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_p, ext_spec_p)
    print(f"[V3] Cached {len(ext_recs):,} cleaned extlib spectra in {time.time()-t1:.1f}s", flush=True)
    return ext_mol, ext_iks, ext_forms, ext_ik_to_row, ext_recs


def maybe_preload_combined_mol_gpu(base_mol: np.ndarray, ext_mol: np.ndarray | None, device: torch.device):
    if device.type != "cuda":
        return None
    n_base = len(base_mol)
    n_ext = len(ext_mol) if ext_mol is not None else 0
    dim = base_mol.shape[1]
    free_b, _ = torch.cuda.mem_get_info(device)
    need_b = (n_base + n_ext) * dim * 2
    if free_b >= need_b + 10 * (1024**3):
        t0 = time.time()
        all_gpu = torch.empty((n_base + n_ext, dim), dtype=torch.float16, device=device)
        for st in range(0, n_base, 32768):
            en = min(st + 32768, n_base)
            all_gpu[st:en].copy_(torch.from_numpy(np.array(base_mol[st:en], dtype=np.float16)))
        if ext_mol is not None and n_ext > 0:
            for st in range(0, n_ext, 32768):
                en = min(st + 32768, n_ext)
                all_gpu[n_base + st : n_base + en].copy_(torch.from_numpy(np.array(ext_mol[st:en], dtype=np.float16)))
        print(f"[V3] Preloaded combined mol_matrix ({n_base + n_ext:,} mols = {need_b/1e9:.2f} GB) onto GPU in {time.time()-t0:.1f}s!", flush=True)
        return all_gpu

    # Fallback: preload base_mol only if it fits cleanly
    need_base = n_base * dim * 2
    if free_b >= need_base + 10 * (1024**3):
        t0 = time.time()
        base_gpu = torch.empty((n_base, dim), dtype=torch.float16, device=device)
        for st in range(0, n_base, 32768):
            en = min(st + 32768, n_base)
            base_gpu[st:en].copy_(torch.from_numpy(np.array(base_mol[st:en], dtype=np.float16)))
        print(f"[V3] Preloaded base_mol onto GPU ({need_base/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)
        return base_gpu
    return None


def augment_peaks_v3(pks: np.ndarray, np_rng: np.random.Generator) -> np.ndarray:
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


def znorm(arr: np.ndarray) -> np.ndarray:
    sd = float(np.std(arr))
    return (arr - float(np.mean(arr))) / sd if sd > 1e-8 else np.zeros_like(arr)


def eval_panel_fold0_v3(
    model: MS2ClipV3LargeNet,
    device: torch.device,
    panel_dir: Path,
    records: list[tuple],
    ik_to_row: dict[str, int],
    base_mol: np.ndarray,
    val_fold: int,
    fp_alpha: float,
) -> dict[str, Any]:
    panel_p = panel_dir / "panel.parquet"
    pc_p = panel_dir / "pubchem_candidates.parquet"
    fp_p = panel_dir / "panel_fpnet_scores.parquet"
    if not (panel_p.is_file() and pc_p.is_file() and fp_p.is_file()):
        return {"status": "panel_files_missing"}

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
    df = df[df["m_row"] >= 0].drop_duplicates(["molecule", "m_row"]).reset_index(drop=True)

    rr_fp_only = []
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
            pk_f, pk_m = encode_peak_tensor_v3(pks_l, precs, MS2CLIP_V3_CFG["max_peaks"])
            z_sp, fp_lgt = model.encode_spectrum(
                pk_f.to(device), pk_m.to(device),
                torch.tensor([rc[1] for rc in recs], device=device, dtype=torch.long),
                torch.tensor([rc[2] for rc in recs], device=device, dtype=torch.long),
                torch.tensor([rc[3] for rc in recs], device=device, dtype=torch.long),
                torch.tensor([rc[4] for rc in recs], device=device, dtype=torch.float32),
                torch.tensor(precs, device=device, dtype=torch.float32),
            )
            fp_c = torch.from_numpy(np.array(base_mol[c_rows], dtype=np.float32)).to(device)
            sc_mat = model.score_candidates(z_sp, fp_lgt, fp_c, fp_alpha=fp_alpha).float().cpu().numpy()  # (S, C)
            sims = (qws[:, None] * sc_mat).sum(axis=0) / max(float(qws.sum()), 1e-6)

            zf, zm = znorm(fpnet_sc), znorm(sims)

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
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "runs" / "cache_ms2clip_v2")
    ap.add_argument("--panel-dir", type=Path, default=ROOT / "data" / "external" / "panel_benchmark")
    ap.add_argument("--extlib-parquet", type=str, default=str(ROOT / "data" / "external" / "extlib_v3" / "extlib_v3.parquet"))
    ap.add_argument("--extlib-cache-dir", type=Path, default=ROOT / "runs" / "cache_extlib_v3")
    ap.add_argument("--ms2clip-v2-ckpt", type=str, default=str(ROOT / "runs" / "ms2clip_v2_fold0" / "ms2clip_v2_fold0.pt"))
    ap.add_argument("--val-fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "ms2clip_v3_fold0")
    ap.add_argument("--ckpt-name", type=str, default="")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--swa-start-epoch", type=int, default=14)
    ap.add_argument("--steps-per-epoch", type=int, default=550)
    ap.add_argument("--batch-queries", type=int, default=48)
    ap.add_argument("--n-iso-decoys", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--weight-decay", type=float, default=2.0e-4)
    ap.add_argument("--fp-bce-weight", type=float, default=0.30)
    ap.add_argument("--extlib-frac", type=float, default=0.15)
    ap.add_argument("--label-smoothing", type=float, default=0.03)
    args = ap.parse_args()

    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_mol, valid_iks, valid_forms, valid_folds, ik_to_row, records = load_base_cache(args.cache_dir)
    n_base = len(base_mol)

    val_forbidden_iks = {ik for ik, f in zip(valid_iks, valid_folds) if args.val_fold >= 0 and f == args.val_fold}

    ext_pack = None
    if args.extlib_parquet and Path(args.extlib_parquet).is_file():
        ext_pack = build_or_load_extlib_cache(
            Path(args.extlib_parquet), args.extlib_cache_dir, ik_to_row, max_peaks=MS2CLIP_V3_CFG["max_peaks"]
        )

    ext_mol = None
    ext_forms: list[str] = []
    ext_records: list[tuple] = []
    ext_by_formula: dict[str, list[int]] = collections.defaultdict(list)
    if ext_pack is not None:
        ext_mol, ext_iks, ext_forms, ext_ik_to_row, raw_ext_recs = ext_pack
        # Filter strictly zero val_fold overlap and unify mol_idx = base_idx or n_base + ext_idx
        n_ext_overlap_skipped = 0
        for (is_base, local_i, ad_i, mode_i, in_i, ce_f, prec, pks, qw, ik) in raw_ext_recs:
            if ik in val_forbidden_iks:
                n_ext_overlap_skipped += 1
                continue
            g_idx = local_i if is_base else (n_base + local_i)
            ext_records.append((g_idx, ad_i, mode_i, in_i, ce_f, prec, pks, qw, ik))
        for i, (ik, fm) in enumerate(zip(ext_iks, ext_forms)):
            if ik not in val_forbidden_iks:
                ext_by_formula[fm].append(n_base + i)
        print(
            f"[V3] Verified 0 overlap for {len(ext_records):,} extlib_v3 spectra "
            f"(filtered_val_overlap={n_ext_overlap_skipped}).",
            flush=True,
        )

    train_by_formula: dict[str, list[int]] = collections.defaultdict(list)
    for idx, (fm, fld) in enumerate(zip(valid_forms, valid_folds)):
        if args.val_fold < 0 or fld != args.val_fold:
            train_by_formula[fm].append(idx)
    for fm, ex_idxs in ext_by_formula.items():
        train_by_formula[fm].extend(ex_idxs)

    pool_by_formula: dict[str, list[int]] = collections.defaultdict(list)
    for idx, fm in enumerate(valid_forms):
        pool_by_formula[fm].append(idx)

    buckets: dict[str, list[tuple]] = {"env_pos": [], "env_neg": [], "other_pos": [], "other_neg": []}
    val_by_mol: dict[int, list[tuple]] = collections.defaultdict(list)
    for rc in records:
        if args.val_fold >= 0 and rc[8] == args.val_fold:
            val_by_mol[rc[0]].append(rc)
        else:
            if rc[9] == 1 and rc[2] == 0:
                buckets["env_pos"].append(rc)
            elif rc[9] == 1 and rc[2] == 1:
                buckets["env_neg"].append(rc)
            elif rc[2] == 0:
                buckets["other_pos"].append(rc)
            else:
                buckets["other_neg"].append(rc)

    val_groups = []
    if args.val_fold >= 0:
        vrng = random.Random(42)
        val_mols = sorted(val_by_mol.keys())
        vrng.shuffle(val_mols)
        for m_idx in val_mols:
            iso = [j for j in pool_by_formula[valid_forms[m_idx]] if j != m_idx]
            if len(iso) < 1:
                continue
            vrng.shuffle(iso)
            recs = val_by_mol[m_idx][:8]
            has_neg = any(r[2] == 1 for r in recs)
            neg_only = all(r[2] == 1 for r in recs)
            val_groups.append((m_idx, recs, [m_idx] + iso[:24], has_neg, neg_only))
            if len(val_groups) >= 1000:
                break

    print(
        f"[V3 val_fold={args.val_fold}] Buckets={ {k: len(v) for k, v in buckets.items()} } "
        f"| extlib={len(ext_records):,} | val_groups={len(val_groups)}",
        flush=True,
    )

    gpu_mol = maybe_preload_combined_mol_gpu(base_mol, ext_mol, device)
    n_gpu_rows = len(gpu_mol) if gpu_mol is not None else 0

    def fetch_mol(idxs: np.ndarray) -> torch.Tensor:
        if gpu_mol is not None and int(idxs.max()) < n_gpu_rows:
            return gpu_mol[torch.from_numpy(idxs).to(device, non_blocking=True)].float()
        out = np.empty((len(idxs), 4285), dtype=np.float32)
        m_ext = idxs >= n_base
        if np.any(~m_ext):
            out[~m_ext] = np.array(base_mol[idxs[~m_ext]], dtype=np.float32)
        if np.any(m_ext) and ext_mol is not None:
            out[m_ext] = np.array(ext_mol[idxs[m_ext] - n_base], dtype=np.float32)
        return torch.from_numpy(out).to(device, non_blocking=True)

    model = MS2ClipV3LargeNet(MS2CLIP_V3_CFG).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[V3] MS2ClipV3LargeNet params: {n_params:,} | device={device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * args.steps_per_epoch)
    warmup = min(400, total_steps // 10)

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        prog = (step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)

    # 85% internal (45% env_pos, 22% env_neg, 21% other_pos, 12% other_neg) + up to 15% extlib
    int_names, int_probs = ["env_pos", "env_neg", "other_pos", "other_neg"], [0.45, 0.22, 0.21, 0.12]
    ext_p = float(args.extlib_frac) if ext_records else 0.0

    def sample_rec():
        if ext_p > 0.0 and rng.random() < ext_p:
            rc = ext_records[rng.randrange(len(ext_records))]
            # extlib tuple: (g_idx, ad_i, mode_i, in_i, ce_f, prec, pks, qw, ik)
            g_idx, ad_i, mode_i, in_i, ce_f, prec, pks, qw, _ik = rc
            fm = valid_forms[g_idx] if g_idx < n_base else ext_forms[g_idx - n_base]
            return g_idx, ad_i, mode_i, in_i, ce_f, prec, pks, fm
        bname = rng.choices(int_names, weights=int_probs, k=1)[0]
        arr = buckets[bname] or buckets["env_pos"] or buckets["other_pos"]
        rc = arr[rng.randrange(len(arr))]
        return rc[0], rc[1], rc[2], rc[3], rc[4], rc[5], rc[6], valid_forms[rc[0]]

    @torch.no_grad()
    def eval_val(fp_alpha: float = 0.0) -> tuple[dict[str, float], list[float]]:
        model.eval()
        mrr_all, r1_all, mrr_pos, mrr_neg, mrr_no, r1_neg = [], [], [], [], [], []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for m_idx, recs, cands, has_neg, neg_only in val_groups:
                pks_l = [rc[6] for rc in recs]
                precs = np.array([rc[5] for rc in recs], dtype=np.float32)
                qws = np.array([rc[7] for rc in recs], dtype=np.float64)
                pk_f, pk_m = encode_peak_tensor_v3(pks_l, precs, MS2CLIP_V3_CFG["max_peaks"])
                z_sp, fp_lgt = model.encode_spectrum(
                    pk_f.to(device), pk_m.to(device),
                    torch.tensor([rc[1] for rc in recs], device=device, dtype=torch.long),
                    torch.tensor([rc[2] for rc in recs], device=device, dtype=torch.long),
                    torch.tensor([rc[3] for rc in recs], device=device, dtype=torch.long),
                    torch.tensor([rc[4] for rc in recs], device=device, dtype=torch.float32),
                    torch.tensor(precs, device=device, dtype=torch.float32),
                )
                fp_c = fetch_mol(np.asarray(cands, dtype=np.int64))
                sc_mat = model.score_candidates(z_sp, fp_lgt, fp_c, fp_alpha=fp_alpha).float().cpu().numpy()
                sims = (qws[:, None] * sc_mat).sum(axis=0) / max(float(qws.sum()), 1e-6)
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
        stats = {
            "val_mrr_all": round(float(np.mean(mrr_all)), 5),
            "val_r1_all": round(float(np.mean(r1_all)), 5),
            "val_mrr_pos": round(float(np.mean(mrr_pos)) if mrr_pos else 0.0, 5),
            "val_mrr_neg": round(float(np.mean(mrr_neg)) if mrr_neg else 0.0, 5),
            "val_mrr_negonly": round(float(np.mean(mrr_no)) if mrr_no else 0.0, 5),
            "val_r1_neg": round(float(np.mean(r1_neg)) if r1_neg else 0.0, 5),
        }
        return stats, mrr_all

    best_mrr, best_sd = 0.0, None
    swa_sd, swa_n = None, 0
    k_iso = 1 + args.n_iso_decoys
    fb_dim = int(MS2CLIP_V3_CFG["fp_bin_dim"])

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
                aug_pks = [augment_peaks_v3(b[6], np_rng) for b in batch]
                pk_f, pk_m = encode_peak_tensor_v3(aug_pks, precs, MS2CLIP_V3_CFG["max_peaks"])

                hard_idx = []
                for m_idx, fm in zip(q_mols, (b[7] for b in batch)):
                    iso = train_by_formula.get(fm) or ()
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
                    ad_a, mo_a, in_a, ce_a, precs, pk_f, pk_m,
                    np.asarray(hard_idx, dtype=np.int64),
                ))

        prod_t = threading.Thread(target=_producer, daemon=True)
        prod_t.start()

        zeros_h = torch.zeros(args.batch_queries, device=device, dtype=torch.long)
        labels_g = torch.arange(args.batch_queries, device=device, dtype=torch.long)

        for _ in range(args.steps_per_epoch):
            ad_a, mo_a, in_a, ce_a, precs, pk_f, pk_m, hard_idx_np = q_batches.get()
            ad_t = torch.from_numpy(ad_a).to(device, non_blocking=True)
            mo_t = torch.from_numpy(mo_a).to(device, non_blocking=True)
            in_t = torch.from_numpy(in_a).to(device, non_blocking=True)
            ce_t = torch.from_numpy(ce_a).to(device, non_blocking=True)
            pr_t = torch.from_numpy(precs).to(device, non_blocking=True)
            fp_h = fetch_mol(hard_idx_np)
            fp_q = fp_h.view(args.batch_queries, k_iso, -1)[:, 0]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                z_sp, fp_lgt = model.encode_spectrum(
                    pk_f.to(device, non_blocking=True),
                    pk_m.to(device, non_blocking=True),
                    ad_t, mo_t, in_t, ce_t, pr_t,
                )
                z_m_h = model.encode_mol(fp_h).view(args.batch_queries, k_iso, -1)
                z_m_q = z_m_h[:, 0]

                scale = model.logit_scale.clamp(max=math.log(35.0)).exp()
                logits_g = scale * (z_sp.float() @ z_m_q.float().T)
                l_clip = 0.5 * (
                    F.cross_entropy(logits_g, labels_g, label_smoothing=args.label_smoothing)
                    + F.cross_entropy(logits_g.T, labels_g, label_smoothing=args.label_smoothing)
                )

                logits_h = scale * torch.einsum("bd,bkd->bk", z_sp.float(), z_m_h.float())
                l_hard = F.cross_entropy(logits_h, zeros_h, label_smoothing=args.label_smoothing)

                l_bce = F.binary_cross_entropy_with_logits(fp_lgt[:, :fb_dim].float(), (fp_q[:, :fb_dim] > 0).float())
                l_desc = F.smooth_l1_loss(fp_lgt[:, fb_dim:].float(), fp_q[:, fb_dim:].float())
                loss = 0.45 * l_clip + 0.55 * l_hard + args.fp_bce_weight * (l_bce + 0.25 * l_desc)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
        prod_t.join()

        ev = eval_val(fp_alpha=0.15)[0] if args.val_fold >= 0 else {}
        print(
            f"[V3 ep {ep:02d}/{args.epochs}] loss={loss_sum/args.steps_per_epoch:.4f} | "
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

    # Save fp16 checkpoint BEFORE any post-eval so weights are guaranteed safe!
    ckpt_fname = args.ckpt_name or (f"ms2clip_v3_fold{args.val_fold}.pt" if args.val_fold >= 0 else f"ms2clip_v3_full_s{args.seed}.pt")
    ckpt_path = args.out_dir / ckpt_fname
    train_meta = vars(args).copy()
    for k, v in list(train_meta.items()):
        if isinstance(v, Path):
            train_meta[k] = str(v)

    fp16_sd = {k: (v.half() if v.is_floating_point() else v) for k, v in final_sd.items()}
    torch.save(
        {
            "state_dict": fp16_sd,
            "cfg": MS2CLIP_V3_CFG,
            "train_cfg": train_meta,
            "adduct_vocab": ADDUCT_VOCAB,
            "instr_vocab": INSTR_VOCAB,
            "best_fp_alpha": 0.15,
        },
        ckpt_path,
    )

    swa_eval_grid: dict[str, Any] = {}
    best_fp_alpha = 0.15
    panel_eval: dict[str, Any] = {}
    boot_vs_v2: dict[str, Any] = {}

    if args.val_fold >= 0:
        for a in (0.0, 0.10, 0.15, 0.20, 0.30):
            ev_a, _ = eval_val(fp_alpha=a)
            swa_eval_grid[f"{a:.2f}"] = ev_a
        best_a_key = max(swa_eval_grid, key=lambda k: swa_eval_grid[k]["val_mrr_all"])
        best_fp_alpha = float(best_a_key)

        # Update checkpoint metadata with calibrated best_fp_alpha
        torch.save(
            {
                "state_dict": fp16_sd,
                "cfg": MS2CLIP_V3_CFG,
                "train_cfg": train_meta,
                "adduct_vocab": ADDUCT_VOCAB,
                "instr_vocab": INSTR_VOCAB,
                "best_fp_alpha": best_fp_alpha,
            },
            ckpt_path,
        )

        panel_eval = eval_panel_fold0_v3(model, device, args.panel_dir, records, ik_to_row, base_mol, args.val_fold, best_fp_alpha)

        if args.ms2clip_v2_ckpt and Path(args.ms2clip_v2_ckpt).is_file():
            raw_v2 = torch.load(args.ms2clip_v2_ckpt, map_location="cpu", weights_only=False)
            m_v2 = build_ms2clip_model(raw_v2.get("cfg", MS2CLIP_CFG)).to(device).eval()
            m_v2.load_state_dict(raw_v2["state_dict"], strict=True)
            rr_v2, rr_v3, rr_blend = [], [], []
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                for m_idx, recs, cands, has_neg, neg_only in val_groups:
                    c_arr = np.asarray(cands, dtype=np.int64)
                    fp_c = fetch_mol(c_arr)
                    precs = np.array([rc[5] for rc in recs], dtype=np.float32)
                    qws = np.array([rc[7] for rc in recs], dtype=np.float64)

                    # v2 score
                    pk_f2, pk_m2 = encode_peak_tensor([rc[6] for rc in recs], precs, raw_v2.get("cfg", MS2CLIP_CFG)["max_peaks"])
                    cond2 = m_v2.encode_cond(
                        torch.tensor([rc[1] for rc in recs], device=device, dtype=torch.long),
                        torch.tensor([rc[2] for rc in recs], device=device, dtype=torch.long),
                        torch.tensor([rc[3] for rc in recs], device=device, dtype=torch.long),
                        torch.tensor([rc[4] for rc in recs], device=device, dtype=torch.float32),
                    )
                    z_sp2 = m_v2.encode_spec(pk_f2.to(device), pk_m2.to(device), cond2)
                    s2 = np.zeros(len(cands), dtype=np.float64)
                    for si in range(len(recs)):
                        zm2 = m_v2.encode_mol(fp_c, cond2[si : si + 1].expand(len(cands), -1))
                        s2 += qws[si] * (zm2 @ z_sp2[si]).float().cpu().numpy()
                    s2 /= max(float(qws.sum()), 1e-6)

                    # v3 score
                    pk_f3, pk_m3 = encode_peak_tensor_v3([rc[6] for rc in recs], precs, MS2CLIP_V3_CFG["max_peaks"])
                    z_sp3, fp_lgt3 = model.encode_spectrum(
                        pk_f3.to(device), pk_m3.to(device),
                        torch.tensor([rc[1] for rc in recs], device=device, dtype=torch.long),
                        torch.tensor([rc[2] for rc in recs], device=device, dtype=torch.long),
                        torch.tensor([rc[3] for rc in recs], device=device, dtype=torch.long),
                        torch.tensor([rc[4] for rc in recs], device=device, dtype=torch.float32),
                        torch.tensor(precs, device=device, dtype=torch.float32),
                    )
                    sc3_mat = model.score_candidates(z_sp3, fp_lgt3, fp_c, fp_alpha=best_fp_alpha).float().cpu().numpy()
                    s3 = (qws[:, None] * sc3_mat).sum(axis=0) / max(float(qws.sum()), 1e-6)

                    blend = 0.50 * znorm(s2) + 0.50 * znorm(s3)
                    rr_v2.append(1.0 / (1 + int(np.sum(s2[1:] >= s2[0]))))
                    rr_v3.append(1.0 / (1 + int(np.sum(s3[1:] >= s3[0]))))
                    rr_blend.append(1.0 / (1 + int(np.sum(blend[1:] >= blend[0]))))
            boot_vs_v2 = bootstrap_mrr_diff(rr_v2, rr_blend, n_boot=10000, seed=42)
            boot_vs_v2["v2_only_mrr"] = round(float(np.mean(rr_v2)), 5)
            boot_vs_v2["v3_only_mrr"] = round(float(np.mean(rr_v3)), 5)
            boot_vs_v2["blend_50_50_mrr"] = round(float(np.mean(rr_blend)), 5)

    summary = {
        "val_fold": args.val_fold,
        "seed": args.seed,
        "ckpt": str(ckpt_path),
        "ckpt_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 2),
        "n_params": n_params,
        "best_epoch_mrr": best_mrr,
        "best_fp_alpha": best_fp_alpha,
        "swa_eval": swa_eval_grid.get(f"{best_fp_alpha:.2f}", {}),
        "swa_eval_grid": swa_eval_grid,
        "panel_fold0_eval": panel_eval,
        "additive_boot_vs_ms2clip_v2": boot_vs_v2,
        "runtime_s": round(time.time() - t_start, 1),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[V3] DONE -> {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
