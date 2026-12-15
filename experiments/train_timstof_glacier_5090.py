"""Wave-2A: Fine-tune GLACIER (15.1M Graphormer+MAGMa intensity model) on RTX 5090 with zero-OOM PyArrow streaming.

Produces a strict drop-in GLACIER checkpoint (`{"state_dict": ..., "hyper_parameters": ...}`)
compatible with `gl_runner.py --ckpt <path>` on Kaggle offline T4. Strictly ZERO NIST data.
"""
from __future__ import annotations

import argparse
import collections
import gc
import importlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import tempfile
import time
import types
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F


def setup_local_glacier_env(gl_pkg: str, site_dir: str = ""):
    """Wire local casmi26-glacier package (shim + src + optional isolated site) without /kaggle/input."""
    gl_pkg = os.path.abspath(gl_pkg)
    if not site_dir:
        cand_site = os.path.abspath(os.path.join(gl_pkg, "..", "..", "gl_site"))
        if os.path.isdir(cand_site):
            site_dir = cand_site
    if gl_pkg not in sys.path:
        sys.path.insert(0, gl_pkg)
    import gl_runner

    extra_paths = [os.path.join(gl_pkg, "shim"), os.path.join(gl_pkg, "src")]
    if site_dir and os.path.isdir(site_dir):
        extra_paths.append(os.path.abspath(site_dir))
    for p in reversed(extra_paths):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    for k in [k for k in list(sys.modules) if k.split(".")[0] in ("dgl", "torch_scatter", "LinSATNet", "ms_pred")]:
        del sys.modules[k]
    importlib.invalidate_caches()
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)

    for name in ("ms_pred.common.plot_utils", "ms_pred.nn_utils.tune_utils", "ms_pred.nn_utils.base_hyperopt"):
        mod = types.ModuleType(name)
        mod.__ice_placeholder__ = True
        sys.modules[name] = mod
    for fn in ("plot_mol_as_vector", "plot_compare_ms", "plot_ms"):
        setattr(sys.modules["ms_pred.common.plot_utils"], fn, lambda *a, **k: None)

    missing = []
    for m in ("pygmtools", "h5py", "multiprocess", "platformdirs"):
        try:
            importlib.import_module(m)
        except BaseException:
            for k in [k for k in list(sys.modules) if k.split(".")[0] == m]:
                del sys.modules[k]
            missing.append(m)
    if missing:
        sys.meta_path.insert(0, gl_runner._StubFinder(missing))

    import rdkit
    import ms_pred.common.chem_utils as cu
    cache_root = os.path.join(tempfile.gettempdir(), "ice_ms_pred_cache")
    cu.user_cache_dir = lambda name, *x, **k: os.path.join(cache_root, name)
    print(f"[GL5090] GLACIER ENV READY | pkg={gl_pkg} | rdkit={rdkit.__version__} | stubbed={missing}", flush=True)
    return gl_pkg, gl_runner


def clean_target_peaks(mz, it, prec: float, max_peaks: int = 128) -> np.ndarray | None:
    """Clean & normalize target spectrum into [N, 2] float32 (mz, intensity) matching gl_runner."""
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    if len(mz) == 0:
        return None
    m = (mz > 0.0) & (mz <= prec + 2.0) & (it > 0.0)
    if not np.any(m):
        return None
    mz, it = mz[m], it[m]
    mx = float(it.max())
    if mx <= 0.0:
        return None
    it = it / mx
    keep = it >= 0.002
    mz, it = mz[keep], it[keep]
    if len(mz) < 3:
        return None
    if len(mz) > max_peaks:
        idx = np.argsort(-it)[:max_peaks]
        mz, it = mz[idx], it[idx]
    o = np.argsort(mz)
    return np.stack([mz[o], it[o]], axis=-1).astype(np.float32)


def prepare_data_streaming(
    gl_runner,
    train_parquet: str,
    structs_parquet: str,
    np_parquet: str,
    cache_dir: str,
    val_fold: int,
    max_heavy_atoms: int,
    max_specs_per_mol: int,
    max_targ_peaks: int,
    val_groups_n: int,
    seed: int,
):
    """Stream train.parquet via PyArrow row groups (zero OOM) and build leak-free train + val pools."""
    cache_path = Path(cache_dir) / f"glacier_data_f{val_fold}_cap{max_specs_per_mol}_ha{max_heavy_atoms}.pkl"
    if cache_path.exists():
        t0 = time.time()
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        print(f"[GL5090] Loaded cached GLACIER dataset from {cache_path} in {time.time()-t0:.1f}s | {cached['audit']}", flush=True)
        return cached

    t0 = time.time()
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    st = pd.read_parquet(structs_parquet, columns=["inchikey14", "smiles", "formula", "fold_identity"])
    st["ik14"] = st["inchikey14"].astype(str)
    np_keys = set(pd.read_parquet(np_parquet, columns=["ik14"])["ik14"].astype(str))

    mol_info: dict[str, tuple[str, str, int, bool, int]] = {}
    for r in st.itertuples(index=False):
        smi = str(r.smiles)
        c = gl_runner.canon(smi)
        if c is None:
            continue
        m = Chem.MolFromSmiles(c)
        if m is None:
            continue
        nh = int(m.GetNumHeavyAtoms())
        if nh < 6 or nh > max_heavy_atoms:
            continue
        ik = str(r.ik14)
        mol_info[ik] = (c, str(r.formula), int(r.fold_identity), ik in np_keys, nh)
    print(f"[GL5090] GLACIER-valid structures: {len(mol_info):,} / {len(st):,} in {time.time()-t0:.1f}s", flush=True)

    cols = [
        "inchikey14", "adduct", "ionization_mode", "ingest_lib", "instrument_type",
        "precursor_mz", "collision_energy_ev", "collision_energy_orig",
        "collision_energy_orig_units", "ms2_mzs", "ms2_normalized_intensities",
    ]
    valid_adds = {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M+H-H2O]+"}
    PROTON, NH4, H2O = 1.007276, 18.033823, 18.010565

    pf = pq.ParquetFile(train_parquet)
    # Per-molecule bucket: up to max_specs_per_mol prioritizing Enveda timsTOF + diverse CEs
    mol_buckets: dict[str, list[tuple[tuple[int, int], tuple]]] = collections.defaultdict(list)
    mol_seen_ces: dict[str, set[float]] = collections.defaultdict(set)
    nist_total = 0
    total_streamed = 0

    for rg_idx in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg_idx, columns=cols)
        df = tbl.to_pandas()
        total_streamed += len(df)
        if "ingest_lib" in df.columns:
            nist_n = int(df["ingest_lib"].astype(str).str.lower().str.contains("nist", na=False).sum())
            nist_total += nist_n
            assert nist_n == 0, f"NIST leakage in row group {rg_idx}: {nist_n}"

        mode_s = df["ionization_mode"].astype(str).str.lower()
        add_s = df["adduct"].astype(str).str.strip()
        mask = mode_s.isin(["positive", "pos", "+", "1"]) & add_s.isin(valid_adds)
        sub = df.loc[mask]
        if sub.empty:
            continue

        for r in sub.itertuples(index=False):
            ik = str(r.inchikey14)
            info = mol_info.get(ik)
            if info is None:
                continue
            csmi, form, fold, is_np, nh = info
            ad = str(r.adduct).strip()
            prec = float(r.precursor_mz)
            if not np.isfinite(prec) or prec <= 50.0:
                continue

            mz = np.asarray(r.ms2_mzs, dtype=np.float64)
            it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
            if ad == "[M+NH4]+":
                M = prec - NH4
                cut = M + PROTON - 1.5
                k = (mz < cut) & (it > 0)
                if not np.any(k):
                    continue
                mz, it = mz[k], it[k]
                prec = M + PROTON
                ad = "[M+H]+"
            elif ad in ("[M-H2O+H]+", "[M+H-H2O]+"):
                M = prec + H2O - PROTON
                cut = prec - 1.5
                k = (mz < cut) & (it > 0)
                if not np.any(k):
                    continue
                mz, it = mz[k], it[k]
                prec = M + PROTON
                ad = "[M+H]+"

            sp_meta = {
                "ce_ev": r.collision_energy_ev,
                "ce_orig": r.collision_energy_orig,
                "ce_units": r.collision_energy_orig_units,
                "instrument": r.instrument_type,
            }
            ce = gl_runner.ce_bucket(gl_runner.spectrum_ce(sp_meta))
            if not np.isfinite(ce):
                ce = 30.0
            instr = gl_runner.instr_token(sp_meta)
            lib_l = str(r.ingest_lib or "").lower()
            raw_inst_l = str(r.instrument_type or "").lower()
            is_enveda = ("enveda" in lib_l) or ("timstof" in raw_inst_l)

            is_new_ce = float(ce) not in mol_seen_ces[ik]
            prio = (1 if is_enveda else 0, 1 if is_new_ce else 0)
            bucket = mol_buckets[ik]
            if len(bucket) >= max_specs_per_mol:
                # Only replace lowest-priority entry if strictly higher priority
                min_i = min(range(len(bucket)), key=lambda i: bucket[i][0])
                if prio <= bucket[min_i][0]:
                    continue
            peaks = clean_target_peaks(mz, it, prec, max_peaks=max_targ_peaks)
            if peaks is None:
                continue
            mol_seen_ces[ik].add(float(ce))
            rec = (ik, csmi, form, is_np, is_enveda, ad, float(ce), instr, float(prec), peaks)
            if len(bucket) >= max_specs_per_mol:
                min_i = min(range(len(bucket)), key=lambda i: bucket[i][0])
                bucket[min_i] = (prio, rec)
            else:
                bucket.append((prio, rec))

        if (rg_idx + 1) % 10 == 0 or (rg_idx + 1) == pf.num_row_groups:
            print(
                f"[GL5090] Streamed RG {rg_idx+1}/{pf.num_row_groups} ({total_streamed:,} rows) | mols={len(mol_buckets):,}",
                flush=True,
            )

    train_records = []
    val_by_mol = collections.defaultdict(list)
    for ik, bucket in mol_buckets.items():
        fold = mol_info[ik][2]
        is_np = mol_info[ik][3]
        # Highest priority first for deterministic diversity
        bucket.sort(key=lambda x: x[0], reverse=True)
        recs = [x[1] for x in bucket]
        if val_fold >= 0 and fold == val_fold:
            if is_np:
                val_by_mol[ik].extend(recs)
        else:
            train_records.extend(recs)

    train_by_formula = collections.defaultdict(list)
    train_mols_seen = set()
    for rec in train_records:
        ik, csmi, form = rec[0], rec[1], rec[2]
        if ik not in train_mols_seen:
            train_mols_seen.add(ik)
            train_by_formula[form].append((ik, csmi))

    pool_by_formula = collections.defaultdict(list)
    for ik, (csmi, form, fold, is_np, nh) in mol_info.items():
        pool_by_formula[form].append((ik, csmi))

    val_groups = []
    overlap = 0
    if val_fold >= 0:
        rng = random.Random(seed)
        val_iks = sorted(val_by_mol.keys())
        rng.shuffle(val_iks)
        for ik in val_iks:
            recs = val_by_mol[ik]
            csmi, form, fold, is_np, nh = mol_info[ik]
            iso = [(dk, ds) for dk, ds in pool_by_formula[form] if dk != ik]
            if not iso:
                continue
            rng.shuffle(iso)
            cands = [(ik, csmi)] + iso[:9]
            val_groups.append((ik, form, recs[:3], cands))
            if len(val_groups) >= val_groups_n:
                break
        val_mol_set = {g[0] for g in val_groups}
        overlap = len(train_mols_seen & val_mol_set)
        assert overlap == 0, f"Leakage! Overlap={overlap}"
        assert len(val_groups) >= 200, f"Too few val NP groups: {len(val_groups)}"

    np_idx = [i for i, r in enumerate(train_records) if r[3]]
    env_idx = [i for i, r in enumerate(train_records) if r[4] and not r[3]]
    other_idx = [i for i, r in enumerate(train_records) if not r[3] and not r[4]]
    assert len(np_idx) >= 5000, f"Too few NP train spectra: {len(np_idx)}"

    audit = {
        "val_fold": val_fold,
        "train_spectra": len(train_records),
        "train_np_spectra": len(np_idx),
        "train_enveda_non_np_spectra": len(env_idx),
        "train_other_spectra": len(other_idx),
        "train_molecules": len(train_mols_seen),
        "val_np_isomer_groups": len(val_groups),
        "overlap": overlap,
        "nist_rows_removed": nist_total,
    }
    payload = {
        "train_records": train_records,
        "np_idx": np_idx,
        "env_idx": env_idx,
        "other_idx": other_idx,
        "train_by_formula": dict(train_by_formula),
        "val_groups": val_groups,
        "audit": audit,
    }
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[GL5090] DATA READY & CACHED in {time.time()-t0:.1f}s | {audit}", flush=True)
    return payload


@torch.no_grad()
def evaluate_val_isomers(model, gl_runner, val_groups, device):
    """Exact gl_runner.py entropy_sim evaluation on Fold-k NP same-formula isomer groups."""
    if not val_groups:
        return {}
    from ms_pred.glacier import dataset as gl_ds
    model.eval()
    fz = gl_runner.Featurizer(model, cache=512)
    collate = gl_ds.IntenDataset.collate_fn

    jobs = set()
    for _, _, recs, cands in val_groups:
        for rec in recs:
            _, _, _, _, _, ad, ce, instr, prec, peaks = rec
            for _, csmi in cands:
                jobs.add((csmi, ad, instr, ce))
    jobs_list = sorted(jobs)

    pred_cache = {}
    bs = 32
    for i in range(0, len(jobs_list), bs):
        chunk = jobs_list[i:i + bs]
        items, valid_j = [], []
        for j, (csmi, ad, instr, ce) in enumerate(chunk):
            try:
                items.append(fz.item(csmi, ad, ce, instr))
                valid_j.append(j)
            except Exception:
                continue
        if not items:
            continue
        try:
            batch = gl_runner._batch_to_device(collate(items), device)
            pred = model.forward(
                batch["graphormer_input"], batch["num_atoms"], batch["adducts"], batch["collision_engs"],
                root_form_vecs=batch["root_form_vecs"], masses=batch["masses"],
                adduct_mass_shifts=batch["adduct_mass_shifts"], atom_form_vecs=batch["atom_form_vecs"],
                adj_matrices=batch["adj_matrices"], atom_hs=batch["atom_hs"], total_hs=batch["total_hs"],
                instruments=batch["instruments"] if model.embed_instrument else None,
                include_magma=False, is_decoy=True,
            )
            raw = model._assemble_spec_frag(pred, batch["adduct_mass_shifts"])["spec"]
            for j, s in zip(valid_j, raw):
                mz_p, it_p = gl_runner.post(s.float().cpu().numpy())
                if len(mz_p) > 0:
                    cm, cp = gl_runner.prep_query(
                        mz_p.astype(np.float64), it_p.astype(np.float64),
                        gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW,
                    )
                    pred_cache[chunk[j]] = (cm, cp)
        except Exception:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

    mrrs, r1s, pair_wins, pair_tot, true_sims = [], [], 0, 0, []
    for _, _, recs, cands in val_groups:
        q_preps = []
        for rec in recs:
            _, _, _, _, _, ad, ce, instr, prec, peaks = rec
            qm, qp = gl_runner.prep_query(
                peaks[:, 0].astype(np.float64), peaks[:, 1].astype(np.float64),
                gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW,
            )
            if len(qm) > 0:
                q_preps.append((ad, instr, ce, qm, qp))
        if not q_preps:
            continue
        scores = []
        for ck, csmi in cands:
            ss = []
            for ad, instr, ce, qm, qp in q_preps:
                pr = pred_cache.get((csmi, ad, instr, ce))
                if pr is not None:
                    ss.append(float(gl_runner.entropy_sim(qm, qp, pr[0], pr[1], gl_runner.TOL, gl_runner.PPM)))
            scores.append((ck, float(np.mean(ss)) if ss else -1.0))
        true_sc = scores[0][1]
        if true_sc < 0:
            continue
        true_sims.append(true_sc)
        for ck, sc in scores[1:]:
            if sc >= 0:
                pair_tot += 1
                if true_sc > sc:
                    pair_wins += 1
        rank = 1 + sum(1 for _, sc in scores[1:] if sc >= true_sc)
        mrrs.append(1.0 / rank)
        r1s.append(1.0 if rank == 1 else 0.0)

    return {
        "n_groups": len(mrrs),
        "val_isomer_mrr": round(float(np.mean(mrrs)) if mrrs else 0.0, 5),
        "val_isomer_r1": round(float(np.mean(r1s)) if r1s else 0.0, 5),
        "val_pairwise_acc": round(pair_wins / max(1, pair_tot), 5),
        "val_true_entropy_sim": round(float(np.mean(true_sims)) if true_sims else 0.0, 5),
    }


def pad_targets(peak_list: list[np.ndarray], device: torch.device) -> torch.Tensor:
    max_n = max(len(p) for p in peak_list)
    out = np.zeros((len(peak_list), max_n, 2), dtype=np.float32)
    for i, p in enumerate(peak_list):
        out[i, :len(p), :] = p
    return torch.as_tensor(out, device=device, dtype=torch.float32)


def sample_train_pool(np_idx, env_idx, other_idx, rng: random.Random) -> list[int]:
    """Mix 45% NP + 40% Enveda timsTOF non-NP + 15% other positive spectra."""
    r = rng.random()
    if r < 0.45 and np_idx:
        return np_idx
    if r < 0.85 and env_idx:
        return env_idx
    if other_idx:
        return other_idx
    return np_idx or env_idx or other_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glacier-pkg", default="data/external/glacier_pkg/casmi26-glacier")
    ap.add_argument("--train-parquet", default="data/train.parquet")
    ap.add_argument("--structs-parquet", default="data/external/panel_benchmark/casmi26-identity-disjoint-validation-folds/structures.parquet")
    ap.add_argument("--np-parquet", default="data/external/np_knowledge_table/natural_products.parquet")
    ap.add_argument("--cache-dir", default="runs/cache_glacier_5090")
    ap.add_argument("--val-fold", type=int, default=1)
    ap.add_argument("--compare-ckpt", default="")
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--out-dir", default="runs/glacier_5090_fold1")
    ap.add_argument("--ckpt-name", default="glacier_5090_fold1.pt")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--swa-start-epoch", type=int, default=12)
    ap.add_argument("--steps-per-epoch", type=int, default=380)
    ap.add_argument("--batch-queries", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--n-decoys", type=int, default=3)
    ap.add_argument("--max-specs-per-mol", type=int, default=16)
    ap.add_argument("--max-heavy-atoms", type=int, default=60)
    ap.add_argument("--max-targ-peaks", type=int, default=128)
    ap.add_argument("--val-groups", type=int, default=500)
    ap.add_argument("--lr-graphormer", type=float, default=2.0e-5)
    ap.add_argument("--lr-inten", type=float, default=1.0e-4)
    ap.add_argument("--weight-decay", type=float, default=1.0e-4)
    ap.add_argument("--contr-weight", type=float, default=0.40)
    ap.add_argument("--contr-tau", type=float, default=0.10)
    ap.add_argument("--cos-weight", type=float, default=0.25)
    ap.add_argument("--hard-time-limit-s", type=float, default=5400.0)
    ap.add_argument("--cache-only", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gl_pkg, gl_runner = setup_local_glacier_env(args.glacier_pkg)

    if args.cache_only:
        prepare_data_streaming(
            gl_runner=gl_runner,
            train_parquet=args.train_parquet,
            structs_parquet=args.structs_parquet,
            np_parquet=args.np_parquet,
            cache_dir=args.cache_dir,
            val_fold=args.val_fold,
            max_heavy_atoms=args.max_heavy_atoms,
            max_specs_per_mol=args.max_specs_per_mol,
            max_targ_peaks=args.max_targ_peaks,
            val_groups_n=args.val_groups,
            seed=20261203,
        )
        print("[GL5090] CACHE-ONLY DONE", flush=True)
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    from ms_pred.glacier import joint_model as gl_jm, dataset as gl_ds
    base_ckpt_p = os.path.join(gl_pkg, "ckpt", "glacier.pt")
    raw_ckpt = torch.load(base_ckpt_p, map_location="cpu", weights_only=True)
    base_hp = {k: v for k, v in dict(raw_ckpt["hyper_parameters"]).items() if not str(k).startswith("_")}
    notes = gl_runner._align_onehot_tables(raw_ckpt["state_dict"])
    model = gl_jm.JointModel(**base_hp)
    model.load_state_dict(raw_ckpt["state_dict"], strict=True)
    model = model.to(device)
    print(f"[GL5090] Loaded pretrained GLACIER: {sum(p.numel() for p in model.parameters()):,} params | {notes}", flush=True)

    data = prepare_data_streaming(
        gl_runner=gl_runner,
        train_parquet=args.train_parquet,
        structs_parquet=args.structs_parquet,
        np_parquet=args.np_parquet,
        cache_dir=args.cache_dir,
        val_fold=args.val_fold,
        max_heavy_atoms=args.max_heavy_atoms,
        max_specs_per_mol=args.max_specs_per_mol,
        max_targ_peaks=args.max_targ_peaks,
        val_groups_n=args.val_groups,
        seed=20261203,  # fixed val benchmark seed for apples-to-apples comparison
    )
    train_records = data["train_records"]
    np_idx = data["np_idx"]
    env_idx = data["env_idx"]
    other_idx = data["other_idx"]
    train_by_formula = data["train_by_formula"]
    val_groups = data["val_groups"]
    audit = data["audit"]

    ep0_metrics = evaluate_val_isomers(model, gl_runner, val_groups, device) if val_groups else {}
    if ep0_metrics:
        print(f"[GL5090] EPOCH 0 (PRETRAINED GLACIER): {ep0_metrics}", flush=True)

    compare_metrics = {}
    if args.compare_ckpt and os.path.isfile(args.compare_ckpt) and val_groups:
        cmp_raw = torch.load(args.compare_ckpt, map_location="cpu", weights_only=True)
        cmp_hp = {k: v for k, v in dict(cmp_raw["hyper_parameters"]).items() if not str(k).startswith("_")}
        cmp_m = gl_jm.JointModel(**cmp_hp)
        cmp_m.load_state_dict(cmp_raw["state_dict"], strict=True)
        cmp_m = cmp_m.to(device)
        compare_metrics = evaluate_val_isomers(cmp_m, gl_runner, val_groups, device)
        print(f"[GL5090] COMPARE CKPT ({args.compare_ckpt}): {compare_metrics}", flush=True)
        del cmp_m, cmp_raw
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    graph_params, inten_params, frozen_n = [], [], 0
    for name, p in model.named_parameters():
        if any(name.startswith(k) for k in ("fragment_decoder", "fragment_encoder", "frag_card_mapper")):
            p.requires_grad = False
            frozen_n += p.numel()
        else:
            p.requires_grad = True
            if any(name.startswith(k) for k in ("root_module", "adduct_embedder", "instrument_embedder", "collision_embed")):
                graph_params.append(p)
            else:
                inten_params.append(p)
    print(
        f"[GL5090] Trainable params: graph={sum(p.numel() for p in graph_params):,}, "
        f"inten={sum(p.numel() for p in inten_params):,}, frozen_bp={frozen_n:,}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": graph_params, "lr": args.lr_graphormer, "weight_decay": args.weight_decay},
            {"params": inten_params, "lr": args.lr_inten, "weight_decay": args.weight_decay},
        ]
    )
    total_opt_steps = args.epochs * args.steps_per_epoch
    warmup_steps = 150

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    fz_train = gl_runner.Featurizer(model, cache=512)
    collate = gl_ds.IntenDataset.collate_fn
    rng = random.Random(args.seed)

    best_mrr = ep0_metrics.get("val_isomer_mrr", -1.0)
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    swa_sd = None
    swa_n = 0
    history = [{"epoch": 0, **ep0_metrics}] if ep0_metrics else []

    for ep in range(1, args.epochs + 1):
        if time.time() - t_start > args.hard_time_limit_s:
            print(f"[GL5090] Hit time guard at epoch {ep}; stopping early.", flush=True)
            break
        model.train()
        t_ep = time.time()
        loss_spec_acc, loss_rank_acc, n_ok_steps = 0.0, 0.0, 0
        opt.zero_grad(set_to_none=True)

        for step_i in range(args.steps_per_epoch):
            step_spec_l, step_rank_l, valid_acc = 0.0, 0.0, 0
            for _ in range(args.grad_accum):
                q_items, d_items, q_peaks, d_counts = [], [], [], []
                for _ in range(args.batch_queries):
                    pool = sample_train_pool(np_idx, env_idx, other_idx, rng)
                    rec = train_records[rng.choice(pool)]
                    ik, csmi, form, is_np, is_env, ad, ce, instr, prec, peaks = rec
                    iso_pool = [ds for dk, ds in train_by_formula.get(form, ()) if dk != ik]
                    try:
                        qi = fz_train.item(csmi, ad, ce, instr)
                    except Exception:
                        continue
                    decs = []
                    if iso_pool:
                        sample_cand = rng.sample(iso_pool, min(len(iso_pool), args.n_decoys + 3))
                        for ds in sample_cand:
                            try:
                                decs.append(fz_train.item(ds, ad, ce, instr))
                            except Exception:
                                continue
                            if len(decs) >= args.n_decoys:
                                break
                    q_items.append(qi)
                    q_peaks.append(peaks)
                    d_items.extend(decs)
                    d_counts.append(len(decs))

                if len(q_items) < 2:
                    continue
                try:
                    q_batch = gl_runner._batch_to_device(collate(q_items), device)
                    t_spec = pad_targets(q_peaks, device)
                    q_pred = model.forward(
                        q_batch["graphormer_input"], q_batch["num_atoms"], q_batch["adducts"], q_batch["collision_engs"],
                        root_form_vecs=q_batch["root_form_vecs"], masses=q_batch["masses"],
                        adduct_mass_shifts=q_batch["adduct_mass_shifts"], atom_form_vecs=q_batch["atom_form_vecs"],
                        adj_matrices=q_batch["adj_matrices"], atom_hs=q_batch["atom_hs"], total_hs=q_batch["total_hs"],
                        instruments=q_batch["instruments"] if model.embed_instrument else None,
                        include_magma=False, is_decoy=True,
                    )
                    q_out = q_pred["inten_pred_end_to_end"]["output"]
                    l_ent_q = model.entropy_loss_sparse(q_out, t_spec)["loss"]
                    l_cos_q = model.cos_loss_sparse(q_out, t_spec)["loss"]
                    l_spec = (1.0 - args.cos_weight) * l_ent_q.mean() + args.cos_weight * l_cos_q.mean()

                    l_rank = torch.tensor(0.0, device=device)
                    if d_items:
                        d_batch = gl_runner._batch_to_device(collate(d_items), device)
                        d_pred = model.forward(
                            d_batch["graphormer_input"], d_batch["num_atoms"], d_batch["adducts"], d_batch["collision_engs"],
                            root_form_vecs=d_batch["root_form_vecs"], masses=d_batch["masses"],
                            adduct_mass_shifts=d_batch["adduct_mass_shifts"], atom_form_vecs=d_batch["atom_form_vecs"],
                            adj_matrices=d_batch["adj_matrices"], atom_hs=d_batch["atom_hs"], total_hs=d_batch["total_hs"],
                            instruments=d_batch["instruments"] if model.embed_instrument else None,
                            include_magma=False, is_decoy=True,
                        )
                        d_out = d_pred["inten_pred_end_to_end"]["output"]
                        rep_idx = torch.tensor(
                            [qi_i for qi_i, cnt in enumerate(d_counts) for _ in range(cnt)],
                            device=device, dtype=torch.long,
                        )
                        l_ent_d = model.entropy_loss_sparse(d_out, t_spec[rep_idx])["loss"]
                        rank_terms = []
                        off = 0
                        for qi_i, cnt in enumerate(d_counts):
                            if cnt > 0:
                                group_l = torch.cat([l_ent_q[qi_i:qi_i + 1], l_ent_d[off:off + cnt]], dim=0)
                                logits = (-group_l / args.contr_tau).unsqueeze(0)
                                rank_terms.append(F.cross_entropy(logits, torch.zeros(1, device=device, dtype=torch.long)))
                                off += cnt
                        if rank_terms:
                            l_rank = torch.stack(rank_terms).mean()

                    loss = (l_spec + args.contr_weight * l_rank) / args.grad_accum
                    if torch.isfinite(loss):
                        loss.backward()
                        step_spec_l += float(l_spec.item())
                        step_rank_l += float(l_rank.item())
                        valid_acc += 1
                except RuntimeError as re_err:
                    if "out of memory" in str(re_err).lower():
                        torch.cuda.empty_cache()
                        continue
                    raise

            if valid_acc > 0:
                torch.nn.utils.clip_grad_norm_(graph_params + inten_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                loss_spec_acc += step_spec_l / valid_acc
                loss_rank_acc += step_rank_l / valid_acc
                n_ok_steps += 1
            if (step_i + 1) % 95 == 0 and n_ok_steps > 0:
                print(
                    f"  ep {ep:02d} step {step_i+1}/{args.steps_per_epoch} | "
                    f"spec={loss_spec_acc/n_ok_steps:.4f} rank={loss_rank_acc/n_ok_steps:.4f} "
                    f"lr={sched.get_last_lr()[1]:.2e} ({time.time()-t_ep:.0f}s)",
                    flush=True,
                )

        ev = evaluate_val_isomers(model, gl_runner, val_groups, device) if val_groups else {}
        row = {
            "epoch": ep,
            "train_spec_loss": round(loss_spec_acc / max(1, n_ok_steps), 5),
            "train_rank_loss": round(loss_rank_acc / max(1, n_ok_steps), 5),
            **ev,
            "elapsed_s": round(time.time() - t_start, 1),
        }
        history.append(row)
        print(f"[GL5090] EPOCH {ep:02d}: {row}", flush=True)

        if ev and ev["val_isomer_mrr"] > best_mrr:
            best_mrr = ev["val_isomer_mrr"]
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif not ev:
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep >= args.swa_start_epoch:
            cur_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if swa_sd is None:
                swa_sd = cur_sd
            else:
                for k in swa_sd:
                    if swa_sd[k].is_floating_point():
                        swa_sd[k] = (swa_sd[k] * swa_n + cur_sd[k]) / (swa_n + 1)
            swa_n += 1
        gc.collect()

    winner = "best"
    final_sd = best_sd
    best_metrics = {}
    swa_metrics = {}
    if val_groups:
        model.load_state_dict(best_sd, strict=True)
        best_metrics = evaluate_val_isomers(model, gl_runner, val_groups, device)
        final_metrics = best_metrics
        if swa_sd is not None and swa_n >= 2:
            model.load_state_dict(swa_sd, strict=True)
            swa_metrics = evaluate_val_isomers(model, gl_runner, val_groups, device)
            print(f"[GL5090] FINAL COMPARE | BEST={best_metrics} | SWA({swa_n})={swa_metrics}", flush=True)
            if swa_metrics["val_isomer_mrr"] >= best_metrics["val_isomer_mrr"]:
                winner = "swa"
                final_sd = swa_sd
                final_metrics = swa_metrics
    else:
        if swa_sd is not None and swa_n >= 1:
            winner = f"swa({swa_n})"
            final_sd = swa_sd
        else:
            winner = "last"
        final_metrics = {}

    # Save drop-in checkpoint BEFORE reload check / post-eval
    ckpt_out = out_dir / args.ckpt_name
    torch.save({"state_dict": final_sd, "hyper_parameters": base_hp}, ckpt_out)
    mb = ckpt_out.stat().st_size / 1e6

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    m_ver = gl_runner.load_model(gl_pkg, torch.device("cpu"), gl_runner.Log(quiet=True), ckpt=str(ckpt_out))
    del m_ver
    print(f"[GL5090] DROP-IN RELOAD VERIFIED OK: {ckpt_out} ({mb:.2f} MB) | winner={winner}", flush=True)

    result = {
        "args": vars(args),
        "audit": audit,
        "epoch0_pretrained": ep0_metrics,
        "compare_ckpt_metrics": compare_metrics,
        "best_metrics": best_metrics,
        "swa_metrics": swa_metrics,
        "winner": winner,
        "final_metrics": final_metrics,
        "history": history,
        "checkpoint_mb": round(mb, 2),
        "runtime_s": round(time.time() - t_start, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[GL5090] DONE in {result['runtime_s']:.1f}s -> {ckpt_out}", flush=True)


if __name__ == "__main__":
    main()
