"""Pillar P3: Train `timsTOF-Native` Pos+Neg Hard-Isomer Contrastive Dual-Encoder (`MS2-CLIP`).

Imports shared featurization & model architecture directly from `mslab.neural_timstof`
for 100% training-serving parity. Zero NIST rows enforced; strict `fold_identity != 0` split.
"""
from __future__ import annotations

import collections
import glob
import json
import math
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 20261205
TRAIN_CFG: dict[str, Any] = {
    "version": "ms2clip_timstof_posneg_fold0_v1",
    "val_fold": 0,
    "batch_queries": 128,
    "n_iso_decoys": 11,
    "steps_per_epoch": 500,
    "epochs": 14,
    "swa_start_epoch": 10,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "hard_iso_weight": 0.65,
    "neg_sample_prob": 0.35,
    "enveda_sample_prob": 0.70,
    "hard_time_limit_s": 3.0 * 3600,
    "out_dir": "/kaggle/working/ms2clip_timstof_fold0",
}


def find_input(pattern: str) -> Path:
    hits = sorted(Path("/kaggle/input").rglob(pattern), key=lambda p: len(str(p)))
    assert hits, f"Input not found: {pattern}"
    return hits[0]


def ensure_rdkit() -> None:
    try:
        import rdkit  # noqa: F401
    except ImportError:
        py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        whls = [w for w in glob.glob("/kaggle/input/**/rdkit-*.whl", recursive=True) if py_tag in os.path.basename(w)]
        if not whls:
            whls = glob.glob("/kaggle/input/**/rdkit-*.whl", recursive=True)
        assert whls, "No offline rdkit wheel found"
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whls[0]], text=True)
        assert r.returncode == 0, "Failed to install offline rdkit wheel"


def main() -> None:
    ensure_rdkit()
    if "/kaggle/working" not in sys.path and Path("/kaggle/working/mslab").exists():
        sys.path.insert(0, "/kaggle/working")

    import torch
    import torch.nn.functional as F
    from mslab.neural_timstof import (
        ADDUCT_TO_ID,
        ADDUCT_VOCAB,
        INSTR_VOCAB,
        MS2CLIP_CFG,
        build_ms2clip_model,
        clean_peaks,
        encode_peak_tensor,
        featurize_mol_vector,
        instr_id,
        parse_ce,
    )

    t_start = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    out_dir = Path(TRAIN_CFG["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_p = find_input("train.parquet")
    folds_p = find_input("casmi26-identity-disjoint-validation-folds/**/spectra_folds.parquet")
    struct_p = find_input("casmi26-identity-disjoint-validation-folds/**/structures.parquet")

    print("[P3] Loading structures & computing multi-scale structural matrix...", flush=True)
    st = pd.read_parquet(struct_p, columns=["inchikey14", "smiles", "formula", "fold_identity"])
    st["ik14"] = st["inchikey14"].astype(str)
    st_unique = st.drop_duplicates("ik14").reset_index(drop=True)
    smis = st_unique["smiles"].astype(str).tolist()
    with mp.Pool(processes=min(4, os.cpu_count() or 2)) as pool:
        vecs = pool.map(featurize_mol_vector, smis, chunksize=512)

    ik_to_row: dict[str, int] = {}
    valid_vecs, valid_forms = [], []
    train_by_formula: dict[str, list[int]] = collections.defaultdict(list)
    pool_by_formula: dict[str, list[int]] = collections.defaultdict(list)

    for r, v in zip(st_unique.itertuples(index=False), vecs):
        if v is None:
            continue
        idx = len(valid_vecs)
        ik_to_row[r.ik14] = idx
        valid_vecs.append(v)
        valid_forms.append(str(r.formula))
        pool_by_formula[str(r.formula)].append(idx)
        if int(r.fold_identity) != TRAIN_CFG["val_fold"]:
            train_by_formula[str(r.formula)].append(idx)

    mol_matrix = np.stack(valid_vecs, axis=0)
    print(f"[P3] Featurized {len(mol_matrix):,} structures in {time.time()-t_start:.1f}s", flush=True)

    f_arr = pd.read_parquet(folds_p, columns=["fold_identity"])["fold_identity"].to_numpy()
    cols = [
        "ingest_lib", "inchikey14", "ionization_mode", "instrument_type", "adduct",
        "precursor_mz", "collision_energy_ev", "collision_energy_orig", "ms2_mzs", "ms2_normalized_intensities",
    ]
    df = pd.read_parquet(train_p, columns=cols)
    assert len(df) == len(f_arr)
    df["fold_identity"] = f_arr
    if "ingest_lib" in df.columns:
        nist_n = int(df["ingest_lib"].astype(str).str.lower().str.contains("nist", na=False).sum())
        assert nist_n == 0, f"NIST detected: {nist_n}"

    df = df[df["inchikey14"].astype(str).isin(ik_to_row)].copy()
    df = df.groupby(["inchikey14", "adduct"], sort=False).head(8).reset_index(drop=True)

    train_buckets: dict[str, list] = {"env_pos": [], "env_neg": [], "other_pos": [], "other_neg": []}
    val_by_mol: dict[int, list] = collections.defaultdict(list)
    for r in df.itertuples(index=False):
        m_idx = ik_to_row[str(r.inchikey14)]
        prec = float(r.precursor_mz)
        pks = clean_peaks(r.ms2_mzs, r.ms2_normalized_intensities, prec, max_peaks=MS2CLIP_CFG["max_peaks"])
        if pks is None:
            continue
        mode_i = 1 if "neg" in str(r.ionization_mode).lower() else 0
        ad_i = ADDUCT_TO_ID.get(str(r.adduct).strip(), 0)
        in_i = instr_id(r.instrument_type)
        ce_f = parse_ce(r.collision_energy_ev, r.collision_energy_orig)
        rec = (m_idx, ad_i, mode_i, in_i, ce_f, prec, pks)
        if int(r.fold_identity) != TRAIN_CFG["val_fold"]:
            is_env = "enveda" in str(r.ingest_lib).lower()
            key = f"{'env' if is_env else 'other'}_{'neg' if mode_i == 1 else 'pos'}"
            train_buckets[key].append(rec)
        elif "enveda" in str(r.ingest_lib).lower():
            val_by_mol[m_idx].append(rec)
    del df

    rng = random.Random(SEED)
    val_mols = sorted(val_by_mol.keys())
    rng.shuffle(val_mols)
    val_groups = []
    for m_idx in val_mols:
        form = valid_forms[m_idx]
        iso = [d for d in pool_by_formula[form] if d != m_idx]
        if not iso:
            continue
        rng.shuffle(iso)
        cands = [m_idx] + iso[:15]
        recs = val_by_mol[m_idx][:4]
        has_neg = any(rc[2] == 1 for rc in recs)
        val_groups.append((m_idx, has_neg, recs, cands))
        if len(val_groups) >= 1000:
            break

    print(
        f"[P3] Buckets={{k:len(v) for k,v in train_buckets.items()}} | val_groups={len(val_groups)} "
        f"(has_neg={sum(g[1] for g in val_groups)})",
        flush=True,
    )

    model = build_ms2clip_model(MS2CLIP_CFG).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN_CFG["lr"], weight_decay=TRAIN_CFG["weight_decay"])
    total_steps = TRAIN_CFG["epochs"] * TRAIN_CFG["steps_per_epoch"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    def sample_rec():
        use_env = rng.random() < TRAIN_CFG["enveda_sample_prob"]
        use_neg = rng.random() < TRAIN_CFG["neg_sample_prob"]
        key = f"{'env' if use_env else 'other'}_{'neg' if use_neg else 'pos'}"
        b = train_buckets[key] or train_buckets["env_pos"]
        return b[rng.randrange(len(b))]

    @torch.no_grad()
    def eval_val() -> dict[str, float]:
        model.eval()
        mrr_all, mrr_pos, mrr_neg, r1_all, r1_neg = [], [], [], [], []
        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            for m_idx, has_neg, recs, cands in val_groups:
                pks_l = [rc[6] for rc in recs]
                precs = np.array([rc[5] for rc in recs], dtype=np.float32)
                pk_f, pk_m = encode_peak_tensor(pks_l, precs, MS2CLIP_CFG["max_peaks"])
                cond = model.encode_cond(
                    torch.tensor([rc[1] for rc in recs], device=device, dtype=torch.long),
                    torch.tensor([rc[2] for rc in recs], device=device, dtype=torch.long),
                    torch.tensor([rc[3] for rc in recs], device=device, dtype=torch.long),
                    torch.tensor([rc[4] for rc in recs], device=device, dtype=torch.float32),
                )
                z_sp = model.encode_spec(pk_f.to(device), pk_m.to(device), cond)
                fp_c = torch.from_numpy(mol_matrix[cands].astype(np.float32)).to(device)
                sims = np.zeros(len(cands), dtype=np.float64)
                for s_i in range(len(recs)):
                    z_m = model.encode_mol(fp_c, cond[s_i : s_i + 1].expand(len(cands), -1))
                    sims += (z_m @ z_sp[s_i]).float().cpu().numpy()
                sims /= len(recs)
                rank = 1 + int(np.sum(sims[1:] >= sims[0]))
                rr = 1.0 / rank
                mrr_all.append(rr)
                r1_all.append(float(rank == 1))
                (mrr_neg if has_neg else mrr_pos).append(rr)
                if has_neg:
                    r1_neg.append(float(rank == 1))
        return {
            "val_mrr_all": round(float(np.mean(mrr_all)), 5),
            "val_r1_all": round(float(np.mean(r1_all)), 5),
            "val_mrr_pos": round(float(np.mean(mrr_pos)) if mrr_pos else 0.0, 5),
            "val_mrr_neg": round(float(np.mean(mrr_neg)) if mrr_neg else 0.0, 5),
            "val_r1_neg": round(float(np.mean(r1_neg)) if r1_neg else 0.0, 5),
        }

    best_mrr, best_sd = 0.0, None
    swa_sd, swa_n = None, 0
    for ep in range(1, TRAIN_CFG["epochs"] + 1):
        if time.time() - t_start > TRAIN_CFG["hard_time_limit_s"]:
            break
        model.train()
        loss_sum = 0.0
        for st_i in range(TRAIN_CFG["steps_per_epoch"]):
            batch = [sample_rec() for _ in range(TRAIN_CFG["batch_queries"])]
            q_mols = [b[0] for b in batch]
            ad_t = torch.tensor([b[1] for b in batch], device=device, dtype=torch.long)
            mo_t = torch.tensor([b[2] for b in batch], device=device, dtype=torch.long)
            in_t = torch.tensor([b[3] for b in batch], device=device, dtype=torch.long)
            ce_t = torch.tensor([b[4] for b in batch], device=device, dtype=torch.float32)
            precs = np.array([b[5] for b in batch], dtype=np.float32)
            pk_f, pk_m = encode_peak_tensor([b[6] for b in batch], precs, MS2CLIP_CFG["max_peaks"])

            hard_idx = []
            for m_idx in q_mols:
                iso = [d for d in train_by_formula[valid_forms[m_idx]] if d != m_idx]
                picks = [iso[rng.randrange(len(iso))] for _ in range(TRAIN_CFG["n_iso_decoys"])] if iso else [m_idx] * TRAIN_CFG["n_iso_decoys"]
                hard_idx.extend([m_idx] + picks)
            k_iso = 1 + TRAIN_CFG["n_iso_decoys"]
            fp_q = torch.from_numpy(mol_matrix[q_mols].astype(np.float32)).to(device)
            fp_h = torch.from_numpy(mol_matrix[hard_idx].astype(np.float32)).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                cond = model.encode_cond(ad_t, mo_t, in_t, ce_t)
                z_sp = model.encode_spec(pk_f.to(device), pk_m.to(device), cond)
                z_m_q = model.encode_mol(fp_q, cond)
                scale = model.logit_scale.clamp(max=math.log(100.0)).exp()
                logits_g = scale * (z_sp @ z_m_q.T)
                labels_g = torch.arange(len(q_mols), device=device)
                l_clip = 0.5 * (F.cross_entropy(logits_g, labels_g) + F.cross_entropy(logits_g.T, labels_g))

                cond_rep = cond.unsqueeze(1).expand(-1, k_iso, -1).reshape(-1, cond.size(-1))
                z_m_h = model.encode_mol(fp_h, cond_rep).view(len(q_mols), k_iso, -1)
                logits_h = scale * torch.einsum("bd,bkd->bk", z_sp, z_m_h)
                l_hard = F.cross_entropy(logits_h, torch.zeros(len(q_mols), device=device, dtype=torch.long))
                loss = l_clip + TRAIN_CFG["hard_iso_weight"] * l_hard

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += float(loss.item())

        ev = eval_val()
        print(f"[P3 ep {ep:02d}] loss={loss_sum/TRAIN_CFG['steps_per_epoch']:.4f} | {ev} | elapsed={time.time()-t_start:.0f}s", flush=True)
        if ev["val_mrr_all"] > best_mrr:
            best_mrr = ev["val_mrr_all"]
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep >= TRAIN_CFG["swa_start_epoch"]:
            cur = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if swa_sd is None:
                swa_sd = cur
            else:
                for k in swa_sd:
                    if swa_sd[k].is_floating_point():
                        swa_sd[k] = (swa_sd[k] * swa_n + cur[k]) / (swa_n + 1)
            swa_n += 1

    final_sd = swa_sd if (swa_sd is not None and swa_n >= 2) else best_sd
    ckpt_path = out_dir / "ms2clip_timstof_fold0.pt"
    torch.save(
        {"state_dict": final_sd, "cfg": MS2CLIP_CFG, "train_cfg": TRAIN_CFG, "adduct_vocab": ADDUCT_VOCAB, "instr_vocab": INSTR_VOCAB},
        ckpt_path,
    )
    (out_dir / "p3_summary.json").write_text(json.dumps({"best_mrr": best_mrr, "runtime_s": round(time.time() - t_start, 1)}, indent=2), encoding="utf-8")
    print(f"[P3] Saved checkpoint -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
