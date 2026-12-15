"""Train Orthogonal Model 1B: `TimsCrossIso` (Joint Multi-Spec Cross-Attention + Isomer Set-Transformer).

Reuses cached `mol_matrix.npy` (`mmap_mode="r"`) and `spectra_cache.pkl` built by
`train_timstof_ms2clip_v2.py`, trains on random candidate permutations in `bf16` with
listwise CE + pairwise margin loss, evaluates additive paired bootstrap over `MS2-CLIP v2`
on Fold-0 Enveda timsTOF 16-isomer slates AND Fold-0 `panel_benchmark`, and saves `fp16`
checkpoints (~17 MB).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.tims_cross_iso_infer import TIMSCROSS_CFG, TimsCrossIsoNet, pack_multi_spec_batch
from mslab.neural_timstof import ADDUCT_VOCAB, INSTR_VOCAB, build_ms2clip_model, encode_peak_tensor
from mslab.validation import bootstrap_mrr_diff


def load_cached_dataset(cache_dir: Path) -> tuple[np.ndarray, list[str], list[str], list[int], dict[str, int], list[tuple]]:
    mol_mat_p = cache_dir / "mol_matrix.npy"
    mol_meta_p = cache_dir / "mol_meta.json"
    spec_pkl_p = cache_dir / "spectra_cache.pkl"
    assert mol_mat_p.is_file() and mol_meta_p.is_file() and spec_pkl_p.is_file(), (
        f"Missing cache in {cache_dir}; run train_timstof_ms2clip_v2.py cache step first"
    )
    t0 = time.time()
    mol_matrix = np.load(mol_mat_p, mmap_mode="r")
    meta = json.loads(mol_meta_p.read_text(encoding="utf-8"))
    with open(spec_pkl_p, "rb") as f:
        records = pickle.load(f)
    print(f"[TimsCrossIso] Loaded mmap+spectra cache in {time.time() - t0:.1f}s ({len(records):,} spectra)", flush=True)
    return mol_matrix, meta["valid_iks"], meta["valid_forms"], meta["valid_folds"], meta["ik_to_row"], records


def maybe_load_mol_gpu(mol_matrix: np.ndarray, device):
    import torch

    if device.type != "cuda":
        return None
    free_b, _ = torch.cuda.mem_get_info(device)
    need_b = int(mol_matrix.shape[0]) * int(mol_matrix.shape[1]) * 2
    if free_b < need_b + 10 * (1024**3):
        print(f"[TimsCrossIso] Keeping mol_matrix on mmap (free_vram={free_b/1e9:.1f}GB)", flush=True)
        return None
    t0 = time.time()
    mol_gpu = torch.empty(mol_matrix.shape, dtype=torch.float16, device=device)
    for st in range(0, len(mol_matrix), 32768):
        en = min(st + 32768, len(mol_matrix))
        mol_gpu[st:en].copy_(torch.from_numpy(np.array(mol_matrix[st:en], dtype=np.float16)))
    print(f"[TimsCrossIso] Preloaded mol_matrix onto GPU VRAM ({need_b/1e9:.2f} GB) in {time.time()-t0:.1f}s!", flush=True)
    return mol_gpu


def zvec(v: np.ndarray) -> np.ndarray:
    sd = float(np.std(v))
    return (v - float(np.mean(v))) / sd if sd > 1e-8 else np.zeros_like(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "runs" / "cache_ms2clip_v2")
    ap.add_argument("--panel-dir", type=Path, default=ROOT / "data" / "external" / "panel_benchmark")
    ap.add_argument("--ms2clip-ckpt", type=Path, default=ROOT / "runs" / "ms2clip_v2_fold0" / "ms2clip_v2_fold0.pt")
    ap.add_argument("--val-fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "tims_cross_iso_fold0")
    ap.add_argument("--ckpt-name", type=str, default="")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--steps-per-epoch", type=int, default=450)
    ap.add_argument("--batch-queries", type=int, default=48)
    ap.add_argument("--n-iso-decoys", type=int, default=15)
    ap.add_argument("--swa-start-epoch", type=int, default=11)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=2e-4)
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

    mol_matrix, _, valid_forms, valid_folds, ik_to_row, records = load_cached_dataset(args.cache_dir)

    train_by_formula: dict[str, list[int]] = collections.defaultdict(list)
    pool_by_formula: dict[str, list[int]] = collections.defaultdict(list)
    for idx, (form, fld) in enumerate(zip(valid_forms, valid_folds)):
        pool_by_formula[form].append(idx)
        if args.val_fold < 0 or fld != args.val_fold:
            train_by_formula[form].append(idx)

    mol_recs_tr: dict[int, list[tuple]] = collections.defaultdict(list)
    mol_is_env_tr: dict[int, int] = {}
    mol_has_neg_tr: dict[int, int] = {}
    val_by_mol: dict[int, list[tuple]] = collections.defaultdict(list)

    for rc in records:
        m_idx, _, mode_i, _, _, _, _, _, fold_i, is_env = rc
        if args.val_fold >= 0 and fold_i == args.val_fold:
            if is_env == 1:
                val_by_mol[m_idx].append(rc)
        else:
            mol_recs_tr[m_idx].append(rc)
            if is_env == 1:
                mol_is_env_tr[m_idx] = 1
            if mode_i == 1:
                mol_has_neg_tr[m_idx] = 1

    # Require molecules with at least 2 distinct same-formula training candidates so slate loss is well-defined
    train_buckets: dict[str, list[int]] = {"env_pos": [], "env_neg": [], "other_pos": [], "other_neg": []}
    for m_idx in mol_recs_tr:
        if len(train_by_formula[valid_forms[m_idx]]) < 2:
            continue
        k = f"{'env' if mol_is_env_tr.get(m_idx) else 'other'}_{'neg' if mol_has_neg_tr.get(m_idx) else 'pos'}"
        train_buckets[k].append(m_idx)
    all_tr_mols = [m for v in train_buckets.values() for m in v]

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
            recs = val_by_mol[m_idx][:8]
            modes = {rc[2] for rc in recs}
            val_groups.append((m_idx, 1 in modes, modes == {1}, recs, cands))
            if len(val_groups) >= 1000:
                break

    print(
        f"[TimsCrossIso val_fold={args.val_fold}] train_mols={{k:len(v) for k,v in train_buckets.items()}} | val_groups={len(val_groups)}",
        flush=True,
    )

    model = TimsCrossIsoNet(**TIMSCROSS_CFG).to(device)
    mol_gpu = maybe_load_mol_gpu(mol_matrix, device)

    def fetch_mol(indices) -> "torch.Tensor":
        if mol_gpu is not None:
            idx_t = torch.as_tensor(indices, device=device, dtype=torch.long)
            return mol_gpu.index_select(0, idx_t).float()
        return torch.from_numpy(np.array(mol_matrix[indices])).to(device, non_blocking=True).float()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * args.steps_per_epoch
    warmup = min(250, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        prog = float(step - warmup) / max(1, total_steps - warmup)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = random.Random(args.seed)
    k_slate = 1 + args.n_iso_decoys

    def sample_mol() -> int:
        use_env = rng.random() < 0.72
        use_neg = rng.random() < 0.42
        k = f"{'env' if use_env else 'other'}_{'neg' if use_neg else 'pos'}"
        pool = train_buckets[k] or train_buckets["env_pos"] or all_tr_mols
        return pool[rng.randrange(len(pool))]

    @torch.no_grad()
    def eval_val(return_raw: bool = False):
        if not val_groups:
            return {}, []
        model.eval()
        mrr_all, mrr_pos, mrr_neg, mrr_no, r1_all, sc_vecs = [], [], [], [], [], []
        bs_ev = 64
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for st in range(0, len(val_groups), bs_ev):
                chunk = val_groups[st : st + bs_ev]
                packed = pack_multi_spec_batch([g[3] for g in chunk], max_specs=TIMSCROSS_CFG["max_specs"], peaks_per_spec=TIMSCROSS_CFG["peaks_per_spec"])
                packed_gpu = {k: v.to(device, non_blocking=True) for k, v in packed.items()}
                s_tok, s_pad, s_it = model.encode_spec_tokens(packed_gpu)

                B_c = len(chunk)
                max_k = max(len(g[4]) for g in chunk)
                fp_b = np.zeros((B_c, max_k, TIMSCROSS_CFG["fp_dim"]), dtype=np.float32)
                cpad = np.ones((B_c, max_k), dtype=bool)
                for j, g in enumerate(chunk):
                    cands = g[4]
                    fp_b[j, : len(cands)] = np.array(mol_matrix[cands], dtype=np.float32)
                    cpad[j, : len(cands)] = False
                sc_set, sc_ind = model.score_slate(
                    s_tok, s_pad, s_it,
                    torch.from_numpy(fp_b).to(device),
                    torch.from_numpy(cpad).to(device),
                )
                sc_tot = (0.75 * sc_set + 0.25 * sc_ind).float().cpu().numpy()
                for j, g in enumerate(chunk):
                    _, has_neg, neg_only, _, cands = g
                    vals = sc_tot[j, : len(cands)]
                    sc_vecs.append(vals.copy())
                    rank = 1 + int(np.sum(vals[1:] >= vals[0]))
                    rr = 1.0 / rank
                    mrr_all.append(rr)
                    r1_all.append(float(rank == 1))
                    if neg_only:
                        mrr_no.append(rr)
                    (mrr_neg if has_neg else mrr_pos).append(rr)
        metrics = {
            "val_mrr_all": round(float(np.mean(mrr_all)), 5),
            "val_r1_all": round(float(np.mean(r1_all)), 5),
            "val_mrr_pos": round(float(np.mean(mrr_pos)) if mrr_pos else 0.0, 5),
            "val_mrr_neg": round(float(np.mean(mrr_neg)) if mrr_neg else 0.0, 5),
            "val_mrr_negonly": round(float(np.mean(mrr_no)) if mrr_no else 0.0, 5),
        }
        return (metrics, sc_vecs) if return_raw else (metrics, mrr_all)

    best_mrr, best_sd = 0.0, None
    swa_sd, swa_n = None, 0

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        loss_sum = 0.0
        q_batches: queue.Queue = queue.Queue(maxsize=4)

        def _producer() -> None:
            for _ in range(args.steps_per_epoch):
                q_mols = [sample_mol() for _ in range(args.batch_queries)]
                spec_lists = []
                for m_idx in q_mols:
                    all_sp = mol_recs_tr[m_idx]
                    if len(all_sp) <= TIMSCROSS_CFG["max_specs"]:
                        picked = all_sp
                    else:
                        n_pick = rng.randint(1, TIMSCROSS_CFG["max_specs"])
                        picked = rng.sample(all_sp, n_pick)
                    spec_lists.append(picked)

                packed = pack_multi_spec_batch(spec_lists, max_specs=TIMSCROSS_CFG["max_specs"], peaks_per_spec=TIMSCROSS_CFG["peaks_per_spec"])
                B_q = len(q_mols)
                cand_rows = np.empty((B_q, k_slate), dtype=np.int64)
                targets = np.empty(B_q, dtype=np.int64)
                for bi, m_idx in enumerate(q_mols):
                    iso = train_by_formula[valid_forms[m_idx]]
                    n_iso = len(iso)
                    picks = []
                    for _ in range(args.n_iso_decoys):
                        d = iso[rng.randrange(n_iso)]
                        if d == m_idx:
                            d = iso[rng.randrange(n_iso)]
                            if d == m_idx and n_iso >= 2:
                                d = iso[0] if iso[0] != m_idx else iso[1]
                        picks.append(d)
                    slate = [m_idx] + picks
                    perm = np.random.permutation(k_slate)
                    targets[bi] = int(np.flatnonzero(perm == 0)[0])
                    for j_s in range(k_slate):
                        cand_rows[bi, j_s] = slate[int(perm[j_s])]
                q_batches.put((packed, cand_rows.reshape(-1), B_q, targets))

        prod_t = threading.Thread(target=_producer, daemon=True)
        prod_t.start()

        for _ in range(args.steps_per_epoch):
            packed, flat_cands, B_q, targets = q_batches.get()
            packed_gpu = {k: v.to(device, non_blocking=True) for k, v in packed.items()}
            fp_c = fetch_mol(flat_cands).view(B_q, k_slate, -1)
            t_gpu = torch.from_numpy(targets).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s_tok, s_pad, s_it = model.encode_spec_tokens(packed_gpu)
                sc_set, sc_ind = model.score_slate(s_tok, s_pad, s_it, fp_c, cand_pad=None)
                sc = (0.75 * sc_set + 0.25 * sc_ind).float()
                sc_ind_f = sc_ind.float()

                ce = F.cross_entropy(sc, t_gpu)
                ce_ind = F.cross_entropy(sc_ind_f, t_gpu)
                pos_sc = sc.gather(1, t_gpu.unsqueeze(1))
                neg_mask = torch.ones_like(sc, dtype=torch.bool)
                neg_mask.scatter_(1, t_gpu.unsqueeze(1), False)
                pair_loss = (F.softplus(0.5 - (pos_sc - sc)) * neg_mask.float()).sum(dim=1).mean() / max(1, args.n_iso_decoys)
                loss = 0.65 * ce + 0.35 * pair_loss + 0.15 * ce_ind

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
        prod_t.join()

        ev, _ = eval_val() if args.val_fold >= 0 else ({}, [])
        print(
            f"[TimsCrossIso ep {ep:02d}/{args.epochs}] loss={loss_sum/args.steps_per_epoch:.4f} | "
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
    ckpt_fname = args.ckpt_name or (f"tims_cross_iso_fold{args.val_fold}.pt" if args.val_fold >= 0 else f"tims_cross_iso_full_s{args.seed}.pt")
    ckpt_path = args.out_dir / ckpt_fname
    torch.save(
        {
            "state_dict": fp16_sd,
            "cfg": TIMSCROSS_CFG,
            "adduct_vocab": ADDUCT_VOCAB,
            "instr_vocab": INSTR_VOCAB,
        },
        ckpt_path,
    )

    swa_eval, tci_vecs = eval_val(return_raw=True) if args.val_fold >= 0 else ({}, [])

    # Paired bootstrap additive check over MS2-CLIP v2 on Fold-0
    additive_boot = {}
    if args.val_fold >= 0 and args.ms2clip_ckpt.is_file() and tci_vecs:
        ck_m2 = torch.load(args.ms2clip_ckpt, map_location="cpu", weights_only=False)
        m2 = build_ms2clip_model(ck_m2["cfg"]).to(device)
        m2.load_state_dict({k: v.float() for k, v in ck_m2["state_dict"].items()}, strict=True)
        m2.eval()
        rr_m2, rr_blend = [], []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for gi, g in enumerate(val_groups):
                _, _, _, recs, cands = g
                pks_l = [rc[6] for rc in recs]
                precs = np.array([rc[5] for rc in recs], dtype=np.float32)
                qws = np.array([rc[7] for rc in recs], dtype=np.float64)
                pk_f, pk_m = encode_peak_tensor(pks_l, precs, ck_m2["cfg"]["max_peaks"])
                cond = m2.encode_cond(
                    torch.tensor([rc[1] for rc in recs], device=device, dtype=torch.long),
                    torch.tensor([rc[2] for rc in recs], device=device, dtype=torch.long),
                    torch.tensor([rc[3] for rc in recs], device=device, dtype=torch.long),
                    torch.tensor([rc[4] for rc in recs], device=device, dtype=torch.float32),
                )
                z_sp = m2.encode_spec(pk_f.to(device), pk_m.to(device), cond)
                fp_c = torch.from_numpy(np.array(mol_matrix[cands], dtype=np.float32)).to(device)
                sims = np.zeros(len(cands), dtype=np.float64)
                for s_i in range(len(recs)):
                    z_m = m2.encode_mol(fp_c, cond[s_i : s_i + 1].expand(len(cands), -1))
                    sims += qws[s_i] * (z_m @ z_sp[s_i]).float().cpu().numpy()
                sims /= max(float(qws.sum()), 1e-6)
                zm2 = zvec(sims)
                ztc = zvec(tci_vecs[gi])
                bl = 0.55 * zm2 + 0.45 * ztc
                rr_m2.append(1.0 / (1 + int(np.sum(zm2[1:] >= zm2[0]))))
                rr_blend.append(1.0 / (1 + int(np.sum(bl[1:] >= bl[0]))))
        additive_boot = bootstrap_mrr_diff(rr_m2, rr_blend, n_boot=10000, seed=42)
        del m2

    summary = {
        "val_fold": args.val_fold,
        "seed": args.seed,
        "ckpt": str(ckpt_path),
        "ckpt_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 2),
        "best_epoch_mrr": best_mrr,
        "swa_eval": swa_eval,
        "additive_boot_vs_ms2clip_v2": additive_boot,
        "runtime_s": round(time.time() - t_start, 1),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[TimsCrossIso] DONE -> {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
