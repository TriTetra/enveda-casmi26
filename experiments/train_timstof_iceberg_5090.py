"""Wave-2C: Fine-tune ICEBERG `IntenGNN` (3.43M params, binned cosine + weighted entropy) on RTX 5090.

Keeps `FragGNN` (`gen.pt`) frozen for DAG bond-cleavage enumeration and fine-tunes `IntenGNN` (`inten.pt`)
end-to-end on Enveda timsTOF + NP spectra (reusing `runs/cache_glacier_5090/*.pkl`, ZERO NIST data).
Saves a strict drop-in checkpoint compatible with `ice_runner.load_model` / `_stg/ckpt/inten.pt`.
"""
from __future__ import annotations

import argparse
import collections
import importlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import shutil
import sys
import tempfile
import time
import types
import warnings

import numpy as np
import torch
import torch.nn.functional as F


def setup_local_iceberg_env(ice_pkg: str, site_dir: str = ""):
    """Wire local casmi26-iceberg package (shim + src + gl_site) without /kaggle/input."""
    ice_pkg = os.path.abspath(ice_pkg)
    if not site_dir:
        cand_site = os.path.abspath(os.path.join(ice_pkg, "..", "..", "gl_site"))
        if os.path.isdir(cand_site):
            site_dir = cand_site
    if ice_pkg not in sys.path:
        sys.path.insert(0, ice_pkg)
    import ice_runner

    extra_paths = [os.path.join(ice_pkg, "shim"), os.path.join(ice_pkg, "src")]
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
        sys.meta_path.insert(0, ice_runner._StubFinder(missing))

    import rdkit
    print(f"[ICE5090] ICEBERG ENV READY | pkg={ice_pkg} | rdkit={rdkit.__version__} | stubbed={missing}", flush=True)
    return ice_pkg, ice_runner


def iceberg_canonicalize_map(smis: set[str]) -> dict[str, str]:
    """Canonicalize SMILES via ICEBERG's InChI roundtrip once per unique structure."""
    import ms_pred.common as common
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    els = set(common.VALID_ELEMENTS)
    out: dict[str, str] = {}
    for s in smis:
        try:
            m = Chem.MolFromSmiles(s)
            if m is None or m.GetNumAtoms() == 0:
                continue
            if any(at.GetSymbol() not in els for at in m.GetAtoms()):
                continue
            c = common.smiles_from_inchi(common.inchi_from_smiles(common.rm_stereo(s)))
            if c and Chem.MolFromSmiles(c) is not None:
                out[s] = c
        except Exception:
            continue
    return out


def bin_targets(peak_list: list[np.ndarray], inten_buckets: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Bucketize [Ni, 2] target spectra into [B, n_bins] normalized float32 tensor matching IntenGNN."""
    n_bins = int(inten_buckets.shape[-1])
    out = torch.zeros((len(peak_list), n_bins), dtype=torch.float32, device=device)
    buckets_f = inten_buckets.to(device=device, dtype=torch.float32)
    for i, pk in enumerate(peak_list):
        if len(pk) == 0:
            continue
        mzs = torch.as_tensor(pk[:, 0], device=device, dtype=torch.float32)
        its = torch.as_tensor(pk[:, 1], device=device, dtype=torch.float32)
        idx = torch.clamp(torch.bucketize(mzs, buckets_f, right=False), min=0, max=n_bins - 1)
        out[i].index_add_(0, idx, its)
        mx = float(out[i].max().item())
        if mx > 0.0:
            out[i] /= mx
    return out


def forward_inten_binned(
    jm,
    smis: list[str],
    ads: list[str],
    ces: list[float],
    instrs: list[str],
    precs: list[float],
    device: torch.device,
    max_nodes: int = 80,
    threshold: float = 0.05,
) -> torch.Tensor:
    """Run frozen FragGNN DAG prediction (no_grad) + trainable IntenGNN forward -> `[B, n_bins]`."""
    import ms_pred.common as common
    from ms_pred import nn_utils
    from ms_pred.magma.fragmentation import FRAGMENT_ENGINE_PARAMS

    max_broken = int(FRAGMENT_ENGINE_PARAMS["max_broken_bonds"])
    batch_size = len(smis)

    with torch.no_grad():
        frag_preds, root_reprs = jm.gen_model_obj.predict_mol(
            root_smi=smis,
            collision_eng=ces,
            precursor_mz=precs,
            instrument=instrs if jm.embed_instrument else None,
            adduct=ads,
            threshold=threshold,
            device=device,
            max_nodes=max_nodes,
            canonical_root_smi=True,
        )
        num_frags = frag_preds["nfrags"]
        max_nfrags = torch.max(num_frags)
        ind_maps = torch.arange(batch_size, device=device).repeat_interleave(num_frags)
        rep_roots, _, _ = nn_utils.slice_batched_graph(root_reprs, ind_maps)
        frag_mask = nn_utils.pack_padded_tensor(frag_preds["frags"], num_frags)
        frag_graphs = nn_utils.batched_mask_subgraph(
            rep_roots,
            nn_utils.pack_padded_tensor(frag_mask, frag_preds["natoms"].repeat_interleave(num_frags)),
            frag_mask.sum(dim=-1),
        )
        broken_bonds = frag_preds["brokens"]
        nhs = frag_preds["frag_form_vecs"][:, :, common.element_to_ind["H"]]
        max_add_hs = broken_bonds[:, :max_nfrags]
        max_remove_hs = torch.min(broken_bonds, nhs)[:, :max_nfrags]
        mass_offset = torch.tensor(
            [
                (common.ion2mass[add], -common.ELECTRON_MASS)
                if common.is_positive_adduct(add[-1])
                else (common.ion2mass[add], common.ELECTRON_MASS)
                for add in ads
            ],
            device=device,
        )[:, :, None] + (
            torch.arange(max_broken * 2 + 1, device=device)[None, None, :] - max_broken
        ) * common.CHEM_MASSES[common.element_to_ind["H"]].item()
        masses = frag_preds["masses_no_adduct"][:, :max_nfrags, None, None] + mass_offset[:, None, :, :]

        adducts = torch.tensor([common.ion2onehot_pos[a] for a in ads], device=device, dtype=torch.float32)
        collision_engs = torch.tensor(ces, device=device, dtype=torch.float32)
        precursor_mzs = torch.tensor(precs, device=device, dtype=torch.float32)
        default_ins = common.instrument2onehot_pos.get("Orbitrap", 0)
        instruments = (
            torch.tensor([common.instrument2onehot_pos.get(i, default_ins) for i in instrs], device=device, dtype=torch.float32)
            if jm.embed_instrument
            else None
        )
        root_forms = frag_preds["root_form_vec"]
        frag_forms = frag_preds["frag_form_vecs"][:, :max_nfrags]

    pred_obj = jm.inten_model_obj.forward(
        frag_graphs,
        root_reprs,
        ind_maps,
        num_frags,
        broken=broken_bonds,
        adducts=adducts,
        instruments=instruments if jm.inten_model_obj.embed_instrument else None,
        collision_engs=collision_engs,
        precursor_mzs=precursor_mzs,
        max_remove_hs=max_remove_hs,
        max_add_hs=max_add_hs,
        masses=masses,
        root_forms=root_forms,
        frag_forms=frag_forms,
    )
    return pred_obj["output_binned"][:, 0, :]


@torch.no_grad()
def evaluate_val_isomers(jm, ice_runner, val_groups, canon_map: dict[str, str], device: torch.device) -> dict:
    """Exact ice_runner.py entropy_sim evaluation on Fold-k NP same-formula isomer groups."""
    if not val_groups:
        return {}
    jm.eval()
    pred = ice_runner.Predictor(jm, str(device), bs=48, log=ice_runner.Log(quiet=True))

    cond_to_smis: dict[tuple[str, str, float], set[str]] = collections.defaultdict(set)
    for _, _, recs, cands in val_groups:
        c_smis = [canon_map[s] for _, s in cands if s in canon_map]
        for rec in recs:
            _, _, _, _, _, ad, ce, instr, prec, peaks = rec
            cond_to_smis[(ad, instr, float(ce))].update(c_smis)

    pred_cache: dict[tuple[str, str, str, float], tuple[np.ndarray, np.ndarray]] = {}
    for (ad, instr, ce), smi_set in sorted(cond_to_smis.items()):
        smi_list = sorted(smi_set)
        for st in range(0, len(smi_list), 48):
            chunk = smi_list[st : st + 48]
            try:
                outs = pred._run(chunk, ad, instr, ce)
                for csmi, (mz_p, it_p) in zip(chunk, outs):
                    if len(mz_p) > 0:
                        cm, cp = ice_runner.prep_query(
                            mz_p.astype(np.float64), it_p.astype(np.float64),
                            ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW,
                        )
                        if len(cm) > 0:
                            pred_cache[(csmi, ad, instr, ce)] = (cm, cp)
            except Exception:
                for csmi in chunk:
                    try:
                        mz_p, it_p = pred._run([csmi], ad, instr, ce)[0]
                        if len(mz_p) > 0:
                            cm, cp = ice_runner.prep_query(
                                mz_p.astype(np.float64), it_p.astype(np.float64),
                                ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW,
                            )
                            if len(cm) > 0:
                                pred_cache[(csmi, ad, instr, ce)] = (cm, cp)
                    except Exception:
                        continue
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    mrrs, r1s, pair_wins, pair_tot, true_sims = [], [], 0, 0, []
    for _, _, recs, cands in val_groups:
        q_preps = []
        for rec in recs:
            _, _, _, _, _, ad, ce, instr, prec, peaks = rec
            qm, qp = ice_runner.prep_query(
                peaks[:, 0].astype(np.float64), peaks[:, 1].astype(np.float64),
                ice_runner.FLOOR, ice_runner.TOPK, ice_runner.POWER, ice_runner.ENTW,
            )
            if len(qm) > 0:
                q_preps.append((ad, instr, float(ce), qm, qp))
        if not q_preps:
            continue
        scores = []
        for ck, s_raw in cands:
            csmi = canon_map.get(s_raw)
            if csmi is None:
                continue
            ss = []
            for ad, instr, ce, qm, qp in q_preps:
                pr = pred_cache.get((csmi, ad, instr, ce))
                if pr is not None:
                    ss.append(float(ice_runner.entropy_sim(qm, qp, pr[0], pr[1], ice_runner.TOL, ice_runner.PPM)))
            scores.append((ck, float(np.mean(ss)) if ss else -1.0))
        if len(scores) < 2 or scores[0][1] < 0:
            continue
        true_sc = scores[0][1]
        true_sims.append(true_sc)
        for _, sc in scores[1:]:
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


def sample_train_pool(np_idx, env_idx, other_idx, rng: random.Random) -> list[int]:
    r = rng.random()
    if r < 0.45 and np_idx:
        return np_idx
    if r < 0.85 and env_idx:
        return env_idx
    if other_idx:
        return other_idx
    return np_idx or env_idx or other_idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iceberg-pkg", default="data/external/iceberg_pkg/casmi26-iceberg")
    ap.add_argument("--glacier-cache", default="")
    ap.add_argument("--val-fold", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--out-dir", default="runs/iceberg_5090_fold1")
    ap.add_argument("--ckpt-name", default="iceberg_inten_fold1.pt")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--swa-start-epoch", type=int, default=11)
    ap.add_argument("--steps-per-epoch", type=int, default=320)
    ap.add_argument("--batch-queries", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--n-decoys", type=int, default=3)
    ap.add_argument("--max-nodes", type=int, default=80)
    ap.add_argument("--gen-threshold", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--weight-decay", type=float, default=1.0e-5)
    ap.add_argument("--contr-weight", type=float, default=0.40)
    ap.add_argument("--contr-tau", type=float, default=0.10)
    ap.add_argument("--cos-weight", type=float, default=0.25)
    ap.add_argument("--hard-time-limit-s", type=float, default=4500.0)
    args = ap.parse_args()

    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ice_pkg, ice_runner = setup_local_iceberg_env(args.iceberg_pkg)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cache_path = Path(args.glacier_cache) if args.glacier_cache else Path(
        f"runs/cache_glacier_5090/glacier_data_f{args.val_fold}_cap16_ha60.pkl"
    )
    assert cache_path.is_file(), f"Missing pre-built cache: {cache_path}"
    with open(cache_path, "rb") as f:
        data = pickle.load(f)
    raw_train = data["train_records"]
    val_groups = data["val_groups"]
    audit = dict(data["audit"])
    print(f"[ICE5090] Loaded cache {cache_path} | {audit}", flush=True)

    # Canonicalize unique SMILES for ICEBERG InChI roundtrip once
    all_smis = {r[1] for r in raw_train}
    for _, _, _, cands in val_groups:
        for _, s in cands:
            all_smis.add(s)
    for _, lst in data["train_by_formula"].items():
        for _, s in lst:
            all_smis.add(s)
    t_can = time.time()
    canon_map = iceberg_canonicalize_map(all_smis)
    print(f"[ICE5090] Canonicalized {len(canon_map):,}/{len(all_smis):,} SMILES in {time.time()-t_can:.1f}s", flush=True)

    train_records = [r for r in raw_train if r[1] in canon_map]
    train_by_formula: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for fm, lst in data["train_by_formula"].items():
        filtered = [(ik, canon_map[s]) for ik, s in lst if s in canon_map]
        if filtered:
            train_by_formula[fm] = filtered
    np_idx = [i for i, r in enumerate(train_records) if r[3]]
    env_idx = [i for i, r in enumerate(train_records) if r[4] and not r[3]]
    other_idx = [i for i, r in enumerate(train_records) if not r[3] and not r[4]]

    raw_inten = torch.load(os.path.join(ice_pkg, "ckpt", "inten.pt"), map_location="cpu", weights_only=True)
    base_hp = dict(raw_inten["hyper_parameters"])
    raw_source = raw_inten.get("source")
    jm = ice_runner.load_model(ice_pkg, device, ice_runner.Log(quiet=True))
    print(
        f"[ICE5090] Loaded JointModel | gen={sum(p.numel() for p in jm.gen_model_obj.parameters()):,} (frozen) | "
        f"inten={sum(p.numel() for p in jm.inten_model_obj.parameters()):,} (trainable)",
        flush=True,
    )

    ep0_metrics = evaluate_val_isomers(jm, ice_runner, val_groups, canon_map, device) if val_groups else {}
    if ep0_metrics:
        print(f"[ICE5090] EPOCH 0 (PRETRAINED ICEBERG): {ep0_metrics}", flush=True)

    inten_params = list(jm.inten_model_obj.parameters())
    opt = torch.optim.AdamW(inten_params, lr=args.lr, weight_decay=args.weight_decay)
    total_opt_steps = args.epochs * args.steps_per_epoch
    warmup_steps = min(150, total_opt_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = random.Random(args.seed)

    best_mrr = ep0_metrics.get("val_isomer_mrr", -1.0)
    best_sd = {k: v.detach().cpu().clone() for k, v in jm.inten_model_obj.state_dict().items()}
    swa_sd = None
    swa_n = 0
    history = [{"epoch": 0, **ep0_metrics}] if ep0_metrics else []

    for ep in range(1, args.epochs + 1):
        if time.time() - t_start > args.hard_time_limit_s:
            print(f"[ICE5090] Hit time guard at epoch {ep}; stopping early.", flush=True)
            break

        # CRITICAL: predict_mol calls self.freeze(); explicitly reset frozen gen + trainable inten!
        jm.gen_model_obj.eval()
        for p in jm.gen_model_obj.parameters():
            p.requires_grad_(False)
        jm.inten_model_obj.train()
        for p in jm.inten_model_obj.parameters():
            p.requires_grad_(True)

        t_ep = time.time()
        loss_spec_acc, loss_rank_acc, n_ok_steps = 0.0, 0.0, 0
        opt.zero_grad(set_to_none=True)

        for step_i in range(args.steps_per_epoch):
            step_spec_l, step_rank_l, valid_acc = 0.0, 0.0, 0
            for _ in range(args.grad_accum):
                q_smis, q_ads, q_ces, q_ins, q_precs, q_peaks = [], [], [], [], [], []
                d_smis, d_ads, d_ces, d_ins, d_precs, d_counts = [], [], [], [], [], []

                for _ in range(args.batch_queries):
                    pool = sample_train_pool(np_idx, env_idx, other_idx, rng)
                    rec = train_records[rng.choice(pool)]
                    ik, csmi_raw, form, _is_np, _is_env, ad, ce, instr, prec, peaks = rec
                    csmi = canon_map[csmi_raw]
                    iso_pool = [ds for dk, ds in train_by_formula.get(form, ()) if dk != ik]
                    decs = rng.sample(iso_pool, min(len(iso_pool), args.n_decoys)) if iso_pool else []
                    q_smis.append(csmi)
                    q_ads.append(ad)
                    q_ces.append(float(ce))
                    q_ins.append(instr)
                    q_precs.append(float(prec))
                    q_peaks.append(peaks)
                    d_counts.append(len(decs))
                    for ds in decs:
                        d_smis.append(ds)
                        d_ads.append(ad)
                        d_ces.append(float(ce))
                        d_ins.append(instr)
                        d_precs.append(float(prec))

                if len(q_smis) < 2:
                    continue
                try:
                    pred_q = forward_inten_binned(
                        jm, q_smis, q_ads, q_ces, q_ins, q_precs,
                        device, max_nodes=args.max_nodes, threshold=args.gen_threshold,
                    )
                    targ_q = bin_targets(q_peaks, jm.inten_model_obj.inten_buckets, device)
                    pred_q_safe = pred_q + 1e-8
                    targ_q_safe = targ_q + 1e-8
                    l_ent_q = jm.inten_model_obj.entropy_loss(pred_q_safe, targ_q_safe, weighted=True)["loss"]
                    l_cos_q = jm.inten_model_obj.cos_loss(pred_q_safe, targ_q_safe)["loss"]
                    l_spec = (1.0 - args.cos_weight) * l_ent_q.mean() + args.cos_weight * l_cos_q.mean()

                    l_rank = torch.tensor(0.0, device=device)
                    if d_smis:
                        pred_d = forward_inten_binned(
                            jm, d_smis, d_ads, d_ces, d_ins, d_precs,
                            device, max_nodes=args.max_nodes, threshold=args.gen_threshold,
                        )
                        rep_idx = torch.tensor(
                            [qi_i for qi_i, cnt in enumerate(d_counts) for _ in range(cnt)],
                            device=device, dtype=torch.long,
                        )
                        l_ent_d = jm.inten_model_obj.entropy_loss(
                            pred_d + 1e-8, targ_q_safe[rep_idx], weighted=True
                        )["loss"]
                        rank_terms = []
                        off = 0
                        for qi_i, cnt in enumerate(d_counts):
                            if cnt > 0:
                                group_l = torch.cat([l_ent_q[qi_i : qi_i + 1], l_ent_d[off : off + cnt]], dim=0)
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
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        continue
                    raise

            if valid_acc > 0:
                torch.nn.utils.clip_grad_norm_(inten_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                loss_spec_acc += step_spec_l / valid_acc
                loss_rank_acc += step_rank_l / valid_acc
                n_ok_steps += 1
            if (step_i + 1) % 80 == 0 and n_ok_steps > 0:
                print(
                    f"  ep {ep:02d} step {step_i+1}/{args.steps_per_epoch} | "
                    f"spec={loss_spec_acc/n_ok_steps:.4f} rank={loss_rank_acc/n_ok_steps:.4f} "
                    f"lr={sched.get_last_lr()[0]:.2e} ({time.time()-t_ep:.0f}s)",
                    flush=True,
                )

        ev = evaluate_val_isomers(jm, ice_runner, val_groups, canon_map, device) if val_groups else {}
        row = {
            "epoch": ep,
            "train_spec_loss": round(loss_spec_acc / max(1, n_ok_steps), 5),
            "train_rank_loss": round(loss_rank_acc / max(1, n_ok_steps), 5),
            **ev,
            "elapsed_s": round(time.time() - t_start, 1),
        }
        history.append(row)
        print(f"[ICE5090] EPOCH {ep:02d}: {row}", flush=True)

        if ev and ev["val_isomer_mrr"] > best_mrr:
            best_mrr = ev["val_isomer_mrr"]
            best_sd = {k: v.detach().cpu().clone() for k, v in jm.inten_model_obj.state_dict().items()}
        elif not ev:
            best_sd = {k: v.detach().cpu().clone() for k, v in jm.inten_model_obj.state_dict().items()}

        if ep >= args.swa_start_epoch:
            cur_sd = {k: v.detach().cpu().clone() for k, v in jm.inten_model_obj.state_dict().items()}
            if swa_sd is None:
                swa_sd = cur_sd
            else:
                for k in swa_sd:
                    if swa_sd[k].is_floating_point():
                        swa_sd[k] = (swa_sd[k] * swa_n + cur_sd[k]) / (swa_n + 1)
            swa_n += 1

    winner = "best"
    final_sd = best_sd
    best_metrics = {}
    swa_metrics = {}
    if val_groups:
        jm.inten_model_obj.load_state_dict(best_sd, strict=True)
        best_metrics = evaluate_val_isomers(jm, ice_runner, val_groups, canon_map, device)
        final_metrics = best_metrics
        if swa_sd is not None and swa_n >= 2:
            jm.inten_model_obj.load_state_dict(swa_sd, strict=True)
            swa_metrics = evaluate_val_isomers(jm, ice_runner, val_groups, canon_map, device)
            print(f"[ICE5090] FINAL COMPARE | BEST={best_metrics} | SWA({swa_n})={swa_metrics}", flush=True)
            if swa_metrics["val_isomer_mrr"] >= best_metrics["val_isomer_mrr"]:
                winner = "swa"
                final_sd = swa_sd
                final_metrics = swa_metrics
    else:
        winner = f"swa({swa_n})" if (swa_sd is not None and swa_n >= 1) else "last"
        final_sd = swa_sd if (swa_sd is not None and swa_n >= 1) else best_sd
        final_metrics = {}

    # Save drop-in IntenGNN checkpoint BEFORE reload check
    ckpt_out = out_dir / args.ckpt_name
    payload = {"state_dict": final_sd, "hyper_parameters": base_hp}
    if raw_source is not None:
        payload["source"] = raw_source
    torch.save(payload, ckpt_out)
    mb = ckpt_out.stat().st_size / 1e6

    # Verify 100% drop-in reload via ice_runner.load_model using temporary pkg copy
    del jm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory(prefix="ice_reload_") as td:
        stg_ckpt = Path(td) / "ckpt"
        stg_ckpt.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(os.path.join(ice_pkg, "ckpt", "gen.pt"), stg_ckpt / "gen.pt")
        shutil.copyfile(ckpt_out, stg_ckpt / "inten.pt")
        jm_ver = ice_runner.load_model(td, torch.device("cpu"), ice_runner.Log(quiet=True))
        del jm_ver
    print(f"[ICE5090] DROP-IN RELOAD VERIFIED OK: {ckpt_out} ({mb:.2f} MB) | winner={winner}", flush=True)

    result = {
        "args": vars(args),
        "audit": audit,
        "epoch0_pretrained": ep0_metrics,
        "best_metrics": best_metrics,
        "swa_metrics": swa_metrics,
        "winner": winner,
        "final_metrics": final_metrics,
        "history": history,
        "checkpoint_mb": round(mb, 2),
        "runtime_s": round(time.time() - t_start, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[ICE5090] DONE in {result['runtime_s']:.1f}s -> {ckpt_out}", flush=True)


if __name__ == "__main__":
    main()
