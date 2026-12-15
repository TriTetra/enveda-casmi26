"""Build `build/e007_gold/` — Gold Fortress (`NvidiaTeslaT4`):
Upgraded Forward Physics (`glacier_timstof_fold1.pt` + 5090 `iceberg_inten_5090_full.pt`)
+ 26-Model 13-Family Orthogonal Ensemble (`gl_tims` + `ice_5090` + `cos8` + `jn4`
+ `DreaMS-FP d3` + `PhysBreak` + `NPX` + 3-Seed Bagged 5090 `MS2-CLIP v2` & `TimsCrossIso`
+ Dual-Metric 56-Ch `V14 DAG` & `V18 RRKM56` + 40-Ch `V12` 2-ckpt `v12c+v12b` + 40-Ch `NeuralRRKM V1`)
+ Polarity-Aware R1 Adjudicator v4 (`PosUnanimous-Agreed` strictly requiring `sim_z[r] >= sim_z[0]`
  and GLACIER+ICEBERG strong-opposition guard in `Arm B-NegDual`)
+ 13-Family Polarity-Aware wRRF + Bemis-Murcko Consensus R2-25 Fusion (`KEEP1=True`).
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.build_e004_gold import (
    AUDIT_CELL_CODE,
    _cell_src,
    _lzma_wrap,
    _patch_e160_cell,
)
from mslab.bundler import PACKAGE_MODULES_ORDER, _cell
from mslab.config import COMPETITION_SLUG


CELL41_SCORER_TAIL_E007 = '''
    # ------------------------------------------------------------------
    # Orthogonal Families: DreaMS-FP d3 + PhysBreak + NPX + 3-Seed 5090 (MS2-CLIP v2, TimsCrossIso)
    # + 4-DAG/RRKM (V14 Direct DAG, V18 Markov RRKM56, V12 Direct DAG 2-ckpt, NeuralRRKM V1)
    # ------------------------------------------------------------------
    import contextlib as _wp_cl, pathlib as _wp_pl

    @_wp_cl.contextmanager
    def _winpath_compat():
        _saved = [(_wp_pl, "WindowsPath", getattr(_wp_pl, "WindowsPath", None))]
        _wp_pl.WindowsPath = _wp_pl.PosixPath
        _loc = getattr(_wp_pl, "_local", None)
        if _loc is not None and hasattr(_loc, "WindowsPath"):
            _saved.append((_loc, "WindowsPath", _loc.WindowsPath))
            _loc.WindowsPath = _loc.PosixPath
        try:
            yield
        finally:
            for _o, _a, _v in _saved:
                if _v is not None:
                    setattr(_o, _a, _v)

    from casmi import dreams_model as dreams_mod  # type: ignore

    # 9. DreaMS-FP d3 Full (saiprakashnayak/casmi26-dreamsfp-d3-full)
    dreams_p = n5._find_one(assets_root, "dreamsfp_d3_full_s1.pt") or n5._find_one(assets_root, "fe_D.pt")
    audit["dreams_ckpt"] = Path(dreams_p).name if (dreams_p and Path(dreams_p).is_file()) else "missing"
    if dreams_p is not None and Path(dreams_p).is_file():
        tm_dr = time.time()
        try:
            with _winpath_compat():
                try:
                    sc_dr = n5._score_public_fpnet(
                        Path(dreams_p), active_mids, s_items, s_spans, m_items, m_spans,
                        fp_by_mol, fpnet6_mod, dreams_mod, device, bs=64
                    )
                except Exception:
                    d_mod_local = _load_mod_from_root(Path(dreams_p).parent, "dreams_model.py", "dreams_d3_local")
                    d_net = d_mod_local.load_dreams_fp(str(dreams_p), device=device)
                    def _run_d(items):
                        if not items:
                            return np.zeros((0, int(d_net.nbits)), np.float32)
                        zs = []
                        with torch.inference_mode():
                            for ii in range(0, len(items), 64):
                                z, _ = d_net(*fpnet6_mod.collate(items[ii : ii + 64], device))
                                zs.append(z.float().cpu().numpy())
                        return np.concatenate(zs, axis=0)
                    sz_d, mz_d = _run_d(s_items), _run_d(m_items)
                    sc_dr = {}
                    for ii, mid in enumerate(active_mids):
                        cfp, valid = fp_by_mol[mid]
                        a, b = s_spans[ii]; ma, mb = m_spans[ii]
                        pz = []
                        if b > a: pz.append(sz_d[a:b].mean(0))
                        if mb > ma: pz.append(mz_d[ma:mb].mean(0))
                        sc_dr[mid] = n5._zscore(cfp @ np.mean(pz, axis=0), valid) if (pz and len(cfp) > 0) else np.zeros(len(cfp), np.float64)
                    del d_net
                    n5._clear_cache(device)
            model_scores["dreams_fp"] = sc_dr
            used_weights["dreams_fp"] = 0.13
            timings["dreams_fp"] = round(time.time() - tm_dr, 2)
            print(f"[e007_scorer] Scored dreams_fp ({audit['dreams_ckpt']}) on {len(active_mids)} mols in {timings['dreams_fp']:.2f}s", flush=True)
        except Exception as e:
            print(f"[e007_scorer] WARN: dreams_fp failed ({type(e).__name__}: {e})", flush=True)
            if not globals().get("IS_RERUN"):
                raise

    # 10 & 11. PhysBreakSetTransformer + Compiled LGBM + Stereo-Free NPX
    pb_p = n5._find_one(assets_root, "physbreak_v1_bundle.pt")
    audit["physbreak_ckpt"] = Path(pb_p).name if (pb_p and Path(pb_p).is_file()) else "missing"
    raw_npx: Dict[str, Dict[str, float]] = {}
    if pb_p is not None and Path(pb_p).is_file():
        pb_dir = Path(pb_p).parent
        tm_pb = time.time()
        try:
            import sys as _pb_sys
            if str(pb_dir) not in _pb_sys.path:
                _pb_sys.path.insert(0, str(pb_dir))
            pb_feat_mod = _load_mod_from_root(pb_dir, "physbreak_features.py", "pb_features_e007")
            pb_net_mod = _load_mod_from_root(pb_dir, "physbreak_model.py", "pb_model_e007")
            pb_tp_mod = _load_mod_from_root(pb_dir, "train_physbreak.py", "pb_train_e007")
            with _winpath_compat():
                pb_ck = torch.load(pb_p, map_location="cpu", weights_only=False)

            spec_map: Dict[str, List[dict]] = {}
            for _r in active_spec_df.itertuples(index=False):
                _cev = getattr(_r, "collision_energy_ev", None)
                try:
                    _use_ce = _cev if (_cev is not None and len(np.atleast_1d(_cev)) > 0) else getattr(_r, "collision_energy_orig", None)
                except Exception:
                    _use_ce = getattr(_r, "collision_energy_orig", None)
                spec_map.setdefault(str(_r.molecule_id), []).append({
                    "precursor_mz": float(_r.precursor_mz),
                    "adduct": str(getattr(_r, "adduct", "[M+H]+") or "[M+H]+"),
                    "ionization_mode": str(getattr(_r, "ionization_mode", "positive") or "positive"),
                    "collision_energy_ev": _use_ce,
                    "mzs": _r.ms2_mzs,
                    "intensities": _r.ms2_normalized_intensities,
                })

            cand_cache_pb: dict = {}
            x_slates = np.zeros((len(active_mids), 25, int(pb_ck["in_dim"])), dtype=np.float32)
            v_slates = np.zeros((len(active_mids), 25), dtype=bool)
            len_slates = [0] * len(active_mids)
            for idx_m, mid in enumerate(active_mids):
                c_list = all_cands_by_mid[mid][:25]
                len_slates[idx_m] = len(c_list)
                sps = spec_map.get(mid, [])
                if not sps or not c_list:
                    continue
                xm, vm = pb_feat_mod.extract_slate_phys_features(sps, c_list, cand_cache=cand_cache_pb, tims_ppm_offset=-1.5)
                x_slates[idx_m, :len(c_list)] = xm
                v_slates[idx_m, :len(c_list)] = vm

            xt = torch.from_numpy(x_slates).to(device)
            vt = torch.from_numpy(v_slates).to(device)
            st_sc = np.zeros((len(active_mids), 25), dtype=np.float64)
            st_folds = pb_ck["st_folds_refit"]
            with torch.inference_mode():
                for sd_f in st_folds:
                    pb_net = pb_net_mod.PhysBreakSetTransformer(
                        in_dim=int(pb_ck["in_dim"]), d_model=int(pb_ck["d_model"]),
                        n_layers=int(pb_ck["n_layers"]), n_heads=int(pb_ck["n_heads"]), dropout=0.0
                    ).to(device)
                    pb_net.load_state_dict(sd_f["state_dict"] if isinstance(sd_f, dict) and "state_dict" in sd_f else sd_f, strict=True)
                    pb_net.eval()
                    st_sc += pb_net(xt, vt).float().cpu().numpy() / max(len(st_folds), 1)
                    del pb_net
            del xt, vt
            n5._clear_cache(device)

            x2d = x_slates.reshape(-1, int(pb_ck["in_dim"]))
            lgb_folds = pb_ck["lgb_folds_refit"]
            lgb_sc = np.zeros(len(x2d), dtype=np.float64)
            for td_f in lgb_folds:
                lgb_sc += pb_tp_mod.predict_compiled_trees(td_f, x2d) / max(len(lgb_folds), 1)
            lgb_sc = lgb_sc.reshape(len(active_mids), 25)

            sc_pb: Dict[str, np.ndarray] = {}
            for idx_m, mid in enumerate(active_mids):
                K_m = len_slates[idx_m]
                ok_m = v_slates[idx_m, :K_m]
                if int(ok_m.sum()) < 2:
                    sc_pb[mid] = np.zeros(K_m, dtype=np.float64)
                    continue
                z_st = n5._zscore(st_sc[idx_m, :K_m], ok_m)
                z_lg = n5._zscore(lgb_sc[idx_m, :K_m], ok_m)
                sc_pb[mid] = n5._zscore(0.60 * z_st + 0.40 * z_lg, ok_m)
            model_scores["physbreak"] = sc_pb
            used_weights["physbreak"] = 0.06
            timings["physbreak"] = round(time.time() - tm_pb, 2)
            print(f"[e007_scorer] Scored physbreak (5ST+5LGB) on {len(active_mids)} mols in {timings['physbreak']:.2f}s", flush=True)

            # 11. Stereo-Free NPX
            tm_nx = time.time()
            try:
                nx_mod = _load_mod_from_root(pb_dir, "npx_features_and_train.py", "pb_npx_e007")
                x_nx = np.zeros((len(uniq_smis), int(nx_mod.N_NPX_TOTAL)), dtype=np.float32)
                v_nx = np.zeros(len(uniq_smis), dtype=bool)
                for ui, usmi in enumerate(uniq_smis):
                    xf_u, ok_u = nx_mod.extract_npx_features_one(usmi)
                    x_nx[ui] = xf_u
                    v_nx[ui] = ok_u
                npx_folds = pb_ck["npx_trees"]
                npx_lg = np.zeros(len(uniq_smis), dtype=np.float64)
                for td_n in npx_folds:
                    npx_lg += pb_tp_mod.predict_compiled_trees(td_n, x_nx) / max(len(npx_folds), 1)
                npx_lg = np.clip(npx_lg, -5.0, 5.0)
                smi_raw_npx = {usmi: float(npx_lg[ui]) for ui, usmi in enumerate(uniq_smis) if v_nx[ui]}

                sc_npx: Dict[str, np.ndarray] = {}
                for mid in active_mids:
                    top25 = all_cands_by_mid[mid][:25]
                    _, valid = fp_by_mol[mid]
                    arr_r = np.zeros(len(top25), dtype=np.float64)
                    ok_n = np.zeros(len(top25), dtype=bool)
                    m_raw: Dict[str, float] = {}
                    for ji, smi in enumerate(top25):
                        rv = smi_raw_npx.get(smi)
                        if rv is not None and math.isfinite(rv):
                            arr_r[ji] = rv
                            ok_n[ji] = True
                            m_raw[smi] = rv
                    raw_npx[mid] = m_raw
                    sc_npx[mid] = n5._zscore(arr_r, ok_n & valid)
                model_scores["npx"] = sc_npx
                used_weights["npx"] = 0.05
                timings["npx"] = round(time.time() - tm_nx, 2)
                print(f"[e007_scorer] Scored npx on {len(active_mids)} mols in {timings['npx']:.2f}s", flush=True)
            except Exception as e:
                print(f"[e007_scorer] WARN: npx failed ({type(e).__name__}: {e})", flush=True)
                if not globals().get("IS_RERUN"):
                    raise
        except Exception as e:
            print(f"[e007_scorer] WARN: physbreak failed ({type(e).__name__}: {e})", flush=True)
            if not globals().get("IS_RERUN"):
                raise

    # ------------------------------------------------------------------
    # Shared timsTOF Spectra & 4285-d Candidate Features for 5090 Families
    # ------------------------------------------------------------------
    import sys as _clip_sys
    if "/kaggle/working" not in _clip_sys.path:
        _clip_sys.path.insert(0, "/kaggle/working")
    from mslab.neural_timstof import (
        ADDUCT_TO_ID as _CLIP_ADDUCT_TO_ID,
        MS2CLIP_CFG as _CLIP_DEFAULT_CFG,
        build_ms2clip_model as _clip_build_model,
        clean_peaks as _clip_clean_peaks,
        encode_peak_tensor as _clip_encode_peaks,
        featurize_mol_vector as _clip_featurize_mol,
        instr_id as _clip_instr_id,
        parse_ce as _clip_parse_ce,
        spectrum_quality_weight as _clip_spec_qw,
    )

    clip_specs: Dict[str, list] = {}
    smi_to_vec: Dict[str, Any] = {}
    if active_mids:
        for _r in active_spec_df.itertuples(index=False):
            mid_s = str(_r.molecule_id)
            lst_s = clip_specs.setdefault(mid_s, [])
            if len(lst_s) >= 12:
                continue
            prec = float(_r.precursor_mz)
            pks = _clip_clean_peaks(_r.ms2_mzs, _r.ms2_normalized_intensities, prec, max_peaks=96)
            if pks is None:
                continue
            ad_s = str(getattr(_r, "adduct", "[M+H]+") or "[M+H]+").strip()
            ad_i = int(_CLIP_ADDUCT_TO_ID.get(ad_s, 0))
            im_s = str(getattr(_r, "ionization_mode", "positive") or "positive").lower()
            mo_i = 1 if ("neg" in im_s or ad_s.endswith("-")) else 0
            in_i = int(_clip_instr_id(getattr(_r, "instrument_type", "timsTOF")))
            ce_ev = getattr(_r, "collision_energy_ev", None)
            ce_or = getattr(_r, "collision_energy_orig", None)
            ce_f = float(_clip_parse_ce(ce_ev, ce_or))
            qw = float(_clip_spec_qw(pks, str(ce_or or "")))
            lst_s.append((ad_i, mo_i, in_i, ce_f, prec, pks, qw))

        uniq_clip_smis = list(dict.fromkeys(
            s for mid_s in active_mids for s in all_cands_by_mid[mid_s][:25]
        ))
        smi_to_vec = {s: _clip_featurize_mol(s) for s in uniq_clip_smis}

    def _prepare_cand_vecs(mid_s: str):
        top25 = all_cands_by_mid[mid_s][:25]
        _, valid = fp_by_mol[mid_s]
        vecs = [smi_to_vec.get(s) for s in top25]
        ok_idx = [ji for ji, vv in enumerate(vecs) if vv is not None and bool(valid[ji])]
        ok_mask = np.zeros(len(top25), dtype=bool)
        if ok_idx:
            ok_mask[ok_idx] = True
        return top25, valid, vecs, ok_idx, ok_mask

    # 12-14. RTX 5090 MS2-CLIP v2 (3-seed bagged full + fold0)
    tm_cl = time.time()
    try:
        clip_s1 = n5._find_one(assets_root, "ms2clip_v2_full_s1.pt")
        clip_s2 = n5._find_one(assets_root, "ms2clip_v2_full_s2.pt")
        clip_f0 = n5._find_one(assets_root, "ms2clip_v2_fold0.pt")
        if clip_s1 and Path(clip_s1).is_file() and clip_s2 and Path(clip_s2).is_file() and clip_f0 and Path(clip_f0).is_file():
            clip_ckpts = [(clip_s1, 0.40), (clip_s2, 0.40), (clip_f0, 0.20)]
        elif clip_s1 and Path(clip_s1).is_file() and clip_s2 and Path(clip_s2).is_file():
            clip_ckpts = [(clip_s1, 0.50), (clip_s2, 0.50)]
        elif clip_s1 and Path(clip_s1).is_file() and clip_f0 and Path(clip_f0).is_file():
            clip_ckpts = [(clip_s1, 0.70), (clip_f0, 0.30)]
        elif clip_s1 and Path(clip_s1).is_file():
            clip_ckpts = [(clip_s1, 1.0)]
        elif clip_f0 and Path(clip_f0).is_file():
            clip_ckpts = [(clip_f0, 1.0)]
        else:
            clip_ckpts = []
        audit["ms2clip_v2_ckpts"] = [Path(p).name for p, _ in clip_ckpts]
        if not clip_ckpts and not globals().get("IS_RERUN"):
            raise FileNotFoundError("No ms2clip_v2 checkpoints found under /kaggle/input")

        if clip_ckpts and active_mids:
            mol_acc = {mid_s: np.zeros(len(all_cands_by_mid[mid_s][:25]), dtype=np.float64) for mid_s in active_mids}
            mol_has_sig = {mid_s: False for mid_s in active_mids}
            for ck_path, ck_w in clip_ckpts:
                raw_ck = torch.load(ck_path, map_location="cpu", weights_only=False)
                ck_cfg = dict(raw_ck.get("cfg") or _CLIP_DEFAULT_CFG)
                ck_mp = int(ck_cfg.get("max_peaks", 96))
                clip_m = _clip_build_model(ck_cfg).to(device).eval()
                clip_m.load_state_dict(raw_ck["state_dict"], strict=True)
                with torch.inference_mode():
                    for mid_s in active_mids:
                        top25, valid, vecs, ok_idx, ok_mask = _prepare_cand_vecs(mid_s)
                        recs = clip_specs.get(mid_s) or []
                        if not recs or len(top25) < 2 or len(ok_idx) < 2:
                            continue
                        pks_l = [rc[5] for rc in recs]
                        precs = np.array([rc[4] for rc in recs], dtype=np.float32)
                        qws = np.array([rc[6] for rc in recs], dtype=np.float64)
                        pk_f, pk_m = _clip_encode_peaks(pks_l, precs, max_peaks=ck_mp)
                        cond = clip_m.encode_cond(
                            torch.tensor([rc[0] for rc in recs], device=device, dtype=torch.long),
                            torch.tensor([rc[1] for rc in recs], device=device, dtype=torch.long),
                            torch.tensor([rc[2] for rc in recs], device=device, dtype=torch.long),
                            torch.tensor([rc[3] for rc in recs], device=device, dtype=torch.float32),
                        )
                        z_sp = clip_m.encode_spec(pk_f.to(device), pk_m.to(device), cond).float()
                        fp_c = torch.from_numpy(np.stack([vecs[ji] for ji in ok_idx], axis=0).astype(np.float32)).to(device)
                        sims_ok = np.zeros(len(ok_idx), dtype=np.float64)
                        for s_i in range(len(recs)):
                            z_m = clip_m.encode_mol(fp_c, cond[s_i : s_i + 1].expand(len(ok_idx), -1)).float()
                            sims_ok += qws[s_i] * (z_m @ z_sp[s_i]).cpu().numpy()
                        sims_ok /= max(float(qws.sum()), 1e-6)
                        full_arr = np.zeros(len(top25), dtype=np.float64)
                        full_arr[ok_idx] = sims_ok
                        mol_acc[mid_s] += float(ck_w) * n5._zscore(full_arr, ok_mask & valid)
                        mol_has_sig[mid_s] = True
                del clip_m, raw_ck
                n5._clear_cache(device)

            sc_clip = {
                mid_s: (n5._zscore(mol_acc[mid_s], fp_by_mol[mid_s][1]) if mol_has_sig[mid_s] else np.zeros(len(mol_acc[mid_s]), dtype=np.float64))
                for mid_s in active_mids
            }
            model_scores["ms2clip_v2"] = sc_clip
            used_weights["ms2clip_v2"] = 0.14
            timings["ms2clip_v2"] = round(time.time() - tm_cl, 2)
            print(f"[e007_scorer] Scored ms2clip_v2 ({audit['ms2clip_v2_ckpts']}) on {len(active_mids)} mols in {timings['ms2clip_v2']:.2f}s", flush=True)
    except Exception as e:
        print(f"[e007_scorer] WARN: ms2clip_v2 failed ({type(e).__name__}: {e})", flush=True)
        if not globals().get("IS_RERUN"):
            raise

    # 15-17. RTX 5090 TimsCrossIso (3-seed bagged full + fold0)
    tm_tci = time.time()
    try:
        tci_mod_p = n5._find_one(assets_root, "tims_cross_iso_infer.py")
        tci_s1 = n5._find_one(assets_root, "tims_cross_iso_full_s1.pt")
        tci_s2 = n5._find_one(assets_root, "tims_cross_iso_full_s2.pt")
        tci_f0 = n5._find_one(assets_root, "tims_cross_iso_fold0.pt")
        if tci_s1 and Path(tci_s1).is_file() and tci_s2 and Path(tci_s2).is_file() and tci_f0 and Path(tci_f0).is_file():
            tci_ckpts = [(tci_s1, 0.40), (tci_s2, 0.40), (tci_f0, 0.20)]
        elif tci_s1 and Path(tci_s1).is_file() and tci_s2 and Path(tci_s2).is_file():
            tci_ckpts = [(tci_s1, 0.50), (tci_s2, 0.50)]
        elif tci_s1 and Path(tci_s1).is_file() and tci_f0 and Path(tci_f0).is_file():
            tci_ckpts = [(tci_s1, 0.70), (tci_f0, 0.30)]
        elif tci_s1 and Path(tci_s1).is_file():
            tci_ckpts = [(tci_s1, 1.0)]
        elif tci_f0 and Path(tci_f0).is_file():
            tci_ckpts = [(tci_f0, 1.0)]
        else:
            tci_ckpts = []
        audit["tims_cross_iso_ckpts"] = [Path(p).name for p, _ in tci_ckpts]
        if (not tci_mod_p or not tci_ckpts) and not globals().get("IS_RERUN"):
            raise FileNotFoundError("Missing tims_cross_iso_infer.py or tims_cross_iso checkpoints under /kaggle/input")

        if tci_mod_p and tci_ckpts and active_mids:
            tci_mod = _load_mod_from_root(Path(tci_mod_p).parent, Path(tci_mod_p).name, "tci_infer_e007")
            tci_acc = {mid_s: np.zeros(len(all_cands_by_mid[mid_s][:25]), dtype=np.float64) for mid_s in active_mids}
            tci_has_sig = {mid_s: False for mid_s in active_mids}
            for ck_path, ck_w in tci_ckpts:
                raw_ck = torch.load(ck_path, map_location="cpu", weights_only=False)
                ck_cfg = dict(raw_ck.get("cfg") or tci_mod.TIMSCROSS_CFG)
                tci_m = tci_mod.TimsCrossIsoNet(**ck_cfg).to(device).eval()
                tci_m.load_state_dict(raw_ck["state_dict"], strict=True)
                cfg_ms = int(ck_cfg.get("max_specs", 4))
                cfg_pps = int(ck_cfg.get("peaks_per_spec", 64))
                with torch.inference_mode():
                    for mid_s in active_mids:
                        top25, valid, vecs, ok_idx, ok_mask = _prepare_cand_vecs(mid_s)
                        recs = clip_specs.get(mid_s) or []
                        if not recs or len(top25) < 2 or len(ok_idx) < 2:
                            continue
                        recs_8 = [(0, *rc) for rc in recs]
                        packed = tci_mod.pack_multi_spec_batch([recs_8], max_specs=cfg_ms, peaks_per_spec=cfg_pps)
                        packed_dev = {k: v.to(device) for k, v in packed.items()}
                        s_tok, s_pad, s_it = tci_m.encode_spec_tokens(packed_dev)
                        fp_c = torch.from_numpy(np.stack([vecs[ji] for ji in ok_idx], axis=0).astype(np.float32)).to(device)
                        sc_set, sc_ind = tci_m.score_slate(s_tok, s_pad, s_it, fp_c.unsqueeze(0), cand_pad=None)
                        raw_sc = (0.75 * sc_set[0] + 0.25 * sc_ind[0]).float().cpu().numpy()
                        full_arr = np.zeros(len(top25), dtype=np.float64)
                        full_arr[ok_idx] = raw_sc
                        tci_acc[mid_s] += float(ck_w) * n5._zscore(full_arr, ok_mask & valid)
                        tci_has_sig[mid_s] = True
                del tci_m, raw_ck
                n5._clear_cache(device)

            sc_tci = {
                mid_s: (n5._zscore(tci_acc[mid_s], fp_by_mol[mid_s][1]) if tci_has_sig[mid_s] else np.zeros(len(tci_acc[mid_s]), dtype=np.float64))
                for mid_s in active_mids
            }
            model_scores["tims_cross_iso"] = sc_tci
            used_weights["tims_cross_iso"] = 0.16
            timings["tims_cross_iso"] = round(time.time() - tm_tci, 2)
            print(f"[e007_scorer] Scored tims_cross_iso ({audit['tims_cross_iso_ckpts']}) on {len(active_mids)} mols in {timings['tims_cross_iso']:.2f}s", flush=True)
    except Exception as e:
        print(f"[e007_scorer] WARN: tims_cross_iso failed ({type(e).__name__}: {e})", flush=True)
        if not globals().get("IS_RERUN"):
            raise

    # 21-24. 4-DAG/RRKM Forward Physics Suite (V14 Direct DAG, V18 Markov RRKM56, V12 Direct DAG 2-ckpt, NeuralRRKM V1)
    audit["v14_dag_ckpt"] = "missing"
    audit["v18_rrkm_ckpt"] = "missing"
    audit["v12_dag_ckpts"] = []
    audit["rrkm_v1_ckpt"] = "missing"
    try:
        import importlib as _dag_imp, sys as _dag_sys
        from collections import defaultdict as _dag_dd

        v6_p = n5._find_one(assets_root, "v6_phys_kit.py")
        v10_p = n5._find_one(assets_root, "v10_fwdfrag_kit.py")
        cf_tree_p = n5._find_one(assets_root, "comb_frag_tree.py")
        cf_gnn_p = n5._find_one(assets_root, "comb_frag_gnn_kit.py")
        v14_mod_p = n5._find_one(assets_root, "ms_edge_attn_dag_v14.py")
        v18_mod_p = n5._find_one(assets_root, "ms_rrkm56_cascade_v18.py")
        v14_ck_p = n5._find_one(assets_root, "final_v14_timsnp_dag.pt")
        v18_ck_p = n5._find_one(assets_root, "final_v18_rrkm56.pt")
        v12_mod_p = n5._find_one(assets_root, "ms_gen_fwd_dag_v12.py")
        v12c_ck_p = n5._find_one(assets_root, "v12c_ep24_final.pt")
        v12b_ck_p = n5._find_one(assets_root, "v12b_ep14_best.pt")
        rk1_mod_p = n5._find_one(assets_root, "ms_neural_rrkm_v1.py")
        rk1_ck_p = n5._find_one(assets_root, "rrkm_v1_ep20_best.pt")

        req_ok = all(
            p is not None and Path(p).is_file()
            for p in (v6_p, v10_p, cf_tree_p, cf_gnn_p, v14_mod_p, v18_mod_p, v14_ck_p, v18_ck_p, v12_mod_p, v12c_ck_p, v12b_ck_p, rk1_mod_p, rk1_ck_p)
        )
        if not req_ok and not globals().get("IS_RERUN"):
            raise FileNotFoundError(f"Missing 4-DAG/RRKM dependencies under {assets_root}")

        if req_ok and active_mids:
            for _dp in (v6_p, v10_p, cf_tree_p, cf_gnn_p, v14_mod_p, v18_mod_p, v12_mod_p, rk1_mod_p):
                _ds = str(Path(_dp).parent)
                if _ds not in _dag_sys.path:
                    _dag_sys.path.insert(0, _ds)

            kit6_dag = _dag_imp.import_module("v6_phys_kit")
            _dag_imp.import_module("v10_fwdfrag_kit")
            _dag_imp.import_module("comb_frag_tree")
            cfgnn_mod = _dag_imp.import_module("comb_frag_gnn_kit")
            v14_mod = _dag_imp.import_module("ms_edge_attn_dag_v14")
            v18_mod = _dag_imp.import_module("ms_rrkm56_cascade_v18")
            v12_mod = _dag_imp.import_module("ms_gen_fwd_dag_v12")
            rk1_mod = _dag_imp.import_module("ms_neural_rrkm_v1")

            tm_dag_prep = time.time()
            dag_rec_cache: Dict[str, Any] = {}
            for _s_dag in uniq_clip_smis:
                try:
                    dag_rec_cache[_s_dag] = cfgnn_mod.prepare_comb_dag_mol(_s_dag, max_atoms=96, max_frags=192)
                except Exception:
                    dag_rec_cache[_s_dag] = None
            timings["dag_prep"] = round(time.time() - tm_dag_prep, 2)

            dag_specs_by_mid: Dict[str, list] = {}
            for _r in active_spec_df.itertuples(index=False):
                _mid_d = str(_r.molecule_id)
                _lst_d = dag_specs_by_mid.setdefault(_mid_d, [])
                if len(_lst_d) >= 16:
                    continue
                _lst_d.append(_r)

            def _parse_ce_dag(ce_ev_v, ce_or_v):
                vals = np.empty(0, dtype=np.float32)
                for src in (ce_ev_v, ce_or_v):
                    if src is None:
                        continue
                    try:
                        arr = kit6_dag.array_value(src)
                        arr = np.abs(arr[np.isfinite(arr)])
                        arr = arr[(arr > 0.0) & (arr <= 200.0)]
                        if len(arr) > 0:
                            vals = arr
                            break
                    except Exception:
                        continue
                if len(vals) == 0:
                    return 40.0, 0.0, 0.0, 0.0
                cer = float(np.mean(vals))
                span = float(np.max(vals) - np.min(vals)) if len(vals) > 1 else 0.0
                is_st = 1.0 if span > 1.0 else 0.0
                return round(cer / 5.0) * 5.0, 1.0, is_st, round(span / 5.0) * 5.0

            def _pack_mol_dag(model, recs, vg, K, fallback_g_ref):
                if not vg.all() and fallback_g_ref[0] is None:
                    fallback_g_ref[0] = kit6_dag.smiles_to_graph("CCO")
                graphs = [recs[ci]["g"] if vg[ci] else fallback_g_ref[0] for ci in range(K)]
                gb = kit6_dag.collate_graphs(graphs, device)
                H, a_val, g_mol, adj, atom_elem = model.encode_graphs(gb, edge_drop=0.0)
                A_g = int(H.shape[1])
                ae_np = atom_elem.cpu().numpy()
                max_k = max(int(recs[ci]["F"]) for ci in range(K) if vg[ci])
                m_ret_t = torch.zeros((K, max_k, A_g), dtype=torch.float32, device=device)
                ff_t = torch.zeros((K, max_k, 13), dtype=torch.float32, device=device)
                fv_t = torch.zeros((K, max_k), dtype=torch.bool, device=device)
                db_l, ds_l, dd_l, mr_full_l = [], [], [], []
                for ci in range(K):
                    if vg[ci]:
                        r = recs[ci]
                        fn = int(r["F"])
                        mr = cfgnn_mod.unpack_mret(r, A_g)
                        mr_full_l.append(mr)
                        m_ret_t[ci, :fn] = torch.from_numpy(mr).to(device)
                        ff_t[ci, :fn] = torch.from_numpy(r["ff13"]).to(device)
                        fv_t[ci, :fn] = True
                        if len(r["dag_src"]) > 0:
                            db_l.append(torch.full((len(r["dag_src"]),), ci, dtype=torch.long, device=device))
                            ds_l.append(torch.from_numpy(r["dag_src"].astype(np.int64)).to(device))
                            dd_l.append(torch.from_numpy(r["dag_dst"].astype(np.int64)).to(device))
                    else:
                        mr_full_l.append(None)
                z0 = torch.zeros(0, dtype=torch.long, device=device)
                dag_b = torch.cat(db_l) if db_l else z0
                dag_s = torch.cat(ds_l) if ds_l else z0
                dag_d = torch.cat(dd_l) if dd_l else z0
                return H, a_val, g_mol, adj, atom_elem, ae_np, m_ret_t, ff_t, fv_t, dag_b, dag_s, dag_d, mr_full_l

            def _group_specs(sps):
                cgroups = _dag_dd(list)
                for sr in sps:
                    ad_raw = str(getattr(sr, "adduct", "[M+H]+") or "[M+H]+").strip()
                    ad_c = kit6_dag.canonical_adduct(ad_raw)
                    aid = int(kit6_dag.adduct_to_index(ad_c))
                    pol_f = kit6_dag.parse_pol(getattr(sr, "ionization_mode", "positive"), ad_raw)
                    pol_i = 1 if pol_f >= 0.0 else -1
                    cer, ck_k, cst, csp = _parse_ce_dag(getattr(sr, "collision_energy_ev", None), getattr(sr, "collision_energy_orig", None))
                    prr = round(float(sr.precursor_mz), 1)
                    is_tims = 1.0 if "tims" in str(getattr(sr, "instrument_type", "timsTOF") or "timsTOF").lower() else 0.0
                    cgroups[(ad_c, aid, cer, ck_k, cst, csp, pol_i, is_tims, prr)].append(sr)
                return cgroups

            def _score_dag56_model(model_cls, ckpt_path: Path, tag_name: str):
                tm_m = time.time()
                with _winpath_compat():
                    raw_ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                model = model_cls(raw_ck.get("cfg")).to(device).eval()
                sd_f32 = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in raw_ck["state_dict"].items()}
                model.load_state_dict(sd_f32, strict=True)
                del raw_ck, sd_f32

                out_sc: Dict[str, np.ndarray] = {}
                fallback_g_ref = [None]
                _nb_t0_g = globals().get("NB_T0")
                with torch.inference_mode():
                    for idx_m, mid_s in enumerate(active_mids):
                        if globals().get("IS_RERUN") and isinstance(_nb_t0_g, (int, float)) and (time.time() - float(_nb_t0_g)) / 3600.0 > 7.7:
                            print(f"[e007_scorer] Early time guard triggered at mol {idx_m}/{len(active_mids)} for {tag_name}", flush=True)
                            break
                        top25 = all_cands_by_mid[mid_s][:25]
                        _, valid = fp_by_mol[mid_s]
                        K = len(top25)
                        sps = dag_specs_by_mid.get(mid_s) or []
                        if K < 2 or not sps:
                            out_sc[mid_s] = np.zeros(K, dtype=np.float64)
                            continue
                        recs = [dag_rec_cache.get(smi) for smi in top25]
                        vg = np.array([rc is not None and int(rc.get("F", 0)) > 0 and bool(valid[ji]) for ji, rc in enumerate(recs)], dtype=bool)
                        if int(vg.sum()) < 2:
                            out_sc[mid_s] = np.zeros(K, dtype=np.float64)
                            continue

                        H, a_val, g_mol, adj, atom_elem, ae_np, m_ret_t, ff_t, fv_t, dag_b, dag_s, dag_d, mr_full_l = _pack_mol_dag(model, recs, vg, K, fallback_g_ref)
                        cgroups = _group_specs(sps)
                        w_cal = np.zeros(K, dtype=np.float64)
                        u_raw = np.zeros(K, dtype=np.float64)
                        wtot = 0.0
                        nsp = 0
                        for (ad_c, aid, cer, ck_k, cst, csp, pol_i, is_tims, prr), grp in cgroups.items():
                            _, ch_act = v14_mod.get_ion_channel_offsets_v14(ad_c, pol_i)
                            ch_t = torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1)
                            cond_t = model.encode_condition(
                                torch.full((K,), aid, dtype=torch.long, device=device),
                                torch.full((K,), float(cer), device=device),
                                torch.full((K,), float(ck_k), device=device),
                                torch.full((K,), float(cst), device=device),
                                torch.full((K,), float(csp), device=device),
                                torch.full((K,), float(pol_i), device=device),
                                torch.full((K,), float(is_tims), device=device),
                                torch.full((K,), float(prr), device=device),
                            )
                            pred_np = model.predict_from_graph_tokens(
                                H, a_val, g_mol, adj, atom_elem, m_ret_t, ff_t, fv_t, dag_b, dag_s, dag_d, cond_t, ch_t
                            ).float().cpu().numpy()
                            fg_l = [
                                v14_mod.compute_frag_channel_gate_v14(mr_full_l[ci], ae_np[ci], ch_act)[0] if vg[ci] else None
                                for ci in range(K)
                            ]
                            for sr in grp:
                                mz = np.asarray(sr.ms2_mzs, dtype=np.float64)
                                it = np.asarray(sr.ms2_normalized_intensities, dtype=np.float64)
                                prec = float(sr.precursor_mz)
                                ws_sp = 0.0
                                for ci in range(K):
                                    if vg[ci]:
                                        fn_c = int(recs[ci]["F"])
                                        cal_s, raw_s, _, ws = v14_mod.score_forward_v14_tims_cal(
                                            mz, it, prec, pol_i, ad_c, recs[ci]["mass"], fg_l[ci], pred_np[ci, :fn_c, :]
                                        )
                                        ws_sp = max(ws_sp, ws)
                                        u_raw[ci] += raw_s
                                        w_cal[ci] += ws * cal_s
                                wtot += ws_sp
                                nsp += 1
                        arr_cal = (w_cal / wtot) if wtot > 1e-12 else (u_raw / max(nsp, 1))
                        arr_raw = u_raw / max(nsp, 1)
                        z_cal = n5._zscore(arr_cal, vg)
                        z_raw = n5._zscore(arr_raw, vg)
                        out_sc[mid_s] = n5._zscore(0.55 * z_cal + 0.45 * z_raw, vg)

                del model
                n5._clear_cache(device)
                return out_sc, round(time.time() - tm_m, 2)

            _cal_mult_v12 = 1.0 - (-1.5 * 1e-6)
            def _tims_spec_w_v12(mz: np.ndarray, it: np.ndarray, prec: float, pol_i: int) -> float:
                mzs_c = mz * _cal_mult_v12
                prec_c = float(prec) * _cal_mult_v12
                mx_a = float(np.max(it)) if len(it) else 0.0
                if mx_a <= 1e-12:
                    return 0.0
                kp = (mzs_c >= 40.0) & (mzs_c < prec_c - 1.5) & (it > 0.0)
                if not np.any(kp):
                    return 0.05
                pi_k = it[kp]
                rel = float(np.sum(pi_k)) / mx_a
                nsig = int(np.sum(pi_k >= 0.03 * mx_a))
                ws = (min(1.35, max(0.08, rel / 0.30)) ** 0.55) * (1.0 + 0.04 * min(nsig, 10))
                if pol_i < 0:
                    ws *= 1.15
                return ws

            def _score_dag40_model(model_cls, ckpt_path: Path, is_rrkm: bool, tag_name: str):
                tm_m = time.time()
                with _winpath_compat():
                    raw_ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                model = model_cls(raw_ck.get("cfg")).to(device).eval()
                raw_sd = raw_ck.get("state_dict") or raw_ck.get("model_state_dict") or raw_ck
                sd_f32 = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in raw_sd.items()}
                model.load_state_dict(sd_f32, strict=True)
                del raw_ck, raw_sd, sd_f32

                out_sc: Dict[str, np.ndarray] = {}
                fallback_g_ref = [None]
                _nb_t0_g = globals().get("NB_T0")
                with torch.inference_mode():
                    for idx_m, mid_s in enumerate(active_mids):
                        if globals().get("IS_RERUN") and isinstance(_nb_t0_g, (int, float)) and (time.time() - float(_nb_t0_g)) / 3600.0 > 7.7:
                            print(f"[e007_scorer] Early time guard triggered at mol {idx_m}/{len(active_mids)} for {tag_name}", flush=True)
                            break
                        top25 = all_cands_by_mid[mid_s][:25]
                        _, valid = fp_by_mol[mid_s]
                        K = len(top25)
                        sps = dag_specs_by_mid.get(mid_s) or []
                        if K < 2 or not sps:
                            out_sc[mid_s] = np.zeros(K, dtype=np.float64)
                            continue
                        recs = [dag_rec_cache.get(smi) for smi in top25]
                        vg = np.array([rc is not None and int(rc.get("F", 0)) > 0 and bool(valid[ji]) for ji, rc in enumerate(recs)], dtype=bool)
                        if int(vg.sum()) < 2:
                            out_sc[mid_s] = np.zeros(K, dtype=np.float64)
                            continue

                        H, a_val, g_mol, adj, atom_elem, ae_np, m_ret_t, ff_t, fv_t, dag_b, dag_s, dag_d, mr_full_l = _pack_mol_dag(model, recs, vg, K, fallback_g_ref)
                        cgroups = _group_specs(sps)
                        w_sc = np.zeros(K, dtype=np.float64)
                        u_raw = np.zeros(K, dtype=np.float64)
                        wtot = 0.0
                        nsp = 0
                        for (ad_c, aid, cer, ck_k, cst, csp, pol_i, is_tims, prr), grp in cgroups.items():
                            _, ch_act = v12_mod.get_ion_channel_offsets_v12(ad_c, pol_i)
                            ch_t = torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1)
                            aid_t = torch.full((K,), aid, dtype=torch.long, device=device)
                            ce_t = torch.full((K,), float(cer), device=device)
                            ck_t = torch.full((K,), float(ck_k), device=device)
                            st_t = torch.full((K,), float(cst), device=device)
                            sp_t = torch.full((K,), float(csp), device=device)
                            pol_t = torch.full((K,), float(pol_i), device=device)
                            it_t = torch.full((K,), float(is_tims), device=device)
                            pr_t = torch.full((K,), float(prr), device=device)
                            if is_rrkm:
                                c_ch = model.encode_chem_condition(aid_t, pol_t, it_t, pr_t)
                                c_fl = model.encode_full_condition(aid_t, ce_t, ck_t, st_t, sp_t, pol_t, it_t, pr_t)
                                pred_np = model.predict_from_graph_tokens(
                                    H, a_val, g_mol, adj, atom_elem, m_ret_t, ff_t, fv_t,
                                    dag_b, dag_s, dag_d, c_ch, c_fl, ce_t, st_t, sp_t, ch_t, return_aux=False
                                ).float().cpu().numpy()
                            else:
                                cond_t = model.encode_condition(aid_t, ce_t, ck_t, st_t, sp_t, pol_t, it_t, pr_t)
                                pred_np = model.predict_from_graph_tokens(
                                    H, a_val, g_mol, adj, atom_elem, m_ret_t, ff_t, fv_t,
                                    dag_b, dag_s, dag_d, cond_t, ch_t
                                ).float().cpu().numpy()
                            fg_l = [
                                v12_mod.compute_frag_channel_gate_v12(mr_full_l[ci], ae_np[ci], ch_act)[0] if vg[ci] else None
                                for ci in range(K)
                            ]
                            for sr in grp:
                                mz = np.asarray(sr.ms2_mzs, dtype=np.float64)
                                it = np.asarray(sr.ms2_normalized_intensities, dtype=np.float64)
                                prec = float(sr.precursor_mz)
                                ws = _tims_spec_w_v12(mz, it, prec, pol_i)
                                mzs_cal = mz * _cal_mult_v12
                                prec_cal = prec * _cal_mult_v12
                                for ci in range(K):
                                    if vg[ci]:
                                        fn_c = int(recs[ci]["F"])
                                        _, c75, c10, es = v12_mod.score_forward_v12_multi_metric(
                                            mzs_cal, it, prec_cal, pol_i, ad_c, recs[ci]["mass"], fg_l[ci], pred_np[ci, :fn_c, :]
                                        )
                                        s_c = 0.45 * es + 0.35 * c75 + 0.20 * c10
                                        u_raw[ci] += s_c
                                        w_sc[ci] += ws * s_c
                                wtot += ws
                                nsp += 1
                        arr_out = (w_sc / wtot) if wtot > 1e-12 else (u_raw / max(nsp, 1))
                        out_sc[mid_s] = n5._zscore(arr_out, vg)

                del model
                n5._clear_cache(device)
                return out_sc, round(time.time() - tm_m, 2)

            audit["v14_dag_ckpt"] = Path(v14_ck_p).name
            sc_v14, t_v14 = _score_dag56_model(v14_mod.TimsNPEdgeAttnDAGV14, Path(v14_ck_p), "v14_dag")
            model_scores["v14_dag"] = sc_v14
            used_weights["v14_dag"] = 0.15
            timings["v14_dag"] = t_v14
            print(f"[e007_scorer] Scored v14_dag ({audit['v14_dag_ckpt']}) on {len(sc_v14)} mols in {t_v14:.2f}s (dag_prep={timings['dag_prep']:.2f}s)", flush=True)

            audit["v18_rrkm_ckpt"] = Path(v18_ck_p).name
            sc_v18, t_v18 = _score_dag56_model(v18_mod.TimsNPNeuralRRKM56V18, Path(v18_ck_p), "v18_rrkm")
            model_scores["v18_rrkm"] = sc_v18
            used_weights["v18_rrkm"] = 0.10
            timings["v18_rrkm"] = t_v18
            print(f"[e007_scorer] Scored v18_rrkm ({audit['v18_rrkm_ckpt']}) on {len(sc_v18)} mols in {t_v18:.2f}s", flush=True)

            sc_v12c, t_v12c = _score_dag40_model(v12_mod.GenFwdDAGV12, Path(v12c_ck_p), is_rrkm=False, tag_name="v12c")
            sc_v12b, t_v12b = _score_dag40_model(v12_mod.GenFwdDAGV12, Path(v12b_ck_p), is_rrkm=False, tag_name="v12b")
            sc_v12 = {}
            for mid_s in active_mids:
                _, valid = fp_by_mol[mid_s]
                a_c = sc_v12c.get(mid_s)
                a_b = sc_v12b.get(mid_s)
                if a_c is not None and a_b is not None:
                    sc_v12[mid_s] = n5._zscore(0.55 * a_c + 0.45 * a_b, valid)
                elif a_c is not None:
                    sc_v12[mid_s] = a_c
                elif a_b is not None:
                    sc_v12[mid_s] = a_b
            audit["v12_dag_ckpts"] = [Path(v12c_ck_p).name, Path(v12b_ck_p).name]
            model_scores["v12_dag"] = sc_v12
            used_weights["v12_dag"] = 0.09
            timings["v12_dag"] = round(t_v12c + t_v12b, 2)
            print(f"[e007_scorer] Scored v12_dag ({audit['v12_dag_ckpts']}) on {len(sc_v12)} mols in {timings['v12_dag']:.2f}s", flush=True)

            audit["rrkm_v1_ckpt"] = Path(rk1_ck_p).name
            sc_rk1, t_rk1 = _score_dag40_model(rk1_mod.NeuralRRKMV1, Path(rk1_ck_p), is_rrkm=True, tag_name="rrkm_v1")
            model_scores["rrkm_v1"] = sc_rk1
            used_weights["rrkm_v1"] = 0.06
            timings["rrkm_v1"] = t_rk1
            print(f"[e007_scorer] Scored rrkm_v1 ({audit['rrkm_v1_ckpt']}) on {len(sc_rk1)} mols in {t_rk1:.2f}s", flush=True)
            del dag_rec_cache
    except Exception as e:
        print(f"[e007_scorer] WARN: 4-DAG/RRKM failed ({type(e).__name__}: {e})", flush=True)
        if not globals().get("IS_RERUN"):
            raise

    # Convert every positional numpy vector -> SMILES-keyed dict so Rank-1 swaps never desync indices!
    score_dicts: Dict[str, Dict[str, Dict[str, float]]] = {}
    for m_name, per_mol in model_scores.items():
        d_m: Dict[str, Dict[str, float]] = {}
        for mid, arr in per_mol.items():
            top25 = all_cands_by_mid[mid][:25]
            _, valid = fp_by_mol[mid]
            d_m[mid] = {smi: float(arr[j]) for j, smi in enumerate(top25) if j < len(arr) and valid[j] and math.isfinite(float(arr[j]))}
        score_dicts[m_name] = d_m

    pos_only_mids = set()
    for _mid_t, _g_t in test_df.groupby(test_df["molecule_id"].astype(str), sort=False):
        has_neg = any(
            "neg" in str(im).lower() or str(ad).strip().endswith("-")
            for im, ad in zip(_g_t["ionization_mode"], _g_t["adduct"])
        )
        if not has_neg:
            pos_only_mids.add(str(_mid_t))

    jn4_src_chk = jn4_cache if isinstance(jn4_cache, dict) else {}
    audit["jn4_cache_keys"] = {k: len(jn4_src_chk.get(k) or {}) for k in ("v10", "v9", "cp", "v11")}
    audit["n_jn4_full4"] = sum(
        1 for mid in active_mids
        if all(bool((jn4_src_chk.get(k) or {}).get(mid)) for k in ("v10", "v9", "cp", "v11"))
    )
    audit["models_used"] = used_weights
    audit["model_seconds"] = timings
    audit["all_eight_self_ok"] = all(k in model_scores for k in (
        "em_fpformer", "specconv", "cross_attn", "isoset_crossattn",
        "molgraph_2d", "atompeak_bridge", "fragdiff_emformer", "fragdiff_bridge"
    ))
    audit["status"] = "scored"
    audit["seconds"] = round(time.time() - t0, 2)

    if export_global:
        globals()["_MSLAB_SCORES"] = {
            "score_dicts": score_dicts,
            "raw_npx": raw_npx,
            "active_mids": active_mids,
            "lib_max_map": lib_max_map,
            "pos_only_mids": pos_only_mids,
            "audit": audit,
        }
        (work_dir / "e007_scorer_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
        print(f"[e007_scorer] COMPLETE: {json.dumps(audit, default=str)}", flush=True)
    return {
        "score_dicts": score_dicts,
        "raw_npx": raw_npx,
        "active_mids": active_mids,
        "lib_max_map": lib_max_map,
        "pos_only_mids": pos_only_mids,
        "audit": audit,
    }


try:
    _comp_g = globals().get("COMP")
    _tpq_g = Path(str(_comp_g)) / "test.parquet" if _comp_g is not None and (Path(str(_comp_g)) / "test.parquet").is_file() else None
    run_neon17_e160_12arch_fdb_fusion(
        work_dir=Path("/kaggle/working"),
        sub_path=Path("/kaggle/working/submission.csv"),
        jn4_cache=globals().get("_E160_JN4_CACHE"),
        test_parquet=_tpq_g,
        assets_root=Path("/kaggle/input"),
        lib_shield_tau=0.825,
        export_global=True,
    )
except Exception:
    import traceback
    traceback.print_exc()
    if not globals().get("IS_RERUN"):
        raise
    print("[e007_scorer] failed in rerun: submission.csv kept untouched", flush=True)
'''


CELL42_ADJUDICATOR_AND_FUSION_E007 = '''
# ===== e007 Polarity-Aware 26-Model R1 Adjudicator v4 (PosUnanimous-Agreed + NegDual Guard) + 13-Family wRRF + Bemis-Murcko Consensus R2-25 (KEEP1) =====
E007_START_MAX_H = 8.75
E007_LIB_GUARD_R1 = 0.825
E007_LIB_GUARD_R25 = 0.800
E007_CAP_BLIND = 16
E007_CAP_NEGDUAL = 12
E007_CAP_POS_UNAN = 8
E007_CAP_NPX = 5
E007_W_LOG = 0.34
E007_RRF_ALPHA = 0.28
E007_MURCKO_W = 0.03

_E007_COS8_W = {
    "em_fpformer": 0.19,
    "specconv": 0.15,
    "cross_attn": 0.10,
    "isoset_crossattn": 0.07,
    "molgraph_2d": 0.07,
    "atompeak_bridge": 0.11,
    "fragdiff_emformer": 0.21,
    "fragdiff_bridge": 0.10,
}
_E007_JN4_W = [("v10", 0.48), ("v9", 0.22), ("cp", 0.16), ("v11", 0.14)]
_E007_FAM_W_POS = {
    "gl_tims": 0.09, "ice_5090": 0.09,
    "v14_dag": 0.12, "v18_rrkm": 0.08, "v12_dag": 0.07, "rrkm_v1": 0.05,
    "cos8": 0.16, "jn4": 0.13, "tims_cross_iso": 0.08, "ms2clip_v2": 0.06,
    "dreams": 0.04, "phys": 0.015, "npx": 0.015,
}
_E007_FAM_W_NEG = {
    "gl_tims": 0.04, "ice_5090": 0.04,
    "v14_dag": 0.14, "v18_rrkm": 0.10, "v12_dag": 0.07, "rrkm_v1": 0.05,
    "cos8": 0.14, "jn4": 0.12, "tims_cross_iso": 0.12, "ms2clip_v2": 0.10,
    "dreams": 0.05, "phys": 0.015, "npx": 0.015,
}
_E007_BAD_SMIS = frozenset(("", "C", "CC", "CCC"))


def _e007_chem_helpers():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    f_cache, k_cache = {}, {}

    def formula(s: str):
        if s not in f_cache:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                f_cache[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
            except Exception:
                f_cache[s] = None
        return f_cache[s]

    def key(s: str):
        if s not in k_cache:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                if m is None:
                    k_cache[s] = None
                else:
                    Chem.RemoveStereochemistry(m)
                    k_cache[s] = Chem.MolToInchiKey(te.Canonicalize(m))[:14]
            except Exception:
                k_cache[s] = None
        return k_cache[s]

    return formula, key


def _e007_zvec(L, d):
    if not d:
        return None
    vals = np.array([float(d[s]) if (s in d and d[s] is not None and math.isfinite(float(d[s]))) else np.nan for s in L], dtype=np.float64)
    ok = np.isfinite(vals)
    if int(ok.sum()) < 2:
        return None
    sd = float(np.std(vals[ok]))
    if sd < 1e-9:
        return None
    return np.where(ok, (vals - float(np.mean(vals[ok]))) / sd, 0.0)


def _e007_zvec_arr(arr: np.ndarray, ok: np.ndarray) -> Optional[np.ndarray]:
    if int(ok.sum()) < 2:
        return None
    sd = float(np.std(arr[ok]))
    if sd < 1e-9:
        return None
    return np.where(ok, (arr - float(np.mean(arr[ok]))) / sd, 0.0)


def _e007_sim_z(L: list, dg: dict, di: dict) -> Optional[np.ndarray]:
    """Blend GLACIER TimsTOF and 5090 ICEBERG-IntenGNN per-slate z-scores."""
    gl_z = _e007_zvec(L, dg)
    ice_z = _e007_zvec(L, di)
    if gl_z is not None and ice_z is not None:
        return 0.65 * gl_z + 0.35 * ice_z
    return gl_z if gl_z is not None else ice_z


def _e007_murcko_consensus(top25: list, z_ens: np.ndarray, key_fn) -> Optional[np.ndarray]:
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors, rdMolDescriptors
        from rdkit.Chem.Scaffolds import MurckoScaffold
        RDLogger.DisableLog("rdApp.*")
    except Exception:
        return None
    K = len(top25)
    if K < 2 or z_ens is None or len(z_ens) != K:
        return None
    sh = 2.0 * np.asarray(z_ens, dtype=np.float64)
    sh = sh - np.max(sh)
    p = np.exp(np.clip(sh, -30.0, 0.0))
    psum = float(np.sum(p))
    if not math.isfinite(psum) or psum <= 1e-12:
        return None
    p /= psum

    mk_iks = [None] * K
    n_rings = np.zeros(K, dtype=np.float64)
    n_arom = np.zeros(K, dtype=np.float64)
    fsp3 = np.zeros(K, dtype=np.float64)
    valid_m = np.zeros(K, dtype=bool)
    best_p_by_ik: Dict[str, tuple] = {}

    for j, smi in enumerate(top25):
        try:
            m = Chem.MolFromSmiles(smi) if smi and smi not in _E007_BAD_SMIS else None
            if m is None:
                continue
            Chem.RemoveStereochemistry(m)
            nr = float(rdMolDescriptors.CalcNumRings(m))
            na = float(rdMolDescriptors.CalcNumAromaticRings(m))
            fs = float(Descriptors.FractionCSP3(m))
            n_rings[j], n_arom[j], fsp3[j] = nr, na, fs
            sc = MurckoScaffold.GetScaffoldForMol(m)
            mk_ik = Chem.MolToInchiKey(sc)[:14] if (sc is not None and sc.GetNumAtoms() > 0) else "ACYCLIC"
            mk_iks[j] = mk_ik
            valid_m[j] = True
            ik = key_fn(smi) or f"__row_{j}"
            pj = float(p[j])
            if ik not in best_p_by_ik or pj > best_p_by_ik[ik][0]:
                best_p_by_ik[ik] = (pj, mk_ik)
        except Exception:
            continue

    if int(valid_m.sum()) < 2:
        return None

    mk_post: Dict[str, float] = {}
    for _, (pj, mk_ik) in best_p_by_ik.items():
        if mk_ik is not None:
            mk_post[mk_ik] = mk_post.get(mk_ik, 0.0) + pj

    p_v = np.where(valid_m, p, 0.0)
    pv_s = float(np.sum(p_v))
    if pv_s <= 1e-12:
        return None
    p_v /= pv_s
    e_nr = float(np.sum(p_v * n_rings))
    e_na = float(np.sum(p_v * n_arom))
    e_fs = float(np.sum(p_v * fsp3))

    log_mp = np.zeros(K, dtype=np.float64)
    topo = np.zeros(K, dtype=np.float64)
    for j in range(K):
        if valid_m[j]:
            mp = mk_post.get(mk_iks[j], float(p[j]))
            log_mp[j] = math.log(max(mp, 0.0) + 1e-4)
            topo[j] = -abs(n_rings[j] - e_nr) - abs(n_arom[j] - e_na) - 2.0 * abs(fsp3[j] - e_fs)

    z_mp = _e007_zvec_arr(log_mp, valid_m)
    z_tp = _e007_zvec_arr(topo, valid_m)
    if z_mp is None and z_tp is None:
        return None
    comb = (0.70 * (z_mp if z_mp is not None else 0.0)) + (0.30 * (z_tp if z_tp is not None else 0.0))
    return _e007_zvec_arr(comb, valid_m)


def _e007_family_signals(top25, mid, score_dicts, jn4_src):
    K = len(top25)
    cos_wsum, cos_acc = 0.0, np.zeros(K, dtype=np.float64)
    for cname, cw in _E007_COS8_W.items():
        zc = _e007_zvec(top25, (score_dicts.get(cname) or {}).get(mid))
        if zc is not None:
            cos_acc += cw * zc
            cos_wsum += cw
    z_cos8 = _e007_zvec_arr(cos_acc / cos_wsum, np.ones(K, dtype=bool)) if cos_wsum > 0 else None

    jn_wsum, jn_acc = 0.0, np.zeros(K, dtype=np.float64)
    for jname, jw in _E007_JN4_W:
        zj = _e007_zvec(top25, (jn4_src.get(jname) or {}).get(mid))
        if zj is not None:
            jn_acc += jw * zj
            jn_wsum += jw
    z_jn4 = _e007_zvec_arr(jn_acc / jn_wsum, np.ones(K, dtype=bool)) if jn_wsum > 0 else None

    z_tci = _e007_zvec(top25, (score_dicts.get("tims_cross_iso") or {}).get(mid))
    z_clip = _e007_zvec(top25, (score_dicts.get("ms2clip_v2") or {}).get(mid))
    z_dreams = _e007_zvec(top25, (score_dicts.get("dreams_fp") or {}).get(mid))
    z_phys = _e007_zvec(top25, (score_dicts.get("physbreak") or {}).get(mid))
    z_npx = _e007_zvec(top25, (score_dicts.get("npx") or {}).get(mid))
    z_v14 = _e007_zvec(top25, (score_dicts.get("v14_dag") or {}).get(mid))
    z_v18 = _e007_zvec(top25, (score_dicts.get("v18_rrkm") or {}).get(mid))
    z_v12 = _e007_zvec(top25, (score_dicts.get("v12_dag") or {}).get(mid))
    z_rk1 = _e007_zvec(top25, (score_dicts.get("rrkm_v1") or {}).get(mid))

    def _wcomb(pairs):
        acc, ws = np.zeros(K, dtype=np.float64), 0.0
        for zv, w in pairs:
            if zv is not None:
                acc += w * zv
                ws += w
        return _e007_zvec_arr(acc / ws, np.ones(K, dtype=bool)) if ws > 0 else None

    z_dag56 = _wcomb([(z_v14, 0.60), (z_v18, 0.40)])
    z_dag40 = _wcomb([(z_v12, 0.60), (z_rk1, 0.40)])
    z_dag4 = _wcomb([(z_v14, 0.32), (z_v18, 0.22), (z_v12, 0.26), (z_rk1, 0.20)])

    return dict(
        z_cos8=z_cos8, z_jn4=z_jn4, z_tci=z_tci, z_clip=z_clip,
        z_dreams=z_dreams, z_phys=z_phys, z_npx=z_npx,
        z_v14=z_v14, z_v18=z_v18, z_v12=z_v12, z_rk1=z_rk1,
        z_dag56=z_dag56, z_dag40=z_dag40, z_dag4=z_dag4,
    )


def _e007_run_r1_adjudicator(work_dir: Path, sub_path: Path, score_bundle: dict, c2_state: dict, rerun: bool, guard: Optional[float]) -> dict:
    t0 = time.time()
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in sub.columns else "predicted_smiles"
    ids = [str(m) for m in sub["molecule_id"]]
    lib_max_map = score_bundle["lib_max_map"]
    pos_only_mids = score_bundle["pos_only_mids"]
    score_dicts = score_bundle["score_dicts"]
    raw_npx = score_bundle["raw_npx"]

    ice_out = c2_state.get("_ice_out") or {}
    gl_out = c2_state.get("_gl_out") or {}
    jn4_src = {
        "v10": c2_state.get("_v10_out") or {},
        "v9": c2_state.get("_v9_out") or {},
        "cp": c2_state.get("_cp_out") or {},
        "v11": c2_state.get("_v11_out") or {},
    }
    formula, key = _e007_chem_helpers()

    blind_primary, blind_rescue, negdual_cands, pos_unan_cands, npx_cands = [], [], [], [], []
    n_vetoed = 0
    for row in sub.itertuples(index=False):
        mid = str(row.molecule_id)
        L0 = [s.strip() for s in str(getattr(row, col)).split(";") if s.strip()]
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or L[0] in _E007_BAD_SMIS:
            continue
        if guard is not None and lib_max_map.get(mid, 0.0) >= guard:
            continue
        lead = L[0]
        fl, kl = formula(lead), key(lead)
        if not fl or not kl:
            continue
        same_idx = [r for r in range(1, len(L)) if L[r] not in _E007_BAD_SMIS and formula(L[r]) == fl and key(L[r]) is not None and key(L[r]) != kl]
        if not same_idx:
            continue

        fams = _e007_family_signals(L, mid, score_dicts, jn4_src)
        z_cos8, z_jn4, z_tci, z_clip, z_dr, z_ph = (
            fams["z_cos8"], fams["z_jn4"], fams["z_tci"], fams["z_clip"], fams["z_dreams"], fams["z_phys"]
        )
        z_v14, z_v18, z_dag56, z_dag40, z_dag4 = (
            fams["z_v14"], fams["z_v18"], fams["z_dag56"], fams["z_dag40"], fams["z_dag4"]
        )
        raw_nx_m = raw_npx.get(mid) or {}

        di, dg = ice_out.get(mid) or {}, gl_out.get(mid) or {}
        has_ice_gl = any(v is not None for v in di.values()) or any(v is not None for v in dg.values())
        is_pos_only = mid in pos_only_mids

        jn_dicts = [jn4_src[k].get(mid) or {} for k, _ in _E007_JN4_W]
        has_all_jn = all(bool(d) for d in jn_dicts)
        jn_zn = [_e007_zvec(L, d) for d in jn_dicts]

        # Arm A: ICE-blind lists
        if not has_ice_gl and has_all_jn and all(z is not None for z in jn_zn):
            rl = [jn_dicts[k].get(lead) for k in range(4)]
            if all(v is not None and math.isfinite(float(v)) for v in rl):
                rl_f = [float(v) for v in rl]
                best_p, best_res = None, None
                for r in same_idx:
                    c = L[r]
                    rc = [jn_dicts[k].get(c) for k in range(4)]
                    if not all(v is not None and math.isfinite(float(v)) for v in rc):
                        continue
                    rc_f = [float(v) for v in rc]
                    beats = sum(x > y for x, y in zip(rc_f, rl_f))
                    agreed_jn = min(float(z[r] - z[0]) for z in jn_zn)
                    fused_jn = sum(w * float(z[r] - z[0]) for (_, w), z in zip(_E007_JN4_W, jn_zn))
                    d_cos = float(z_cos8[r] - z_cos8[0]) if z_cos8 is not None else 0.0
                    d_tci = float(z_tci[r] - z_tci[0]) if z_tci is not None else 0.0
                    d_clip = float(z_clip[r] - z_clip[0]) if z_clip is not None else 0.0
                    d_dr = float(z_dr[r] - z_dr[0]) if z_dr is not None else 0.0
                    d_ph = float(z_ph[r] - z_ph[0]) if z_ph is not None else 0.0
                    d_56 = float(z_dag56[r] - z_dag56[0]) if z_dag56 is not None else 0.0
                    d_40 = float(z_dag40[r] - z_dag40[0]) if z_dag40 is not None else 0.0
                    d_d4 = float(z_dag4[r] - z_dag4[0]) if z_dag4 is not None else 0.0

                    if beats == 4:
                        if z_cos8 is not None and d_cos < -0.15 and (
                            (z_dr is not None and d_dr < -0.10)
                            or (z_ph is not None and d_ph < -0.10)
                            or (z_clip is not None and d_clip < -0.15)
                            or (z_tci is not None and d_tci < -0.15)
                            or (z_dag4 is not None and d_d4 < -0.20)
                        ):
                            n_vetoed += 1
                            continue
                        tup = (agreed_jn, fused_jn, -r, r, c)
                        if best_p is None or tup[:3] > best_p[:3]:
                            best_p = tup
                    elif beats >= 3 and r <= 9 and z_cos8 is not None and d_cos > 0.30:
                        dr_ok = (z_dr is None) or (d_dr > 0.35)
                        ph_ok = (z_ph is None) or (d_ph > 0.20)
                        dag4_res_ok = (
                            z_dag4 is not None and d_d4 > 0.45
                            and (z_dag56 is None or d_56 > 0.25)
                            and (z_dag40 is None or d_40 > 0.20)
                        )
                        alt_ok = (
                            (dr_ok and ph_ok and (z_dr is not None or z_ph is not None))
                            or (z_clip is not None and d_clip > 0.35)
                            or (z_tci is not None and d_tci > 0.35)
                            or dag4_res_ok
                        )
                        if alt_ok:
                            tup_r = (fused_jn + d_cos + d_dr + 0.5 * d_ph + 0.8 * d_clip + 0.9 * d_tci + 1.0 * d_d4, -r, r, c)
                            if best_res is None or tup_r[:2] > best_res[:2]:
                                best_res = tup_r
                if best_p is not None:
                    blind_primary.append((best_p[0], best_p[1], mid, lead, best_p[4], int(best_p[3] + 1), "blind_c2a"))
                elif best_res is not None:
                    blind_rescue.append((best_res[0], mid, lead, best_res[3], int(best_res[2] + 1), "blind_rescue"))

        # Arm B-NegDual: STRICTLY ~pos_only ICE-covered lists with GLACIER+ICEBERG strong-opposition guard
        elif has_ice_gl and not is_pos_only:
            assert mid not in pos_only_mids, "CRITICAL: pos_only leaked into Arm B-NegDual!"
            v10d = jn4_src["v10"].get(mid) or {}
            v10_lead = v10d.get(lead)
            if v10_lead is not None and z_jn4 is not None and z_cos8 is not None and (z_dr is not None or z_ph is not None):
                sim_z = _e007_sim_z(L, dg, di)
                best_nd = None
                for r in same_idx:
                    if r > 5:
                        continue
                    if sim_z is not None and (float(sim_z[0]) - float(sim_z[r])) > 0.85:
                        continue
                    c = L[r]
                    v10_c = v10d.get(c)
                    if v10_c is None or not (float(v10_c) > float(v10_lead)):
                        continue
                    d_jn = float(z_jn4[r] - z_jn4[0])
                    d_cos = float(z_cos8[r] - z_cos8[0])
                    d_tci = float(z_tci[r] - z_tci[0]) if z_tci is not None else 0.0
                    d_clip = float(z_clip[r] - z_clip[0]) if z_clip is not None else 0.0
                    d_dr = float(z_dr[r] - z_dr[0]) if z_dr is not None else 0.0
                    d_ph = float(z_ph[r] - z_ph[0]) if z_ph is not None else 0.0
                    d_v14 = float(z_v14[r] - z_v14[0]) if z_v14 is not None else 0.0
                    d_v18 = float(z_v18[r] - z_v18[0]) if z_v18 is not None else 0.0
                    d_56 = float(z_dag56[r] - z_dag56[0]) if z_dag56 is not None else 0.0
                    d_40 = float(z_dag40[r] - z_dag40[0]) if z_dag40 is not None else 0.0
                    dr_ok = (z_dr is None) or (d_dr > 0.20)
                    ph_ok = (z_ph is None) or (d_ph > 0.10)
                    clip_ok = (z_clip is None) or (d_clip > 0.20)
                    tci_ok = (z_tci is None) or (d_tci > 0.15)
                    if z_v14 is not None and z_v18 is not None:
                        d_56min = min(d_v14, d_v18)
                    elif z_v14 is not None:
                        d_56min = d_v14
                    elif z_v18 is not None:
                        d_56min = d_v18
                    else:
                        d_56min = 0.0
                    dag56_ok = (z_dag56 is None) or (d_56 > 0.22 and d_56min > 0.05)
                    dag40_ok = (z_dag40 is None) or (d_40 > 0.0)
                    if d_jn > 0.30 and d_cos > 0.25 and dr_ok and ph_ok and clip_ok and tci_ok and dag56_ok and dag40_ok:
                        margin = d_jn + d_cos + d_dr + 0.5 * d_ph + 0.8 * d_clip + 0.9 * d_tci + 1.0 * d_56 + 0.6 * d_40
                        tup_nd = (margin, -r, r, c)
                        if best_nd is None or tup_nd[:2] > best_nd[:2]:
                            best_nd = tup_nd
                if best_nd is not None:
                    negdual_cands.append((best_nd[0], mid, lead, best_nd[3], int(best_nd[2] + 1), "negdual_11fam"))

        # Arm B-PosUnanimous-Agreed: GLACIER + 5090 ICEBERG MUST agree/tie (sim_z[r] >= sim_z[0])
        elif has_ice_gl and is_pos_only:
            sim_z = _e007_sim_z(L, dg, di)
            if sim_z is not None and z_v14 is not None and z_v18 is not None and z_dag40 is not None and z_jn4 is not None and z_cos8 is not None:
                best_pos = None
                for r in same_idx:
                    if r > 4:
                        continue
                    if (float(sim_z[r]) - float(sim_z[0])) < 0.0:
                        continue
                    d_v14 = float(z_v14[r] - z_v14[0])
                    d_v18 = float(z_v18[r] - z_v18[0])
                    d_56 = float(z_dag56[r] - z_dag56[0]) if z_dag56 is not None else (0.60 * d_v14 + 0.40 * d_v18)
                    d_40 = float(z_dag40[r] - z_dag40[0])
                    d_d4 = float(z_dag4[r] - z_dag4[0]) if z_dag4 is not None else (0.55 * d_56 + 0.45 * d_40)
                    if min(d_v14, d_v18) < 0.20 or d_56 < 0.42 or d_40 < 0.25 or d_d4 < 0.42:
                        continue
                    d_jn = float(z_jn4[r] - z_jn4[0])
                    d_cos = float(z_cos8[r] - z_cos8[0])
                    if d_jn < 0.30 or d_cos < 0.15:
                        continue
                    if z_tci is not None and float(z_tci[r] - z_tci[0]) < -0.10:
                        continue
                    if z_clip is not None and float(z_clip[r] - z_clip[0]) < -0.10:
                        continue
                    d_tci = float(z_tci[r] - z_tci[0]) if z_tci is not None else None
                    d_clip = float(z_clip[r] - z_clip[0]) if z_clip is not None else None
                    if d_tci is not None and d_clip is not None:
                        d_5090 = 0.55 * d_tci + 0.45 * d_clip
                    elif d_tci is not None:
                        d_5090 = d_tci
                    elif d_clip is not None:
                        d_5090 = d_clip
                    else:
                        d_5090 = None
                    if d_5090 is not None and d_5090 < 0.20:
                        continue

                    d_dr_opt = float(z_dr[r] - z_dr[0]) if z_dr is not None else None
                    d_ph_opt = float(z_ph[r] - z_ph[0]) if z_ph is not None else None
                    avail_fams = [v for v in (d_56, d_40, d_jn, d_cos, d_5090, d_dr_opt, d_ph_opt) if v is not None]
                    req_votes = 6 if len(avail_fams) >= 7 else max(len(avail_fams) - 1, 1)
                    if sum(v > 0.15 for v in avail_fams) < req_votes:
                        continue

                    d_5090_val = 0.0 if d_5090 is None else d_5090
                    d_dr = 0.0 if d_dr_opt is None else d_dr_opt
                    d_ph = 0.0 if d_ph_opt is None else d_ph_opt
                    d_sim = float(sim_z[r] - sim_z[0])
                    margin = 1.0 * d_56 + 0.8 * d_40 + 0.85 * d_jn + 0.75 * d_5090_val + 0.65 * d_cos + 0.35 * d_dr + 0.25 * d_ph + 0.25 * d_sim
                    tup_p = (margin, -r, r, L[r])
                    if best_pos is None or tup_p[:2] > best_pos[:2]:
                        best_pos = tup_p
                if best_pos is not None:
                    pos_unan_cands.append((best_pos[0], mid, lead, best_pos[3], int(best_pos[2] + 1), "pos_unan_agreed"))

        # Arm C-NPX: Stereo-free synthetic-decoy override
        nx_lead = raw_nx_m.get(lead)
        if nx_lead is not None and nx_lead < -2.4 and z_cos8 is not None and z_jn4 is not None:
            best_nx = None
            for r in same_idx:
                if r > 3:
                    continue
                c = L[r]
                nx_c = raw_nx_m.get(c)
                if nx_c is not None and nx_c > 0.8 and (z_cos8[r] - z_cos8[0]) > 0.20 and (z_jn4[r] - z_jn4[0]) > 0.15:
                    tup_nx = (float(nx_c - nx_lead), -r, r, c)
                    if best_nx is None or tup_nx[:2] > best_nx[:2]:
                        best_nx = tup_nx
            if best_nx is not None:
                npx_cands.append((best_nx[0], mid, lead, best_nx[3], int(best_nx[2] + 1), "npx_decoy"))

    blind_primary.sort(reverse=True)
    blind_rescue.sort(reverse=True)
    negdual_cands.sort(reverse=True)
    pos_unan_cands.sort(reverse=True)
    npx_cands.sort(reverse=True)

    selected = []
    used_mids = set()
    for item in (blind_primary + [(-1e9, x[0], x[1], x[2], x[3], x[4], x[5]) for x in blind_rescue])[:E007_CAP_BLIND]:
        mid, lead, chal, rk, br = item[2], item[3], item[4], item[5], item[6]
        if mid not in used_mids:
            used_mids.add(mid)
            selected.append(dict(mid=mid, lead=lead, chal=chal, rank=rk, branch=br))
    for _, mid, lead, chal, rk, br in negdual_cands[:E007_CAP_NEGDUAL]:
        if mid not in used_mids:
            used_mids.add(mid)
            selected.append(dict(mid=mid, lead=lead, chal=chal, rank=rk, branch=br))
    for _, mid, lead, chal, rk, br in pos_unan_cands[:E007_CAP_POS_UNAN]:
        if mid not in used_mids:
            used_mids.add(mid)
            selected.append(dict(mid=mid, lead=lead, chal=chal, rank=rk, branch=br))
    for _, mid, lead, chal, rk, br in npx_cands[:E007_CAP_NPX]:
        if mid not in used_mids:
            used_mids.add(mid)
            selected.append(dict(mid=mid, lead=lead, chal=chal, rank=rk, branch=br))

    picks = {e["mid"]: (e["lead"], e["chal"]) for e in selected}
    for e in selected:
        assert key(e["lead"]) != key(e["chal"]) and e["lead"] != e["chal"]

    def _swap(m, x):
        if m not in picks:
            return x
        L = [t.strip() for t in str(x).split(";") if t.strip()]
        lead, chal = picks[m]
        assert L and L[0] == lead and chal in L[1:], (m, lead, chal)
        return ";".join([chal, lead] + [t for t in L[1:] if t != chal])

    res = sub.assign(**{col: [_swap(m, x) for m, x in zip(ids, sub[col])]})
    assert list(res["molecule_id"]) == list(sub["molecule_id"])
    for a, b in zip(sub[col], res[col]):
        la, lb = [t for t in str(a).split(";") if t], [t for t in str(b).split(";") if t]
        assert sorted(la) == sorted(lb)
        if a != b:
            assert len(set(lb)) == len(lb)

    r1_audit = dict(
        rerun=rerun, guard=guard, blind_vetoed=n_vetoed,
        fired_total=len(selected),
        fired_blind=sum("blind" in e["branch"] for e in selected),
        fired_negdual=sum(e["branch"] == "negdual_11fam" for e in selected),
        fired_pos_unan=sum(e["branch"] == "pos_unan_agreed" for e in selected),
        fired_npx=sum(e["branch"] == "npx_decoy" for e in selected),
        seconds=round(time.time() - t0, 2),
        fired=selected,
    )
    (work_dir / "c2a_real_audit.json").write_text(json.dumps(r1_audit, indent=2, default=str), encoding="utf-8")
    if rerun and picks:
        shutil.copyfile(sub_path, work_dir / "submission_pre_r1adj.csv")
        tmp = sub_path.with_name("submission.r1adj_tmp.csv")
        res.to_csv(tmp, index=False)
        assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
        os.replace(tmp, sub_path)
    elif not rerun:
        res.to_csv(work_dir / "c2_real_dryrun.csv", index=False)
    print(f"[e007_r1adj] {json.dumps({k: v for k, v in r1_audit.items() if k != 'fired'}, default=str)}", flush=True)
    return r1_audit


def _e007_run_r2_25_fusion(work_dir: Path, sub_path: Path, score_bundle: dict, c2_state: dict, lib_shield_tau: Optional[float]) -> dict:
    t0 = time.time()
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in sub.columns else "predicted_smiles"
    score_dicts = score_bundle["score_dicts"]
    lib_max_map = score_bundle["lib_max_map"]
    pos_only_mids = score_bundle["pos_only_mids"]
    active_set = set(score_bundle["active_mids"])
    ice_out = c2_state.get("_ice_out") or {}
    gl_out = c2_state.get("_gl_out") or {}
    jn4_src = {
        "v10": c2_state.get("_v10_out") or {},
        "v9": c2_state.get("_v9_out") or {},
        "cp": c2_state.get("_cp_out") or {},
        "v11": c2_state.get("_v11_out") or {},
    }
    _, key_fn = _e007_chem_helpers()

    def _wrrf(cols: list, ws: list, k_rrf: float = 4.0) -> Optional[np.ndarray]:
        if not cols or not ws:
            return None
        K_m = len(cols[0])
        acc = np.zeros(K_m, dtype=np.float64)
        wsum = 0.0
        for v, fw in zip(cols, ws):
            if v is None or fw <= 0.0:
                continue
            ord_c = np.argsort(-v, kind="stable")
            for rnk, idx in enumerate(ord_c):
                acc[idx] += float(fw) / (k_rrf + float(rnk))
            wsum += float(fw)
        if wsum <= 0.0:
            return None
        return _e007_zvec_arr(acc / wsum, np.ones(K_m, dtype=bool))

    new_preds, n_reranked, n_top5_changed, n_r1_moved, n_pos_mols, n_neg_mols, n_murcko_used, n_ice_gl_fused = [], 0, 0, 0, 0, 0, 0, 0
    for row in sub.itertuples(index=False):
        mid = str(row.molecule_id)
        raw = str(getattr(row, col))
        sep = ";" if ";" in raw else " "
        cands = [s.strip() for s in raw.split(sep) if s.strip()]
        if mid not in active_set or len(cands) < 3 or (lib_shield_tau is not None and lib_max_map.get(mid, 0.0) >= lib_shield_tau):
            new_preds.append(sep.join(cands))
            continue

        top25 = cands[:25]
        K = len(top25)
        fams = _e007_family_signals(top25, mid, score_dicts, jn4_src)
        z_gl = _e007_zvec(top25, gl_out.get(mid))
        z_ice = _e007_zvec(top25, ice_out.get(mid))
        fam_map = {
            "gl_tims": z_gl,
            "ice_5090": z_ice,
            "v14_dag": fams["z_v14"],
            "v18_rrkm": fams["z_v18"],
            "v12_dag": fams["z_v12"],
            "rrkm_v1": fams["z_rk1"],
            "cos8": fams["z_cos8"],
            "jn4": fams["z_jn4"],
            "tims_cross_iso": fams["z_tci"],
            "ms2clip_v2": fams["z_clip"],
            "dreams": fams["z_dreams"],
            "phys": fams["z_phys"],
            "npx": fams["z_npx"],
        }
        is_pos_only = mid in pos_only_mids
        fam_w = _E007_FAM_W_POS if is_pos_only else _E007_FAM_W_NEG
        if is_pos_only:
            n_pos_mols += 1
        else:
            n_neg_mols += 1

        w_acc, sig_acc = 0.0, np.zeros(K, dtype=np.float64)
        rrf_cols, rrf_ws = [], []
        for fk, fw in fam_w.items():
            zv = fam_map[fk]
            if zv is not None:
                sig_acc += fw * zv
                w_acc += fw
                rrf_cols.append(zv)
                rrf_ws.append(fw)

        if w_acc <= 0.0:
            new_preds.append(sep.join(cands))
            continue

        ok_all = np.ones(K, dtype=bool)
        z_lin = _e007_zvec_arr(sig_acc / w_acc, ok_all)
        if z_lin is None:
            new_preds.append(sep.join(cands))
            continue

        if z_gl is not None or z_ice is not None:
            n_ice_gl_fused += 1

        z_rrf = _wrrf(rrf_cols, rrf_ws, k_rrf=4.0) if E007_RRF_ALPHA > 0.0 else None
        if z_rrf is not None:
            sig0_tmp = _e007_zvec_arr((1.0 - E007_RRF_ALPHA) * z_lin + E007_RRF_ALPHA * z_rrf, ok_all)
            sig0 = z_lin if sig0_tmp is None else sig0_tmp
        else:
            sig0 = z_lin

        z_mk = _e007_murcko_consensus(top25, sig0, key_fn) if E007_MURCKO_W > 0.0 else None
        if z_mk is not None:
            n_murcko_used += 1
            sig_mk = _e007_zvec_arr(sig0 + E007_MURCKO_W * z_mk, ok_all)
            sig = sig0 if sig_mk is None else sig_mk
        else:
            sig = sig0

        ix = np.arange(K, dtype=np.float64)
        sc = -np.log1p(ix) + E007_W_LOG * sig
        # STRICT KEEP1=True (Post-Adjudicator Rank-1 stays locked!)
        order = np.concatenate([[0], 1 + np.argsort(-sc[1:], kind="stable")])
        reordered = [top25[i] for i in order]
        assert reordered[0] == top25[0], "KEEP1 violation in R2-25 fusion!"
        if reordered != top25:
            n_reranked += 1
            if reordered[0] != top25[0]:
                n_r1_moved += 1
            if reordered[:5] != top25[:5]:
                n_top5_changed += 1
        new_preds.append(sep.join(reordered + cands[25:]))

    new_df = sub.assign(**{col: new_preds})
    assert list(new_df["molecule_id"]) == list(sub["molecule_id"])
    for a, b in zip(sub[col], new_df[col]):
        assert sorted(t for t in str(a).split(";") if t) == sorted(t for t in str(b).split(";") if t)
        assert str(a).split(";")[0] == str(b).split(";")[0]

    if n_reranked > 0:
        shutil.copyfile(sub_path, work_dir / "submission_pre_e007_fuse.csv")
        tmp = sub_path.with_name("submission.e007_tmp.csv")
        new_df.to_csv(tmp, index=False)
        assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(new_df)
        os.replace(tmp, sub_path)
    f_audit = dict(
        status=("written" if n_reranked > 0 else "unchanged"),
        reranked=n_reranked, top5_changed=n_top5_changed, r1_moved=n_r1_moved,
        pos_only_fused=n_pos_mols, neg_or_dual_fused=n_neg_mols,
        murcko_used=n_murcko_used,
        ice_gl_fused=n_ice_gl_fused,
        seconds=round(time.time() - t0, 2),
    )
    (work_dir / "e007_r25_audit.json").write_text(json.dumps(f_audit, indent=2, default=str), encoding="utf-8")
    print(f"[e007_r25] {json.dumps(f_audit)}", flush=True)
    return f_audit


def _run_e007_cell42():
    import tempfile
    nb_t0 = globals().get("NB_T0")
    rerun = bool(globals().get("IS_RERUN"))
    if rerun and isinstance(nb_t0, (int, float)) and (time.time() - float(nb_t0)) / 3600.0 > E007_START_MAX_H:
        print("[e007_cell42] skipped due to session guard", flush=True)
        return

    sb = globals().get("_MSLAB_SCORES")
    c2s = globals().get("_C2_E160_STATE") or {}
    assert isinstance(sb, dict), "_MSLAB_SCORES missing!"
    work_dir = Path("/kaggle/working")
    sub_path = work_dir / "submission.csv"

    _r1_aud = _e007_run_r1_adjudicator(work_dir, sub_path, sb, c2s, rerun=rerun, guard=(E007_LIB_GUARD_R1 if rerun else None))
    _r25_aud = _e007_run_r2_25_fusion(work_dir, sub_path, sb, c2s, lib_shield_tau=E007_LIB_GUARD_R25)

    if not rerun:
        sub_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        col = "smiles" if "smiles" in sub_df.columns else "predicted_smiles"
        v10_keys = set((c2s.get("_v10_out") or {}).keys())
        cand_rows = sub_df[sub_df[col].map(lambda s: len([x for x in str(s).split(";") if x]) >= 3)].copy()
        in_jn4 = cand_rows[cand_rows["molecule_id"].astype(str).isin(v10_keys)]
        sample4 = (in_jn4.head(4) if len(in_jn4) >= 1 else cand_rows.head(4)).copy()
        assert len(sample4) >= 1, "No 3+ candidate rows for commit smoke test!"
        _comp_g = globals().get("COMP")
        _tpq_g = Path(str(_comp_g)) / "test.parquet" if _comp_g is not None and (Path(str(_comp_g)) / "test.parquet").is_file() else None
        with tempfile.TemporaryDirectory(prefix="e007_st_") as td:
            tdp = Path(td)
            st_sub = tdp / "submission.csv"
            sample4.to_csv(st_sub, index=False)
            sb_st = run_neon17_e160_12arch_fdb_fusion(
                work_dir=tdp, sub_path=st_sub, jn4_cache=globals().get("_E160_JN4_CACHE"),
                test_parquet=_tpq_g, assets_root=Path("/kaggle/input"),
                lib_shield_tau=0.825, lib_shield_override={}, export_global=False,
            )
            aud_st = sb_st["audit"]
            assert aud_st.get("all_eight_self_ok") is True, f"Expected all 8 cosmorin models, got {aud_st.get('models_used')}"
            for req_m in ("dreams_fp", "physbreak", "npx", "ms2clip_v2", "tims_cross_iso", "v14_dag", "v18_rrkm", "v12_dag", "rrkm_v1"):
                assert req_m in aud_st.get("models_used", {}), f"{req_m} missing in {aud_st}"
            assert aud_st.get("v14_dag_ckpt") == "final_v14_timsnp_dag.pt", aud_st
            assert aud_st.get("v18_rrkm_ckpt") == "final_v18_rrkm56.pt", aud_st
            assert len(aud_st.get("v12_dag_ckpts") or []) == 2, aud_st
            assert aud_st.get("rrkm_v1_ckpt") == "rrkm_v1_ep20_best.pt", aud_st
            assert len(aud_st.get("ms2clip_v2_ckpts") or []) == 3, f"Expected 3 ms2clip_v2 ckpts, got {aud_st.get('ms2clip_v2_ckpts')}"
            assert len(aud_st.get("tims_cross_iso_ckpts") or []) == 3, f"Expected 3 tims_cross_iso ckpts, got {aud_st.get('tims_cross_iso_ckpts')}"
            assert aud_st.get("n_jn4_full4", 0) >= 1, f"jn4 missing in {aud_st}"
            r1_st = _e007_run_r1_adjudicator(tdp, st_sub, sb_st, c2s, rerun=True, guard=None)
            r25_st = _e007_run_r2_25_fusion(tdp, st_sub, sb_st, c2s, lib_shield_tau=None)
            print("[e007_selftest] PASS:", json.dumps({"scorer": aud_st, "r1": {k: v for k, v in r1_st.items() if k != "fired"}, "r25": r25_st}, default=str), flush=True)


try:
    _run_e007_cell42()
except Exception:
    import traceback
    traceback.print_exc()
    if not globals().get("IS_RERUN"):
        raise
    print("[e007_cell42] failed in rerun: submission.csv kept safe", flush=True)
'''


def _patch_cell41_e007(orig_src: str) -> str:
    """Patch cosmorin Cell 41 with e007 3-seed 5090 + 4-DAG/RRKM tail."""
    marker_sig = "lib_shield_override: Optional[Dict[str, float]] = None,"
    marker_body = '    audit["all_eight_self_ok"] = (len(used_weights) == 8)'
    early_old = """    if not active_mids:
        audit["status"] = "no active molecules (all shielded or <3 cands): submission unchanged"
        audit["seconds"] = round(time.time() - t0, 2)
        (work_dir / "neon15_e160_11arch_atompeak_audit.json").write_text(json.dumps(audit, indent=2, default=str))
        return audit"""
    early_new = """    if not active_mids:
        pos_only_mids = {
            str(_m) for _m, _g in test_df.groupby(test_df["molecule_id"].astype(str), sort=False)
            if not any("neg" in str(im).lower() or str(ad).strip().endswith("-") for im, ad in zip(_g["ionization_mode"], _g["adduct"]))
        }
        audit["ms2clip_v2_ckpts"] = []
        audit["tims_cross_iso_ckpts"] = []
        audit["v14_dag_ckpt"] = "missing"
        audit["v18_rrkm_ckpt"] = "missing"
        audit["v12_dag_ckpts"] = []
        audit["rrkm_v1_ckpt"] = "missing"
        audit["status"] = "no_active_mols"
        audit["seconds"] = round(time.time() - t0, 2)
        _empty_b = {"score_dicts": {}, "raw_npx": {}, "active_mids": [], "lib_max_map": lib_max_map, "pos_only_mids": pos_only_mids, "audit": audit}
        if export_global:
            globals()["_MSLAB_SCORES"] = _empty_b
            (work_dir / "e007_scorer_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
        return _empty_b"""
    assert marker_sig in orig_src, "marker_sig not found in Cell 41"
    assert marker_body in orig_src, "marker_body not found in Cell 41"
    assert early_old in orig_src, "early_old block not found in Cell 41"

    head = orig_src.split(marker_body)[0]
    head = head.replace(marker_sig, marker_sig + "\n    export_global: bool = True,", 1)
    head = head.replace("if len(cands) < 3 or mid not in test_mids:", "if len(cands) < 2 or mid not in test_mids:", 1)
    head = head.replace(early_old, early_new, 1)
    code = head + CELL41_SCORER_TAIL_E007
    ast.parse(code)
    return code


def build(kernel_id: str = "kadirov0/casmi26-e007-gold-fortress") -> Path:
    """Assemble and verify the e007 Gold Fortress Kaggle notebook under 990,000 B."""
    import base64
    import hashlib
    import lzma

    root = ROOT_DIR
    src_nb_path = root / "notebooks" / "cosmorin__how-to-reach-silver-casmi26-0-532-reproduction" / "how-to-reach-silver-casmi26-0-532-reproduction.ipynb"
    src_meta_path = src_nb_path.with_name("kernel-metadata.json")

    nb = json.loads(src_nb_path.read_text(encoding="utf-8"))
    src_meta = json.loads(src_meta_path.read_text(encoding="utf-8"))

    pkg_dir = root / "mslab"
    file_blobs: dict[str, tuple[str, str]] = {}
    for mod_name in PACKAGE_MODULES_ORDER:
        src_text = (pkg_dir / mod_name).read_text(encoding="utf-8")
        sha16 = hashlib.sha256(src_text.encode("utf-8")).hexdigest()[:16]
        file_blobs[f"mslab/{mod_name}"] = (sha16, src_text)

    blob_b64 = base64.b64encode(
        lzma.compress(json.dumps(file_blobs, separators=(",", ":")).encode("utf-8"), preset=9)
    ).decode("ascii")

    mat_code = "\n".join([
        "import base64, hashlib, json, lzma, sys",
        "from pathlib import Path",
        "PKG_ROOT = Path('/kaggle/working')",
        f"FILES = json.loads(lzma.decompress(base64.b64decode({blob_b64!r})).decode('utf-8'))",
        "for rel, (sha16, content) in FILES.items():",
        "    assert hashlib.sha256(content.encode('utf-8')).hexdigest()[:16] == sha16, rel",
        "    dst = PKG_ROOT / rel",
        "    dst.parent.mkdir(parents=True, exist_ok=True)",
        "    dst.write_text(content, encoding='utf-8')",
        "if str(PKG_ROOT) not in sys.path:",
        "    sys.path.insert(0, str(PKG_ROOT))",
        "print(f'[mslab] Materialized {len(FILES)} verified Lego modules.')",
    ])

    orig_cells = []
    for c in nb["cells"]:
        nc = dict(c)
        if nc.get("cell_type") == "code":
            nc["execution_count"] = None
            nc["outputs"] = []
        orig_cells.append(nc)

    assert len(orig_cells) == 43, f"Unexpected cosmorin cell count: {len(orig_cells)}"
    assert "_E160_CELL35_Z" in _cell_src(orig_cells[37]), "Index 37 is not e160!"
    assert "C2_ARM" in _cell_src(orig_cells[40]), "Index 40 is not C2!"
    assert "NEON17_ON" in _cell_src(orig_cells[41]), "Index 41 is not NEON17!"
    assert "000-v66ag-proof.json" in _cell_src(orig_cells[42]), "Index 42 is not proof cell!"

    orig_cells[37] = _cell("code", _patch_e160_cell(_cell_src(orig_cells[37])))
    cell_scorer = _cell("code", _lzma_wrap(_patch_cell41_e007(_cell_src(orig_cells[41])), "e007_scorer.py", "e007 Unified 26-Model Scorer + 3-Seed 5090 + 4-DAG/RRKM (LZMA)"))
    cell_adj_fuse = _cell("code", _lzma_wrap(CELL42_ADJUDICATOR_AND_FUSION_E007.strip(), "e007_adj_fuse.py", "e007 Polarity-Aware R1 Adj v4 & 13-Fam wRRF+Murcko R2-25 Fusion (LZMA)"))
    audit_code = AUDIT_CELL_CODE.replace('"e004_v3_iceberg5090_full"', '"e007_gold_fortress_26m_13fam"')
    assert '"e007_gold_fortress_26m_13fam"' in audit_code, "Audit tag replacement failed!"
    ast.parse(audit_code)

    new_cells = (
        [_cell("markdown", "# CASMI26 e007 — Gold Fortress (`26-Model 13-Family` + `3-Seed 5090` + `PosUnanimous-Agreed`)")]
        + [_cell("code", mat_code)]
        + [c for c in orig_cells[:40] if c.get("cell_type") == "code"]
        + [cell_scorer, cell_adj_fuse, orig_cells[42], _cell("code", audit_code)]
    )
    nb["cells"] = new_cells

    out_dir = root / "build" / "e007_gold"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = kernel_id.split("/")[-1]
    out_nb = out_dir / f"{slug}.ipynb"
    out_nb.write_text(json.dumps(nb, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    nb_bytes = out_nb.stat().st_size

    def _try_lzma_cell(cell_idx: int) -> bool:
        nonlocal nb_bytes
        if cell_idx >= len(nb["cells"]) or nb["cells"][cell_idx].get("cell_type") != "code":
            return False
        src_c = _cell_src(nb["cells"][cell_idx])
        if "_Z" in src_c or len(src_c) < 800 or any(ln.lstrip().startswith(("%", "!")) for ln in src_c.splitlines()):
            return False
        ast.parse(src_c)
        nb["cells"][cell_idx] = _cell("code", _lzma_wrap(src_c, f"upstream_cell{cell_idx}.py", f"Upstream cell {cell_idx} (lossless LZMA)"))
        out_nb.write_text(json.dumps(nb, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        nb_bytes = out_nb.stat().st_size
        return True

    if nb_bytes >= 985_000:
        _try_lzma_cell(33)

    if nb_bytes >= 988_000:
        candidates = sorted(
            [(len(_cell_src(nb["cells"][idx])), idx) for idx in range(2, min(39, len(nb["cells"])))],
            reverse=True,
        )
        for _, idx in candidates:
            if nb_bytes < 988_000:
                break
            _try_lzma_cell(idx)

    assert nb_bytes < 990_000, f"Notebook too large for Kaggle 1 MB limit: {nb_bytes}"

    ds_sources = list(src_meta["dataset_sources"])
    for extra_ds in (
        "saiprakashnayak/casmi26-dreamsfp-d3-full",
        "zjzdgrzh/casmi26-physbreak-isomer-v1",
        "kadirov0/casmi26-mslab-5090-models",
        "raykkretzschmar/casmi26-gen-v12-rrkm",
    ):
        if extra_ds not in ds_sources:
            ds_sources.append(extra_ds)

    k_sources = list(src_meta["kernel_sources"])
    for extra_k in ("hukumjailer/casmi26-timstof-glacier-fold0",):
        if extra_k not in k_sources:
            k_sources.append(extra_k)

    meta = {
        "id": kernel_id,
        "title": "CASMI26 e007 Gold Fortress",
        "code_file": out_nb.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "machine_shape": "NvidiaTeslaT4",
        "competition_sources": [COMPETITION_SLUG],
        "dataset_sources": ds_sources,
        "kernel_sources": k_sources,
        "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built e007 Gold Fortress kernel -> {out_nb} ({nb_bytes} B / {nb_bytes / 1024:.1f} KB) | ds={len(ds_sources)} | kernels={len(k_sources)} | gpu=NvidiaTeslaT4")
    return out_nb


if __name__ == "__main__":
    build()
