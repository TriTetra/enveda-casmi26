"""Build `build/e008_gold/` — Clean Zero-Regret Sub #5 (`NvidiaTeslaT4`):
Upgraded Forward Physics (`glacier_timstof_fold1.pt` + 5090 `iceberg_inten_5090_full.pt`)
+ Verbatim `cosmorin` `0.532` `C2_ARM = 'a'` Rank-1 Swap Cell (ZERO extra R1 risk arms)
+ Clean 21-Model 10-Family Ensemble (`cos8` + `jn4` + `4-DAG/RRKM` [`V14`, `V18`, `V12`x2, `RRKM_V1`]
  + `DreaMS-FP d3` + `PhysBreak` + direct `gl_tims` & `ice_5090`; NO `MS2-CLIP v2`/`TimsCrossIso`/`NPX`)
+ Strict `KEEP1=True` 10-Family Weighted RRF + Bemis-Murcko Consensus R2-25 Fusion (`lib < 0.80`).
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


CELL41_SCORER_TAIL_E008 = '''
    # ------------------------------------------------------------------
    # Clean High-Signal Families: DreaMS-FP d3 + PhysBreak + 4-DAG/RRKM Forward Physics Suite
    # (V14 Direct DAG, V18 Markov RRKM56, V12 Direct DAG 2-ckpt, NeuralRRKM V1)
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
            used_weights["dreams_fp"] = 0.08
            timings["dreams_fp"] = round(time.time() - tm_dr, 2)
            print(f"[e008_scorer] Scored dreams_fp ({audit['dreams_ckpt']}) on {len(active_mids)} mols in {timings['dreams_fp']:.2f}s", flush=True)
        except Exception as e:
            print(f"[e008_scorer] WARN: dreams_fp failed ({type(e).__name__}: {e})", flush=True)
            if not globals().get("IS_RERUN"):
                raise

    # 10. PhysBreakSetTransformer + Compiled LGBM (NO NPX)
    pb_p = n5._find_one(assets_root, "physbreak_v1_bundle.pt")
    audit["physbreak_ckpt"] = Path(pb_p).name if (pb_p and Path(pb_p).is_file()) else "missing"
    if pb_p is not None and Path(pb_p).is_file():
        pb_dir = Path(pb_p).parent
        tm_pb = time.time()
        try:
            import sys as _pb_sys
            if str(pb_dir) not in _pb_sys.path:
                _pb_sys.path.insert(0, str(pb_dir))
            pb_feat_mod = _load_mod_from_root(pb_dir, "physbreak_features.py", "pb_features_e008")
            pb_net_mod = _load_mod_from_root(pb_dir, "physbreak_model.py", "pb_model_e008")
            pb_tp_mod = _load_mod_from_root(pb_dir, "train_physbreak.py", "pb_train_e008")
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
            used_weights["physbreak"] = 0.04
            timings["physbreak"] = round(time.time() - tm_pb, 2)
            print(f"[e008_scorer] Scored physbreak (5ST+5LGB) on {len(active_mids)} mols in {timings['physbreak']:.2f}s", flush=True)
        except Exception as e:
            print(f"[e008_scorer] WARN: physbreak failed ({type(e).__name__}: {e})", flush=True)
            if not globals().get("IS_RERUN"):
                raise

    # 11-15. 4-DAG/RRKM Forward Physics Suite (V14 Direct DAG, V18 Markov RRKM56, V12 Direct DAG 2-ckpt, NeuralRRKM V1)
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
            uniq_dag_smis = list(dict.fromkeys(
                s for mid_s in active_mids for s in all_cands_by_mid[mid_s][:25]
            ))
            dag_rec_cache: Dict[str, Any] = {}
            for _s_dag in uniq_dag_smis:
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
                            print(f"[e008_scorer] Early time guard triggered at mol {idx_m}/{len(active_mids)} for {tag_name}", flush=True)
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
                            print(f"[e008_scorer] Early time guard triggered at mol {idx_m}/{len(active_mids)} for {tag_name}", flush=True)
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
            used_weights["v14_dag"] = 0.14
            timings["v14_dag"] = t_v14
            print(f"[e008_scorer] Scored v14_dag ({audit['v14_dag_ckpt']}) on {len(sc_v14)} mols in {t_v14:.2f}s (dag_prep={timings['dag_prep']:.2f}s)", flush=True)

            audit["v18_rrkm_ckpt"] = Path(v18_ck_p).name
            sc_v18, t_v18 = _score_dag56_model(v18_mod.TimsNPNeuralRRKM56V18, Path(v18_ck_p), "v18_rrkm")
            model_scores["v18_rrkm"] = sc_v18
            used_weights["v18_rrkm"] = 0.10
            timings["v18_rrkm"] = t_v18
            print(f"[e008_scorer] Scored v18_rrkm ({audit['v18_rrkm_ckpt']}) on {len(sc_v18)} mols in {t_v18:.2f}s", flush=True)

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
            used_weights["v12_dag"] = 0.07
            timings["v12_dag"] = round(t_v12c + t_v12b, 2)
            print(f"[e008_scorer] Scored v12_dag ({audit['v12_dag_ckpts']}) on {len(sc_v12)} mols in {timings['v12_dag']:.2f}s", flush=True)

            audit["rrkm_v1_ckpt"] = Path(rk1_ck_p).name
            sc_rk1, t_rk1 = _score_dag40_model(rk1_mod.NeuralRRKMV1, Path(rk1_ck_p), is_rrkm=True, tag_name="rrkm_v1")
            model_scores["rrkm_v1"] = sc_rk1
            used_weights["rrkm_v1"] = 0.05
            timings["rrkm_v1"] = t_rk1
            print(f"[e008_scorer] Scored rrkm_v1 ({audit['rrkm_v1_ckpt']}) on {len(sc_rk1)} mols in {t_rk1:.2f}s", flush=True)
            del dag_rec_cache
    except Exception as e:
        print(f"[e008_scorer] WARN: 4-DAG/RRKM failed ({type(e).__name__}: {e})", flush=True)
        if not globals().get("IS_RERUN"):
            raise

    # Convert every positional numpy vector -> SMILES-keyed dict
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
            "active_mids": active_mids,
            "lib_max_map": lib_max_map,
            "pos_only_mids": pos_only_mids,
            "audit": audit,
        }
        (work_dir / "e008_scorer_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
        print(f"[e008_scorer] COMPLETE: {json.dumps(audit, default=str)}", flush=True)
    return {
        "score_dicts": score_dicts,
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
        lib_shield_tau=0.80,
        export_global=True,
    )
except Exception:
    import traceback
    traceback.print_exc()
    if not globals().get("IS_RERUN"):
        raise
    print("[e008_scorer] failed in rerun: submission.csv kept untouched", flush=True)
'''


CELL42_R25_FUSION_E008 = '''
# ===== e008 Zero-Regret Strict KEEP1=True 10-Family R2-25 Fusion + Bemis-Murcko Consensus (after verbatim C2_ARM='a') =====
E008_START_MAX_H = 8.75
E008_LIB_GUARD_R25 = 0.80
E008_W_LOG = 0.32
E008_RRF_ALPHA = 0.25
E008_MURCKO_W = 0.02

_E008_COS8_W = {
    "em_fpformer": 0.19,
    "specconv": 0.15,
    "cross_attn": 0.10,
    "isoset_crossattn": 0.07,
    "molgraph_2d": 0.07,
    "atompeak_bridge": 0.11,
    "fragdiff_emformer": 0.21,
    "fragdiff_bridge": 0.10,
}
_E008_JN4_W = [("v10", 0.48), ("v9", 0.22), ("cp", 0.16), ("v11", 0.14)]
_E008_FAM_W_POS = {
    "cos8": 0.26, "jn4": 0.22,
    "v14_dag": 0.14, "v18_rrkm": 0.10, "v12_dag": 0.07, "rrkm_v1": 0.05,
    "dreams": 0.06, "phys": 0.03,
    "gl_tims": 0.035, "ice_5090": 0.035,
}
_E008_FAM_W_NEG = {
    "cos8": 0.24, "jn4": 0.20,
    "v14_dag": 0.16, "v18_rrkm": 0.11, "v12_dag": 0.08, "rrkm_v1": 0.05,
    "dreams": 0.08, "phys": 0.04,
    "gl_tims": 0.02, "ice_5090": 0.02,
}
_E008_BAD_SMIS = frozenset(("", "C", "CC", "CCC"))


def _e008_mol_key_fn():
    """Return a cached stereo-free tautomer-canonical InChIKey[:14] helper."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    k_cache = {}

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

    return key


def _e008_zvec(L, d):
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


def _e008_zvec_arr(arr: np.ndarray, ok: np.ndarray) -> Optional[np.ndarray]:
    if int(ok.sum()) < 2:
        return None
    sd = float(np.std(arr[ok]))
    if sd < 1e-9:
        return None
    return np.where(ok, (arr - float(np.mean(arr[ok]))) / sd, 0.0)


def _e008_murcko_consensus(top25: list, z_ens: np.ndarray, key_fn) -> Optional[np.ndarray]:
    """Compute ensemble-posterior Bemis-Murcko scaffold & topology consensus z-vector."""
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
            m = Chem.MolFromSmiles(smi) if smi and smi not in _E008_BAD_SMIS else None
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

    z_mp = _e008_zvec_arr(log_mp, valid_m)
    z_tp = _e008_zvec_arr(topo, valid_m)
    if z_mp is None and z_tp is None:
        return None
    comb = (0.70 * (z_mp if z_mp is not None else 0.0)) + (0.30 * (z_tp if z_tp is not None else 0.0))
    return _e008_zvec_arr(comb, valid_m)


def _e008_family_signals(top25, mid, score_dicts, jn4_src):
    K = len(top25)
    cos_wsum, cos_acc = 0.0, np.zeros(K, dtype=np.float64)
    for cname, cw in _E008_COS8_W.items():
        zc = _e008_zvec(top25, (score_dicts.get(cname) or {}).get(mid))
        if zc is not None:
            cos_acc += cw * zc
            cos_wsum += cw
    z_cos8 = _e008_zvec_arr(cos_acc / cos_wsum, np.ones(K, dtype=bool)) if cos_wsum > 0 else None

    jn_wsum, jn_acc = 0.0, np.zeros(K, dtype=np.float64)
    for jname, jw in _E008_JN4_W:
        zj = _e008_zvec(top25, (jn4_src.get(jname) or {}).get(mid))
        if zj is not None:
            jn_acc += jw * zj
            jn_wsum += jw
    z_jn4 = _e008_zvec_arr(jn_acc / jn_wsum, np.ones(K, dtype=bool)) if jn_wsum > 0 else None

    return dict(
        z_cos8=z_cos8,
        z_jn4=z_jn4,
        z_v14=_e008_zvec(top25, (score_dicts.get("v14_dag") or {}).get(mid)),
        z_v18=_e008_zvec(top25, (score_dicts.get("v18_rrkm") or {}).get(mid)),
        z_v12=_e008_zvec(top25, (score_dicts.get("v12_dag") or {}).get(mid)),
        z_rk1=_e008_zvec(top25, (score_dicts.get("rrkm_v1") or {}).get(mid)),
        z_dreams=_e008_zvec(top25, (score_dicts.get("dreams_fp") or {}).get(mid)),
        z_phys=_e008_zvec(top25, (score_dicts.get("physbreak") or {}).get(mid)),
    )


def _e008_run_r2_25_fusion(work_dir: Path, sub_path: Path, score_bundle: dict, c2_state: dict, lib_shield_tau: Optional[float]) -> dict:
    """Rerank Ranks 2-25 via strict KEEP1=True 10-family wRRF + Murcko consensus."""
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
    key_fn = _e008_mol_key_fn()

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
        return _e008_zvec_arr(acc / wsum, np.ones(K_m, dtype=bool))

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
        fams = _e008_family_signals(top25, mid, score_dicts, jn4_src)
        z_gl = _e008_zvec(top25, gl_out.get(mid))
        z_ice = _e008_zvec(top25, ice_out.get(mid))
        fam_map = {
            "cos8": fams["z_cos8"],
            "jn4": fams["z_jn4"],
            "v14_dag": fams["z_v14"],
            "v18_rrkm": fams["z_v18"],
            "v12_dag": fams["z_v12"],
            "rrkm_v1": fams["z_rk1"],
            "dreams": fams["z_dreams"],
            "phys": fams["z_phys"],
            "gl_tims": z_gl,
            "ice_5090": z_ice,
        }
        is_pos_only = mid in pos_only_mids
        fam_w = _E008_FAM_W_POS if is_pos_only else _E008_FAM_W_NEG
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
        z_lin = _e008_zvec_arr(sig_acc / w_acc, ok_all)
        if z_lin is None:
            new_preds.append(sep.join(cands))
            continue

        if z_gl is not None or z_ice is not None:
            n_ice_gl_fused += 1

        z_rrf = _wrrf(rrf_cols, rrf_ws, k_rrf=4.0) if E008_RRF_ALPHA > 0.0 else None
        if z_rrf is not None:
            sig0_tmp = _e008_zvec_arr((1.0 - E008_RRF_ALPHA) * z_lin + E008_RRF_ALPHA * z_rrf, ok_all)
            sig0 = z_lin if sig0_tmp is None else sig0_tmp
        else:
            sig0 = z_lin

        z_mk = _e008_murcko_consensus(top25, sig0, key_fn) if E008_MURCKO_W > 0.0 else None
        if z_mk is not None:
            n_murcko_used += 1
            sig_mk = _e008_zvec_arr(sig0 + E008_MURCKO_W * z_mk, ok_all)
            sig = sig0 if sig_mk is None else sig_mk
        else:
            sig = sig0

        ix = np.arange(K, dtype=np.float64)
        sc = -np.log1p(ix) + E008_W_LOG * sig
        # STRICT KEEP1=True (Verbatim C2_ARM='a' Rank-1 stays unconditionally locked!)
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
        shutil.copyfile(sub_path, work_dir / "submission_pre_e008_fuse.csv")
        tmp = sub_path.with_name("submission.e008_tmp.csv")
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
    (work_dir / "e008_r25_audit.json").write_text(json.dumps(f_audit, indent=2, default=str), encoding="utf-8")
    print(f"[e008_r25] {json.dumps(f_audit)}", flush=True)
    return f_audit


def _run_e008_cell42():
    import tempfile
    nb_t0 = globals().get("NB_T0")
    rerun = bool(globals().get("IS_RERUN"))
    if rerun and isinstance(nb_t0, (int, float)) and (time.time() - float(nb_t0)) / 3600.0 > E008_START_MAX_H:
        print("[e008_cell42] skipped due to session guard", flush=True)
        return

    sb = globals().get("_MSLAB_SCORES")
    c2s = globals().get("_C2_E160_STATE") or {}
    assert isinstance(sb, dict), "_MSLAB_SCORES missing!"
    work_dir = Path("/kaggle/working")
    sub_path = work_dir / "submission.csv"

    _r25_aud = _e008_run_r2_25_fusion(work_dir, sub_path, sb, c2s, lib_shield_tau=E008_LIB_GUARD_R25)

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
        with tempfile.TemporaryDirectory(prefix="e008_st_") as td:
            tdp = Path(td)
            st_sub = tdp / "submission.csv"
            sample4.to_csv(st_sub, index=False)
            sb_st = run_neon17_e160_12arch_fdb_fusion(
                work_dir=tdp, sub_path=st_sub, jn4_cache=globals().get("_E160_JN4_CACHE"),
                test_parquet=_tpq_g, assets_root=Path("/kaggle/input"),
                lib_shield_tau=0.80, lib_shield_override={}, export_global=False,
            )
            aud_st = sb_st["audit"]
            assert aud_st.get("all_eight_self_ok") is True, f"Expected all 8 cosmorin models, got {aud_st.get('models_used')}"
            for req_m in ("dreams_fp", "physbreak", "v14_dag", "v18_rrkm", "v12_dag", "rrkm_v1"):
                assert req_m in aud_st.get("models_used", {}), f"{req_m} missing in {aud_st}"
            assert aud_st.get("v14_dag_ckpt") == "final_v14_timsnp_dag.pt", aud_st
            assert aud_st.get("v18_rrkm_ckpt") == "final_v18_rrkm56.pt", aud_st
            assert len(aud_st.get("v12_dag_ckpts") or []) == 2, aud_st
            assert aud_st.get("rrkm_v1_ckpt") == "rrkm_v1_ep20_best.pt", aud_st
            assert aud_st.get("n_jn4_full4", 0) >= 1, f"jn4 missing in {aud_st}"
            r25_st = _e008_run_r2_25_fusion(tdp, st_sub, sb_st, c2s, lib_shield_tau=None)
            assert r25_st["r1_moved"] == 0 and r25_st["murcko_used"] >= 1, r25_st
            print("[e008_selftest] PASS:", json.dumps({"scorer": aud_st, "r25": r25_st}, default=str), flush=True)


try:
    _run_e008_cell42()
except Exception:
    import traceback
    traceback.print_exc()
    if not globals().get("IS_RERUN"):
        raise
    print("[e008_cell42] failed in rerun: submission.csv kept safe", flush=True)
'''


def _patch_cell41_e008(orig_src: str) -> str:
    """Patch cosmorin Cell 41 with e008 clean 21-model scorer tail (preserving < 3 filter)."""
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
        audit["v14_dag_ckpt"] = "missing"
        audit["v18_rrkm_ckpt"] = "missing"
        audit["v12_dag_ckpts"] = []
        audit["rrkm_v1_ckpt"] = "missing"
        audit["status"] = "no_active_mols"
        audit["seconds"] = round(time.time() - t0, 2)
        _empty_b = {"score_dicts": {}, "active_mids": [], "lib_max_map": lib_max_map, "pos_only_mids": pos_only_mids, "audit": audit}
        if export_global:
            globals()["_MSLAB_SCORES"] = _empty_b
            (work_dir / "e008_scorer_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
        return _empty_b"""
    assert marker_sig in orig_src, "marker_sig not found in Cell 41"
    assert marker_body in orig_src, "marker_body not found in Cell 41"
    assert early_old in orig_src, "early_old block not found in Cell 41"

    head = orig_src.split(marker_body)[0]
    head = head.replace(marker_sig, marker_sig + "\n    export_global: bool = True,", 1)
    head = head.replace(early_old, early_new, 1)
    code = head + CELL41_SCORER_TAIL_E008
    ast.parse(code)
    return code


def build(kernel_id: str = "kadirov0/casmi26-e008-clean-keep1-4dag") -> Path:
    """Assemble and verify the e008 Clean Keep1 4DAG Kaggle notebook under 990,000 B."""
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
    cell_scorer = _cell("code", _lzma_wrap(_patch_cell41_e008(_cell_src(orig_cells[41])), "e008_scorer.py", "e008 Clean 21-Model Scorer + 4-DAG/RRKM (LZMA)"))
    cell_r25_fuse = _cell("code", _lzma_wrap(CELL42_R25_FUSION_E008.strip(), "e008_r25_fuse.py", "e008 Strict KEEP1 10-Family wRRF+Murcko R2-25 Fusion (LZMA)"))
    audit_code = AUDIT_CELL_CODE.replace('"e004_v3_iceberg5090_full"', '"e008_clean_keep1_4dag"')
    assert '"e008_clean_keep1_4dag"' in audit_code, "Audit tag replacement failed!"
    ast.parse(audit_code)

    new_cells = (
        [_cell("markdown", "# CASMI26 e008 — Clean Zero-Regret (`Verbatim C2_ARM='a'` + `KEEP1` `4-DAG/RRKM` `21-Model` `10-Family`)")]
        + [_cell("code", mat_code)]
        + [c for c in orig_cells[:41] if c.get("cell_type") == "code"]
        + [cell_scorer, cell_r25_fuse, orig_cells[42], _cell("code", audit_code)]
    )
    nb["cells"] = new_cells

    out_dir = root / "build" / "e008_gold"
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
            [(len(_cell_src(nb["cells"][idx])), idx) for idx in range(2, min(42, len(nb["cells"])))],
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
        "title": "CASMI26 e008 Clean Keep1 4DAG",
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
    print(f"Built e008 Clean Keep1 4DAG kernel -> {out_nb} ({nb_bytes} B / {nb_bytes / 1024:.1f} KB) | ds={len(ds_sources)} | kernels={len(k_sources)} | gpu=NvidiaTeslaT4")
    return out_nb


if __name__ == "__main__":
    build()
