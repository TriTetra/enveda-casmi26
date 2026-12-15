"""Build `build/e004_gold/` — Gold Sub (`NvidiaTeslaT4`):
Upgraded Forward Physics (`glacier_5090_full.pt` + `iceberg_inten_5090_full.pt`)
+ 18-Model Orthogonal Ensemble (`cos8` + `jn4` + `DreaMS-FP d3` + `PhysBreak` + `NPX`
+ RTX 5090 `MS2-CLIP v2` 2-seed + `TimsCrossIso` + `MS2-CLIP v3-Large`)
+ Polarity-Aware Multi-Family Rank-1 Adjudicator + Hybrid Z-RRF R2-25 Fusion (`KEEP1=True`).
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import zlib
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from mslab.bundler import PACKAGE_MODULES_ORDER, _cell
from mslab.config import COMPETITION_SLUG


GLACIER_OLD_BLOCK = """            if _ig_os.path.isfile(_ig_os.path.join(_site_dir, '.ice_site_ok')):
                _ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=_bgt, site=_site_dir)
                _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir=str(_root / 'gl_work'), device=_dev, budget_s=_bgt, site=_site_dir, wheels=_ig_os.path.join(_ice_pkg, 'wheels'))
            else:
                with _ig_TD(prefix='ice-compat-', dir=str(_root)) as _stg:
                    _xargs = _v9_stage_ice_pkg(_ice_pkg, _stg, '/kaggle/input')
                    _ice_out = _ice_fuse.run_ice(_stg, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=_bgt, site=_site_dir, extra_args=_xargs)
                    _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir=str(_root / 'gl_work'), device=_dev, budget_s=_bgt, site=_site_dir, wheels=_ig_os.path.join(_stg, 'wheels'), extra_args=_xargs)"""

GLACIER_NEW_BLOCK = """            def _stage_ice_inten_override(_src_p, _dst_p, _inten_p):
                _sp = _ig_Path(_src_p); _dp = _ig_Path(_dst_p); _dp.mkdir(parents=True, exist_ok=True)
                for _e in _sp.iterdir():
                    if _e.name != 'ckpt' and not (_dp / _e.name).exists():
                        (_dp / _e.name).symlink_to(_e.resolve() if _e.is_symlink() else _e, target_is_directory=_e.is_dir())
                _dc = _dp / 'ckpt'; _dc.mkdir(parents=True, exist_ok=True)
                for _cf in (_sp / 'ckpt').iterdir():
                    _tgt = _ig_Path(_inten_p) if _cf.name == 'inten.pt' else (_cf.resolve() if _cf.is_symlink() else _cf)
                    if not (_dc / _cf.name).exists():
                        (_dc / _cf.name).symlink_to(_tgt)
                return str(_dp)

            _gl_full_hits = sorted(_ig_Path('/kaggle/input').rglob('glacier_5090_full.pt'), key=lambda p: len(str(p)))
            _gl_f1_hits = sorted(_ig_Path('/kaggle/input').rglob('glacier_timstof_fold1.pt'), key=lambda p: len(str(p)))
            _gl_tims_hits = _gl_full_hits or _gl_f1_hits
            _gl_ckpt_args = ('--ckpt', str(_gl_tims_hits[0])) if _gl_tims_hits else ()
            _audit['gl_timstof_ckpt'] = str(_gl_tims_hits[0]) if _gl_tims_hits else 'default'
            _audit['gl_timstof_fallback'] = False

            _ice_5090_hits = sorted(_ig_Path('/kaggle/input').rglob('iceberg_inten_5090_full.pt'), key=lambda p: len(str(p)))
            _audit['ice_5090_ckpt'] = str(_ice_5090_hits[0]) if _ice_5090_hits else 'default'
            _audit['ice_5090_fallback'] = False

            if _ig_os.path.isfile(_ig_os.path.join(_site_dir, '.ice_site_ok')):
                if _ice_5090_hits:
                    with _ig_TD(prefix='ice-5090-', dir=str(_root)) as _stg_ice:
                        _stage_ice_inten_override(_ice_pkg, _stg_ice, _ice_5090_hits[0])
                        _ice_out = _ice_fuse.run_ice(_stg_ice, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=_bgt, site=_site_dir)
                    if not any(isinstance(v, dict) and any(x is not None for x in v.values()) for v in _ice_out.values()):
                        _audit['ice_5090_fallback'] = True
                        _ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=min(_bgt, 600.0), site=_site_dir)
                else:
                    _ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=_bgt, site=_site_dir)
                _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir=str(_root / 'gl_work'), device=_dev, budget_s=_bgt, site=_site_dir, wheels=_ig_os.path.join(_ice_pkg, 'wheels'), extra_args=_gl_ckpt_args)
                if _gl_ckpt_args and not any(isinstance(v, dict) and any(x is not None for x in v.values()) for v in _gl_out.values()):
                    _audit['gl_timstof_fallback'] = True
                    _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir=str(_root / 'gl_work'), device=_dev, budget_s=min(_bgt, 600.0), site=_site_dir, wheels=_ig_os.path.join(_ice_pkg, 'wheels'))
            else:
                with _ig_TD(prefix='ice-compat-', dir=str(_root)) as _stg:
                    _xargs = _v9_stage_ice_pkg(_ice_pkg, _stg, '/kaggle/input')
                    if _ice_5090_hits:
                        with _ig_TD(prefix='ice-5090-', dir=str(_root)) as _stg_ice:
                            _stage_ice_inten_override(_stg, _stg_ice, _ice_5090_hits[0])
                            _ice_out = _ice_fuse.run_ice(_stg_ice, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=_bgt, site=_site_dir, extra_args=_xargs)
                        if not any(isinstance(v, dict) and any(x is not None for x in v.values()) for v in _ice_out.values()):
                            _audit['ice_5090_fallback'] = True
                            _ice_out = _ice_fuse.run_ice(_stg, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=min(_bgt, 600.0), site=_site_dir, extra_args=_xargs)
                    else:
                        _ice_out = _ice_fuse.run_ice(_stg, _items, workdir=str(_root / 'ice_work'), device=_dev, budget_s=_bgt, site=_site_dir, extra_args=_xargs)
                    _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir=str(_root / 'gl_work'), device=_dev, budget_s=_bgt, site=_site_dir, wheels=_ig_os.path.join(_stg, 'wheels'), extra_args=tuple(_xargs) + _gl_ckpt_args)
                    if _gl_ckpt_args and not any(isinstance(v, dict) and any(x is not None for x in v.values()) for v in _gl_out.values()):
                        _audit['gl_timstof_fallback'] = True
                        _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir=str(_root / 'gl_work'), device=_dev, budget_s=min(_bgt, 600.0), site=_site_dir, wheels=_ig_os.path.join(_stg, 'wheels'), extra_args=_xargs)"""

E160_COMMIT_ASSERT_OLD = """            if _ice_cands_by_mid:
                assert _audit['n_ice_scored'] >= 1 and _audit['n_gl_scored'] >= 1"""

E160_COMMIT_ASSERT_NEW = """            if _ice_cands_by_mid:
                assert _audit['n_ice_scored'] >= 1 and _audit['n_gl_scored'] >= 1
                assert _audit.get('gl_timstof_ckpt', 'default') != 'default', _audit
                assert not _audit.get('gl_timstof_fallback', False), _audit
                assert _audit.get('ice_5090_ckpt', 'default') != 'default', _audit
                assert not _audit.get('ice_5090_fallback', False), _audit"""


CELL41_SCORER_TAIL = '''
    # ------------------------------------------------------------------
    # Dec 12-14 Orthogonal Families: DreaMS-FP d3 + PhysBreak + NPX + 5090 MS2-CLIP v2 + TimsCrossIso + MS2-CLIP v3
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
            print(f"[e004_scorer] Scored dreams_fp ({audit['dreams_ckpt']}) on {len(active_mids)} mols in {timings['dreams_fp']:.2f}s", flush=True)
        except Exception as e:
            print(f"[e004_scorer] WARN: dreams_fp failed ({type(e).__name__}: {e})", flush=True)
            if not globals().get("IS_RERUN"):
                raise

    # 10 & 11. PhysBreakSetTransformer + Compiled LGBM + Stereo-Free NPX (zjzdgrzh/casmi26-physbreak-isomer-v1)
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
            pb_feat_mod = _load_mod_from_root(pb_dir, "physbreak_features.py", "pb_features_e004")
            pb_net_mod = _load_mod_from_root(pb_dir, "physbreak_model.py", "pb_model_e004")
            pb_tp_mod = _load_mod_from_root(pb_dir, "train_physbreak.py", "pb_train_e004")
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
            print(f"[e004_scorer] Scored physbreak (5ST+5LGB) on {len(active_mids)} mols in {timings['physbreak']:.2f}s", flush=True)

            # 11. Stereo-Free NPX
            tm_nx = time.time()
            try:
                nx_mod = _load_mod_from_root(pb_dir, "npx_features_and_train.py", "pb_npx_e004")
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
                print(f"[e004_scorer] Scored npx on {len(active_mids)} mols in {timings['npx']:.2f}s", flush=True)
            except Exception as e:
                print(f"[e004_scorer] WARN: npx failed ({type(e).__name__}: {e})", flush=True)
                if not globals().get("IS_RERUN"):
                    raise
        except Exception as e:
            print(f"[e004_scorer] WARN: physbreak failed ({type(e).__name__}: {e})", flush=True)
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

    # 12. RTX 5090 MS2-CLIP v2 (Full-Data S1 + S2 0.50/0.50, fallback Fold-0; pure FP32 for T4)
    tm_cl = time.time()
    try:
        clip_s1 = n5._find_one(assets_root, "ms2clip_v2_full_s1.pt")
        clip_s2 = n5._find_one(assets_root, "ms2clip_v2_full_s2.pt")
        clip_f0 = n5._find_one(assets_root, "ms2clip_v2_fold0.pt")
        if clip_s1 and Path(clip_s1).is_file() and clip_s2 and Path(clip_s2).is_file():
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
            print(f"[e004_scorer] Scored ms2clip_v2 ({audit['ms2clip_v2_ckpts']}) on {len(active_mids)} mols in {timings['ms2clip_v2']:.2f}s", flush=True)
    except Exception as e:
        print(f"[e004_scorer] WARN: ms2clip_v2 failed ({type(e).__name__}: {e})", flush=True)
        if not globals().get("IS_RERUN"):
            raise

    # 17. RTX 5090 TimsCrossIso (Multi-Spectrum Cross-Attn + Differential Isomer Set-Transformer; pure FP32 for T4)
    tm_tci = time.time()
    try:
        tci_mod_p = n5._find_one(assets_root, "tims_cross_iso_infer.py")
        tci_s1 = n5._find_one(assets_root, "tims_cross_iso_full_s1.pt")
        tci_s2 = n5._find_one(assets_root, "tims_cross_iso_full_s2.pt")
        tci_f0 = n5._find_one(assets_root, "tims_cross_iso_fold0.pt")
        if tci_s1 and Path(tci_s1).is_file() and tci_s2 and Path(tci_s2).is_file():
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
            tci_mod = _load_mod_from_root(Path(tci_mod_p).parent, Path(tci_mod_p).name, "tci_infer_e004")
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
            print(f"[e004_scorer] Scored tims_cross_iso ({audit['tims_cross_iso_ckpts']}) on {len(active_mids)} mols in {timings['tims_cross_iso']:.2f}s", flush=True)
    except Exception as e:
        print(f"[e004_scorer] WARN: tims_cross_iso failed ({type(e).__name__}: {e})", flush=True)
        if not globals().get("IS_RERUN"):
            raise

    # 18. RTX 5090 MS2-CLIP v3-Large (auto-activated if CV-validated checkpoint is mounted under /kaggle/input)
    tm_v3 = time.time()
    try:
        v3_mod_p = n5._find_one(assets_root, "ms2clip_v3_infer.py")
        v3_s1 = n5._find_one(assets_root, "ms2clip_v3_full_s1.pt")
        v3_s2 = n5._find_one(assets_root, "ms2clip_v3_full_s2.pt")
        v3_full = n5._find_one(assets_root, "ms2clip_v3_full.pt")
        v3_f0 = n5._find_one(assets_root, "ms2clip_v3_fold0.pt")
        if v3_s1 and Path(v3_s1).is_file() and v3_s2 and Path(v3_s2).is_file():
            v3_ckpts = [(v3_s1, 0.50), (v3_s2, 0.50)]
        elif v3_full and Path(v3_full).is_file():
            v3_ckpts = [(v3_full, 1.0)]
        elif v3_s1 and Path(v3_s1).is_file():
            v3_ckpts = [(v3_s1, 1.0)]
        elif v3_f0 and Path(v3_f0).is_file():
            v3_ckpts = [(v3_f0, 1.0)]
        else:
            v3_ckpts = []
        audit["ms2clip_v3_ckpts"] = [Path(p).name for p, _ in v3_ckpts]
        if v3_mod_p and v3_ckpts and active_mids:
            v3_mod = _load_mod_from_root(Path(v3_mod_p).parent, Path(v3_mod_p).name, "v3_infer_e004")
            v3_acc = {mid_s: np.zeros(len(all_cands_by_mid[mid_s][:25]), dtype=np.float64) for mid_s in active_mids}
            v3_has_sig = {mid_s: False for mid_s in active_mids}
            for ck_path, ck_w in v3_ckpts:
                v3_m, raw_ck = v3_mod.load_ms2clip_v3_checkpoint(str(ck_path), device=device)
                v3_m = v3_m.float().eval()
                ck_mp = int((raw_ck.get("cfg") or v3_mod.MS2CLIP_V3_CFG).get("max_peaks", 64))
                fp_alpha = float(raw_ck.get("best_fp_alpha", 0.20))
                with torch.inference_mode():
                    for mid_s in active_mids:
                        top25, valid, vecs, ok_idx, ok_mask = _prepare_cand_vecs(mid_s)
                        recs = clip_specs.get(mid_s) or []
                        if not recs or len(top25) < 2 or len(ok_idx) < 2:
                            continue
                        pks_l = [rc[5] for rc in recs]
                        precs = np.array([rc[4] for rc in recs], dtype=np.float32)
                        qws = np.array([rc[6] for rc in recs], dtype=np.float64)
                        pk_f3, pk_m3 = v3_mod.encode_peak_tensor_v3(pks_l, precs, max_peaks=ck_mp)
                        z_sp3, fp_lgt3 = v3_m.encode_spectrum(
                            pk_f3.to(device), pk_m3.to(device),
                            torch.tensor([rc[0] for rc in recs], device=device, dtype=torch.long),
                            torch.tensor([rc[1] for rc in recs], device=device, dtype=torch.long),
                            torch.tensor([rc[2] for rc in recs], device=device, dtype=torch.long),
                            torch.tensor([rc[3] for rc in recs], device=device, dtype=torch.float32),
                            torch.tensor(precs, device=device, dtype=torch.float32),
                        )
                        fp_c = torch.from_numpy(np.stack([vecs[ji] for ji in ok_idx], axis=0).astype(np.float32)).to(device)
                        sc3_mat = v3_m.score_candidates(z_sp3, fp_lgt3, fp_c, fp_alpha=fp_alpha).float().cpu().numpy()
                        sims_ok = (qws[:, None] * sc3_mat).sum(axis=0) / max(float(qws.sum()), 1e-6)
                        full_arr = np.zeros(len(top25), dtype=np.float64)
                        full_arr[ok_idx] = sims_ok
                        v3_acc[mid_s] += float(ck_w) * n5._zscore(full_arr, ok_mask & valid)
                        v3_has_sig[mid_s] = True
                del v3_m, raw_ck
                n5._clear_cache(device)

            sc_v3 = {
                mid_s: (n5._zscore(v3_acc[mid_s], fp_by_mol[mid_s][1]) if v3_has_sig[mid_s] else np.zeros(len(v3_acc[mid_s]), dtype=np.float64))
                for mid_s in active_mids
            }
            model_scores["ms2clip_v3"] = sc_v3
            used_weights["ms2clip_v3"] = 0.12
            timings["ms2clip_v3"] = round(time.time() - tm_v3, 2)
            print(f"[e004_scorer] Scored ms2clip_v3 ({audit['ms2clip_v3_ckpts']}) on {len(active_mids)} mols in {timings['ms2clip_v3']:.2f}s", flush=True)
    except Exception as e:
        print(f"[e004_scorer] WARN: ms2clip_v3 failed ({type(e).__name__}: {e})", flush=True)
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
        (work_dir / "e004_scorer_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
        print(f"[e004_scorer] COMPLETE: {json.dumps(audit, default=str)}", flush=True)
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
    print("[e004_scorer] failed in rerun: submission.csv kept untouched", flush=True)
'''


CELL42_ADJUDICATOR_AND_FUSION = '''
# ===== e004 Polarity-Aware Multi-Family Rank-1 Adjudicator + 18-Model Hybrid Z-RRF (R2-25 KEEP1) =====
E004_START_MAX_H = 8.75
E004_LIB_GUARD_R1 = 0.825
E004_LIB_GUARD_R25 = 0.800
E004_CAP_BLIND = 16
E004_CAP_NEGDUAL = 10
E004_CAP_NPX = 5
E004_W_LOG = 0.34
E004_RRF_ALPHA = 0.25

_E004_COS8_W = {
    "em_fpformer": 0.19,
    "specconv": 0.15,
    "cross_attn": 0.10,
    "isoset_crossattn": 0.07,
    "molgraph_2d": 0.07,
    "atompeak_bridge": 0.11,
    "fragdiff_emformer": 0.21,
    "fragdiff_bridge": 0.10,
}
_E004_JN4_W = [("v10", 0.48), ("v9", 0.22), ("cp", 0.16), ("v11", 0.14)]
_E004_FAM_W_POS = {"cos8": 0.30, "jn4": 0.26, "tims_cross_iso": 0.13, "ms2clip_v2": 0.10, "ms2clip_v3": 0.06, "dreams": 0.08, "phys": 0.04, "npx": 0.03}
_E004_FAM_W_NEG = {"cos8": 0.24, "jn4": 0.20, "tims_cross_iso": 0.18, "ms2clip_v2": 0.14, "ms2clip_v3": 0.09, "dreams": 0.08, "phys": 0.04, "npx": 0.03}
_E004_BAD_SMIS = frozenset(("", "C", "CC", "CCC"))


def _e004_chem_helpers():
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


def _e004_zvec(L, d):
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


def _e004_zvec_arr(arr: np.ndarray, ok: np.ndarray) -> Optional[np.ndarray]:
    if int(ok.sum()) < 2:
        return None
    sd = float(np.std(arr[ok]))
    if sd < 1e-9:
        return None
    return np.where(ok, (arr - float(np.mean(arr[ok]))) / sd, 0.0)


def _e004_family_signals(top25, mid, score_dicts, jn4_src):
    K = len(top25)
    cos_cols, cos_wsum, cos_acc = [], 0.0, np.zeros(K, dtype=np.float64)
    for cname, cw in _E004_COS8_W.items():
        zc = _e004_zvec(top25, (score_dicts.get(cname) or {}).get(mid))
        if zc is not None:
            cos_cols.append(zc)
            cos_acc += cw * zc
            cos_wsum += cw
    z_cos8 = _e004_zvec_arr(cos_acc / cos_wsum, np.ones(K, dtype=bool)) if cos_wsum > 0 else None

    jn_cols, jn_wsum, jn_acc = [], 0.0, np.zeros(K, dtype=np.float64)
    for jname, jw in _E004_JN4_W:
        zj = _e004_zvec(top25, (jn4_src.get(jname) or {}).get(mid))
        if zj is not None:
            jn_cols.append(zj)
            jn_acc += jw * zj
            jn_wsum += jw
    z_jn4 = _e004_zvec_arr(jn_acc / jn_wsum, np.ones(K, dtype=bool)) if jn_wsum > 0 else None

    z_tci = _e004_zvec(top25, (score_dicts.get("tims_cross_iso") or {}).get(mid))
    z_clip = _e004_zvec(top25, (score_dicts.get("ms2clip_v2") or {}).get(mid))
    z_v3 = _e004_zvec(top25, (score_dicts.get("ms2clip_v3") or {}).get(mid))
    z_dreams = _e004_zvec(top25, (score_dicts.get("dreams_fp") or {}).get(mid))
    z_phys = _e004_zvec(top25, (score_dicts.get("physbreak") or {}).get(mid))
    z_npx = _e004_zvec(top25, (score_dicts.get("npx") or {}).get(mid))

    all_cols = list(cos_cols) + list(jn_cols)
    for z_extra in (z_tci, z_clip, z_v3, z_dreams, z_phys, z_npx):
        if z_extra is not None:
            all_cols.append(z_extra)
    return dict(
        z_cos8=z_cos8, z_jn4=z_jn4, z_tci=z_tci, z_clip=z_clip, z_v3=z_v3,
        z_dreams=z_dreams, z_phys=z_phys, z_npx=z_npx, all_cols=all_cols,
    )


def _e004_run_r1_adjudicator(work_dir: Path, sub_path: Path, score_bundle: dict, c2_state: dict, rerun: bool, guard: Optional[float]) -> dict:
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
    formula, key = _e004_chem_helpers()

    blind_primary, blind_rescue, negdual_cands, npx_cands = [], [], [], []
    n_vetoed = 0
    for row in sub.itertuples(index=False):
        mid = str(row.molecule_id)
        L0 = [s.strip() for s in str(getattr(row, col)).split(";") if s.strip()]
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or L[0] in _E004_BAD_SMIS:
            continue
        if guard is not None and lib_max_map.get(mid, 0.0) >= guard:
            continue
        lead = L[0]
        fl, kl = formula(lead), key(lead)
        if not fl or not kl:
            continue
        same_idx = [r for r in range(1, len(L)) if L[r] not in _E004_BAD_SMIS and formula(L[r]) == fl and key(L[r]) is not None and key(L[r]) != kl]
        if not same_idx:
            continue

        fams = _e004_family_signals(L, mid, score_dicts, jn4_src)
        z_cos8, z_jn4, z_tci, z_clip, z_v3, z_dr, z_ph = (
            fams["z_cos8"], fams["z_jn4"], fams["z_tci"], fams["z_clip"], fams["z_v3"], fams["z_dreams"], fams["z_phys"]
        )
        raw_nx_m = raw_npx.get(mid) or {}

        di, dg = ice_out.get(mid) or {}, gl_out.get(mid) or {}
        has_ice_gl = any(v is not None for v in di.values()) or any(v is not None for v in dg.values())
        is_pos_only = mid in pos_only_mids

        jn_dicts = [jn4_src[k].get(mid) or {} for k, _ in _E004_JN4_W]
        has_all_jn = all(bool(d) for d in jn_dicts)
        jn_zn = [_e004_zvec(L, d) for d in jn_dicts]

        # Arm A: ICE-blind lists (primary c2a + cross-family veto + tims_cross_iso/ms2clip_v2 rescue)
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
                    fused_jn = sum(w * float(z[r] - z[0]) for (_, w), z in zip(_E004_JN4_W, jn_zn))
                    d_cos = float(z_cos8[r] - z_cos8[0]) if z_cos8 is not None else 0.0
                    d_tci = float(z_tci[r] - z_tci[0]) if z_tci is not None else 0.0
                    d_clip = float(z_clip[r] - z_clip[0]) if z_clip is not None else 0.0
                    d_v3 = float(z_v3[r] - z_v3[0]) if z_v3 is not None else 0.0
                    d_dr = float(z_dr[r] - z_dr[0]) if z_dr is not None else 0.0
                    d_ph = float(z_ph[r] - z_ph[0]) if z_ph is not None else 0.0

                    if beats == 4:
                        if z_cos8 is not None and d_cos < -0.15 and (
                            (z_dr is not None and d_dr < -0.10)
                            or (z_ph is not None and d_ph < -0.10)
                            or (z_clip is not None and d_clip < -0.15)
                            or (z_tci is not None and d_tci < -0.15)
                        ):
                            n_vetoed += 1
                            continue
                        tup = (agreed_jn, fused_jn, -r, r, c)
                        if best_p is None or tup[:3] > best_p[:3]:
                            best_p = tup
                    elif beats >= 3 and r <= 9 and z_cos8 is not None and d_cos > 0.30:
                        dr_ok = (z_dr is None) or (d_dr > 0.35)
                        ph_ok = (z_ph is None) or (d_ph > 0.20)
                        alt_ok = (
                            (dr_ok and ph_ok and (z_dr is not None or z_ph is not None))
                            or (z_clip is not None and d_clip > 0.35)
                            or (z_tci is not None and d_tci > 0.35)
                        )
                        if alt_ok:
                            tup_r = (fused_jn + d_cos + d_dr + 0.5 * d_ph + 0.8 * d_clip + 0.9 * d_tci + 0.5 * d_v3, -r, r, c)
                            if best_res is None or tup_r[:2] > best_res[:2]:
                                best_res = tup_r
                if best_p is not None:
                    blind_primary.append((best_p[0], best_p[1], mid, lead, best_p[4], int(best_p[3] + 1), "blind_c2a"))
                elif best_res is not None:
                    blind_rescue.append((best_res[0], mid, lead, best_res[3], int(best_res[2] + 1), "blind_rescue"))

        # Arm B-NegDual: STRICTLY ~pos_only ICE-covered lists (NEVER pos_only!)
        elif has_ice_gl and not is_pos_only:
            assert mid not in pos_only_mids, "CRITICAL: pos_only leaked into Arm B-NegDual!"
            v10d = jn4_src["v10"].get(mid) or {}
            v10_lead = v10d.get(lead)
            if v10_lead is not None and z_jn4 is not None and z_cos8 is not None and (z_dr is not None or z_ph is not None):
                best_nd = None
                for r in same_idx:
                    if r > 5:
                        continue
                    c = L[r]
                    v10_c = v10d.get(c)
                    if v10_c is None or not (float(v10_c) > float(v10_lead)):
                        continue
                    d_jn = float(z_jn4[r] - z_jn4[0])
                    d_cos = float(z_cos8[r] - z_cos8[0])
                    d_tci = float(z_tci[r] - z_tci[0]) if z_tci is not None else 0.0
                    d_clip = float(z_clip[r] - z_clip[0]) if z_clip is not None else 0.0
                    d_v3 = float(z_v3[r] - z_v3[0]) if z_v3 is not None else 0.0
                    d_dr = float(z_dr[r] - z_dr[0]) if z_dr is not None else 0.0
                    d_ph = float(z_ph[r] - z_ph[0]) if z_ph is not None else 0.0
                    dr_ok = (z_dr is None) or (d_dr > 0.20)
                    ph_ok = (z_ph is None) or (d_ph > 0.10)
                    clip_ok = (z_clip is None) or (d_clip > 0.20)
                    tci_ok = (z_tci is None) or (d_tci > 0.15)
                    v3_ok = (z_v3 is None) or (d_v3 > 0.05)
                    if d_jn > 0.30 and d_cos > 0.25 and dr_ok and ph_ok and clip_ok and tci_ok and v3_ok:
                        margin = d_jn + d_cos + d_dr + 0.5 * d_ph + 0.8 * d_clip + 0.9 * d_tci + 0.5 * d_v3
                        tup_nd = (margin, -r, r, c)
                        if best_nd is None or tup_nd[:2] > best_nd[:2]:
                            best_nd = tup_nd
                if best_nd is not None:
                    negdual_cands.append((best_nd[0], mid, lead, best_nd[3], int(best_nd[2] + 1), "negdual_7fam"))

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
    npx_cands.sort(reverse=True)

    selected = []
    used_mids = set()
    for item in (blind_primary + [(-1e9, x[0], x[1], x[2], x[3], x[4], x[5]) for x in blind_rescue])[:E004_CAP_BLIND]:
        mid, lead, chal, rk, br = item[2], item[3], item[4], item[5], item[6]
        if mid not in used_mids:
            used_mids.add(mid)
            selected.append(dict(mid=mid, lead=lead, chal=chal, rank=rk, branch=br))
    for _, mid, lead, chal, rk, br in negdual_cands[:E004_CAP_NEGDUAL]:
        if mid not in used_mids:
            used_mids.add(mid)
            selected.append(dict(mid=mid, lead=lead, chal=chal, rank=rk, branch=br))
    for _, mid, lead, chal, rk, br in npx_cands[:E004_CAP_NPX]:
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
        fired_negdual=sum(e["branch"] == "negdual_7fam" for e in selected),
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
    print(f"[e004_r1adj] {json.dumps({k: v for k, v in r1_audit.items() if k != 'fired'}, default=str)}", flush=True)
    return r1_audit


def _e004_run_r2_25_fusion(work_dir: Path, sub_path: Path, score_bundle: dict, c2_state: dict, lib_shield_tau: Optional[float]) -> dict:
    t0 = time.time()
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in sub.columns else "predicted_smiles"
    score_dicts = score_bundle["score_dicts"]
    lib_max_map = score_bundle["lib_max_map"]
    pos_only_mids = score_bundle["pos_only_mids"]
    active_set = set(score_bundle["active_mids"])
    jn4_src = {
        "v10": c2_state.get("_v10_out") or {},
        "v9": c2_state.get("_v9_out") or {},
        "cp": c2_state.get("_cp_out") or {},
        "v11": c2_state.get("_v11_out") or {},
    }

    def _rrf(mat: np.ndarray, k_rrf: float = 4.0) -> np.ndarray:
        K, M = mat.shape
        acc = np.zeros(K, dtype=np.float64)
        for c in range(M):
            v = mat[:, c]
            ord_c = np.argsort(-v, kind="stable")
            for rnk, idx in enumerate(ord_c):
                acc[idx] += 1.0 / (k_rrf + float(rnk))
        return acc

    new_preds, n_reranked, n_top5_changed, n_r1_moved, n_pos_mols, n_neg_mols = [], 0, 0, 0, 0, 0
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
        fams = _e004_family_signals(top25, mid, score_dicts, jn4_src)
        fam_map = {
            "cos8": fams["z_cos8"],
            "jn4": fams["z_jn4"],
            "tims_cross_iso": fams["z_tci"],
            "ms2clip_v2": fams["z_clip"],
            "ms2clip_v3": fams["z_v3"],
            "dreams": fams["z_dreams"],
            "phys": fams["z_phys"],
            "npx": fams["z_npx"],
        }
        is_pos_only = mid in pos_only_mids
        fam_w = _E004_FAM_W_POS if is_pos_only else _E004_FAM_W_NEG
        if is_pos_only:
            n_pos_mols += 1
        else:
            n_neg_mols += 1

        w_acc, sig_acc = 0.0, np.zeros(K, dtype=np.float64)
        for fk, fw in fam_w.items():
            if fam_map[fk] is not None:
                sig_acc += fw * fam_map[fk]
                w_acc += fw

        if w_acc <= 0.0:
            new_preds.append(sep.join(cands))
            continue

        ok_all = np.ones(K, dtype=bool)
        z_lin = _e004_zvec_arr(sig_acc / w_acc, ok_all)
        if z_lin is None:
            new_preds.append(sep.join(cands))
            continue

        if fams["all_cols"] and E004_RRF_ALPHA > 0.0:
            z_rrf = _e004_zvec_arr(_rrf(np.stack(fams["all_cols"], axis=1), k_rrf=4.0), ok_all)
            sig_rrf = _e004_zvec_arr((1.0 - E004_RRF_ALPHA) * z_lin + E004_RRF_ALPHA * (z_rrf if z_rrf is not None else z_lin), ok_all)
            sig = z_lin if sig_rrf is None else sig_rrf
        else:
            sig = z_lin

        ix = np.arange(K, dtype=np.float64)
        sc = -np.log1p(ix) + E004_W_LOG * sig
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
        shutil.copyfile(sub_path, work_dir / "submission_pre_e004_fuse.csv")
        tmp = sub_path.with_name("submission.e004_tmp.csv")
        new_df.to_csv(tmp, index=False)
        assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(new_df)
        os.replace(tmp, sub_path)
    f_audit = dict(
        status=("written" if n_reranked > 0 else "unchanged"),
        reranked=n_reranked, top5_changed=n_top5_changed, r1_moved=n_r1_moved,
        pos_only_fused=n_pos_mols, neg_or_dual_fused=n_neg_mols,
        seconds=round(time.time() - t0, 2),
    )
    (work_dir / "e004_r25_audit.json").write_text(json.dumps(f_audit, indent=2, default=str), encoding="utf-8")
    print(f"[e004_r25] {json.dumps(f_audit)}", flush=True)
    return f_audit


def _run_e004_cell42():
    import tempfile
    nb_t0 = globals().get("NB_T0")
    rerun = bool(globals().get("IS_RERUN"))
    if rerun and isinstance(nb_t0, (int, float)) and (time.time() - float(nb_t0)) / 3600.0 > E004_START_MAX_H:
        print("[e004_cell42] skipped due to session guard", flush=True)
        return

    sb = globals().get("_MSLAB_SCORES")
    c2s = globals().get("_C2_E160_STATE") or {}
    assert isinstance(sb, dict), "_MSLAB_SCORES missing!"
    work_dir = Path("/kaggle/working")
    sub_path = work_dir / "submission.csv"

    _r1_aud = _e004_run_r1_adjudicator(work_dir, sub_path, sb, c2s, rerun=rerun, guard=(E004_LIB_GUARD_R1 if rerun else None))
    _r25_aud = _e004_run_r2_25_fusion(work_dir, sub_path, sb, c2s, lib_shield_tau=E004_LIB_GUARD_R25)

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
        with tempfile.TemporaryDirectory(prefix="e004_st_") as td:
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
            assert "dreams_fp" in aud_st.get("models_used", {}), f"dreams_fp missing in {aud_st}"
            assert "physbreak" in aud_st.get("models_used", {}), f"physbreak missing in {aud_st}"
            assert "npx" in aud_st.get("models_used", {}), f"npx missing in {aud_st}"
            assert "ms2clip_v2" in aud_st.get("models_used", {}), f"ms2clip_v2 missing in {aud_st}"
            assert "tims_cross_iso" in aud_st.get("models_used", {}), f"tims_cross_iso missing in {aud_st}"
            assert len(aud_st.get("ms2clip_v2_ckpts") or []) >= 1, f"ms2clip_v2_ckpts missing in {aud_st}"
            assert len(aud_st.get("tims_cross_iso_ckpts") or []) >= 1, f"tims_cross_iso_ckpts missing in {aud_st}"
            if aud_st.get("ms2clip_v3_ckpts"):
                assert "ms2clip_v3" in aud_st.get("models_used", {}), f"ms2clip_v3 missing despite ckpts: {aud_st}"
            assert aud_st.get("n_jn4_full4", 0) >= 1, f"jn4 missing in {aud_st}"
            r1_st = _e004_run_r1_adjudicator(tdp, st_sub, sb_st, c2s, rerun=True, guard=None)
            r25_st = _e004_run_r2_25_fusion(tdp, st_sub, sb_st, c2s, lib_shield_tau=None)
            print("[e004_selftest] PASS:", json.dumps({"scorer": aud_st, "r1": {k: v for k, v in r1_st.items() if k != "fired"}, "r25": r25_st}, default=str), flush=True)


try:
    _run_e004_cell42()
except Exception:
    import traceback
    traceback.print_exc()
    if not globals().get("IS_RERUN"):
        raise
    print("[e004_cell42] failed in rerun: submission.csv kept safe", flush=True)
'''


AUDIT_CELL_CODE = '''
# ===== mslab Final Lego Metric Audit & Telemetry =====
import json as _ms_json
import sys as _ms_sys
from pathlib import Path as _ms_Path
import pandas as _ms_pd

if "/kaggle/working" not in _ms_sys.path:
    _ms_sys.path.insert(0, "/kaggle/working")

from mslab.config import detect_runtime as _ms_detect
from mslab.metric import assert_monotone_identities, dedup_smiles_by_metric, metric_identity

_ms_env = _ms_detect()
_ms_sub_path = _ms_env.work_dir / "submission.csv"
_ms_sub = _ms_pd.read_csv(_ms_sub_path, dtype=str, keep_default_na=False)
_ms_sample = _ms_pd.read_csv(_ms_env.sample_submission, dtype=str, keep_default_na=False)

assert list(_ms_sub.columns) == ["molecule_id", "smiles"], f"Bad cols: {list(_ms_sub.columns)}"
assert _ms_sub["molecule_id"].tolist() == _ms_sample["molecule_id"].tolist(), "molecule_id order mismatch"

_ms_fixed_rows = []
_ms_dups_removed = 0
_ms_invalid_removed = 0
_ms_lengths = []

for _mid, _raw in zip(_ms_sub["molecule_id"], _ms_sub["smiles"]):
    _orig = [s.strip() for s in str(_raw).split(";") if s.strip()]
    _clean = dedup_smiles_by_metric(_orig, limit=25)
    if not _clean:
        _clean = ["CCO"]
    else:
        assert_monotone_identities(_orig[:25], _clean)
    _orig25_ids = [metric_identity(s) for s in _orig[:25] if metric_identity(s) is not None]
    _ms_dups_removed += max(0, len(_orig25_ids) - len(set(_orig25_ids)))
    _ms_invalid_removed += sum(1 for s in _orig[:25] if metric_identity(s) is None)
    _ms_lengths.append(len(_clean))
    _ms_fixed_rows.append((_mid, ";".join(_clean)))

_ms_out = _ms_pd.DataFrame(_ms_fixed_rows, columns=["molecule_id", "smiles"])
_ms_tmp = _ms_sub_path.with_name("submission.mslab_tmp.csv")
_ms_out.to_csv(_ms_tmp, index=False)
assert _ms_pd.read_csv(_ms_tmp, dtype=str, keep_default_na=False).equals(_ms_out), "CSV roundtrip failed"
_ms_tmp.replace(_ms_sub_path)

_ms_audit = {
    "tag": "e004_v3_iceberg5090_full",
    "is_kaggle": _ms_env.is_kaggle,
    "is_rerun": _ms_env.is_rerun,
    "rows": len(_ms_out),
    "median_candidates": float(_ms_pd.Series(_ms_lengths).median()),
    "min_candidates": int(min(_ms_lengths)),
    "dups_removed_by_official_identity": int(_ms_dups_removed),
    "invalid_smiles_removed": int(_ms_invalid_removed),
}
(_ms_env.work_dir / "mslab_audit.json").write_text(_ms_json.dumps(_ms_audit, indent=2), encoding="utf-8")
print("[mslab_audit]", _ms_json.dumps(_ms_audit), flush=True)
'''.strip()


def _cell_src(cell: dict) -> str:
    s = cell.get("source", "")
    return "".join(s) if isinstance(s, list) else str(s)


def _patch_e160_cell(orig_src: str) -> str:
    ns: dict = {}
    prefix = orig_src.split("exec(compile(")[0]
    exec(prefix, ns)
    raw_z = ns["_E160_CELL35_Z"]
    inner = zlib.decompress(base64.b64decode(raw_z)).decode("utf-8")
    assert GLACIER_OLD_BLOCK in inner, "GLACIER_OLD_BLOCK not found in Cell 37!"
    assert E160_COMMIT_ASSERT_OLD in inner, "E160_COMMIT_ASSERT_OLD not found in Cell 37!"
    inner = inner.replace(GLACIER_OLD_BLOCK, GLACIER_NEW_BLOCK, 1)
    inner = inner.replace(E160_COMMIT_ASSERT_OLD, E160_COMMIT_ASSERT_NEW, 1)
    ast.parse(inner)
    re_b64 = base64.b64encode(lzma.compress(inner.encode("utf-8"), preset=9)).decode("ascii")
    return "\n".join([
        "# Cell 37 (e004 patched): e160 + GLACIER-5090 + ICEBERG-IntenGNN-5090 w/ fail-closed fallback",
        "import base64 as _e160_b64, lzma as _e160_lz",
        f"_E160_CELL35_Z = {re_b64!r}",
        "exec(compile(_e160_lz.decompress(_e160_b64.b64decode(_E160_CELL35_Z)).decode('utf-8'), 'e160_0524_strat_k1_6p_h1n1.py', 'exec'), globals())",
    ])


def _lzma_wrap(src: str, filename: str, header_comment: str) -> str:
    ast.parse(src)
    b64 = base64.b64encode(lzma.compress(src.encode("utf-8"), preset=9)).decode("ascii")
    return "\n".join([
        f"# {header_comment}",
        "import base64 as _e004_b64, lzma as _e004_lz",
        f"_E004_Z = {b64!r}",
        f"exec(compile(_e004_lz.decompress(_e004_b64.b64decode(_E004_Z)).decode('utf-8'), {filename!r}, 'exec'), globals())",
    ])


def _patch_cell41_scorer(orig_src: str) -> str:
    marker_sig = "lib_shield_override: Optional[Dict[str, float]] = None,"
    marker_body = "    audit[\"all_eight_self_ok\"] = (len(used_weights) == 8)"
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
        audit["ms2clip_v3_ckpts"] = []
        audit["status"] = "no_active_mols"
        audit["seconds"] = round(time.time() - t0, 2)
        _empty_b = {"score_dicts": {}, "raw_npx": {}, "active_mids": [], "lib_max_map": lib_max_map, "pos_only_mids": pos_only_mids, "audit": audit}
        if export_global:
            globals()["_MSLAB_SCORES"] = _empty_b
            (work_dir / "e004_scorer_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
        return _empty_b"""
    assert marker_sig in orig_src, "marker_sig not found in Cell 41"
    assert marker_body in orig_src, "marker_body not found in Cell 41"
    assert early_old in orig_src, "early_old block not found in Cell 41"

    head = orig_src.split(marker_body)[0]
    head = head.replace(
        marker_sig,
        marker_sig + "\n    export_global: bool = True,",
        1,
    )
    head = head.replace(
        "if len(cands) < 3 or mid not in test_mids:",
        "if len(cands) < 2 or mid not in test_mids:",
        1,
    )
    head = head.replace(early_old, early_new, 1)
    code = head + CELL41_SCORER_TAIL
    ast.parse(code)
    return code


def build(kernel_id: str = "kadirov0/casmi26-e004-gold-5090-ensemble") -> Path:
    root = Path(__file__).resolve().parent.parent
    src_nb_path = root / "notebooks" / "cosmorin__how-to-reach-silver-casmi26-0-532-reproduction" / "how-to-reach-silver-casmi26-0-532-reproduction.ipynb"
    src_meta_path = src_nb_path.with_name("kernel-metadata.json")

    nb = json.loads(src_nb_path.read_text(encoding="utf-8"))
    src_meta = json.loads(src_meta_path.read_text(encoding="utf-8"))

    # 1. Materialize mslab/ cell (LZMA-compressed)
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
    cell_scorer = _cell("code", _lzma_wrap(_patch_cell41_scorer(_cell_src(orig_cells[41])), "e004_scorer.py", "e004 Unified 18-Model Scorer + RTX5090 MS2CLIPv2 + TimsCrossIso + MS2CLIPv3 (LZMA)"))
    cell_adj_fuse = _cell("code", _lzma_wrap(CELL42_ADJUDICATOR_AND_FUSION.strip(), "e004_adj_fuse.py", "e004 Polarity-Aware R1 Adj & R2-25 Fusion (LZMA)"))
    ast.parse(AUDIT_CELL_CODE)

    new_cells = (
        [_cell("markdown", "# CASMI26 e004 — Gold 5090 Ensemble (`GLACIER+ICEBERG 5090` + `MS2-CLIP v2/v3` + `TimsCrossIso`)")]
        + [_cell("code", mat_code)]
        + [c for c in orig_cells[:40] if c.get("cell_type") == "code"]
        + [cell_scorer, cell_adj_fuse, orig_cells[42], _cell("code", AUDIT_CELL_CODE)]
    )
    nb["cells"] = new_cells

    out_dir = root / "build" / "e004_gold"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = kernel_id.split("/")[-1]
    out_nb = out_dir / f"{slug}.ipynb"
    out_nb.write_text(json.dumps(nb, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    nb_bytes = out_nb.stat().st_size
    assert nb_bytes < 990_000, f"Notebook too large for Kaggle 1 MB limit: {nb_bytes}"

    ds_sources = list(src_meta["dataset_sources"])
    for extra_ds in (
        "saiprakashnayak/casmi26-dreamsfp-d3-full",
        "zjzdgrzh/casmi26-physbreak-isomer-v1",
        "kadirov0/casmi26-mslab-5090-models",
    ):
        if extra_ds not in ds_sources:
            ds_sources.append(extra_ds)

    k_sources = list(src_meta["kernel_sources"])
    for extra_k in ("hukumjailer/casmi26-timstof-glacier-fold0",):
        if extra_k not in k_sources:
            k_sources.append(extra_k)

    meta = {
        "id": kernel_id,
        "title": "CASMI26 e004 Gold 5090 Ensemble",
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
    print(f"Built e004 Gold kernel -> {out_nb} ({nb_bytes / 1024:.1f} KB) | ds={len(ds_sources)} | kernels={len(k_sources)} | gpu=NvidiaTeslaT4")
    return out_nb


if __name__ == "__main__":
    build()
