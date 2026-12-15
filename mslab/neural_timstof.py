"""Layer 3: Pillar P3 — `timsTOF-Native` Pos+Neg Hard-Isomer Contrastive Dual-Encoder (`MS2-CLIP`).

Shared single-source-of-truth module used by BOTH Kaggle training (`train_timstof_ms2clip.py`)
and offline drop-in inference (`TimsTOFMS2ClipBlock`), guaranteeing zero training-serving skew.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from pathlib import Path
from typing import Any
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

from mslab.config import RuntimeEnv
from mslab.stage import register_stage
from mslab.types import PipelineState

RDLogger.DisableLog("rdApp.*")

MS2CLIP_CFG: dict[str, Any] = {
    "max_peaks": 96,
    "fp_dim": 4285,
    "d_spec": 384,
    "d_emb": 512,
    "n_layers": 5,
    "n_heads": 6,
}

ADDUCT_VOCAB: tuple[str, ...] = (
    "<UNK>", "[M+H]+", "[M-H]-", "[M+Na]+", "[M+CH2O2-H]-", "[M+NH4]+",
    "[M-H2O+H]+", "[M+H-H2O]+", "[M+K]+", "[M+Cl]-", "[M-H2O-H]-",
    "[2M+H]+", "[2M-H]-", "[2M+Na]+", "[M+FA-H]-", "[M+HCOO]-",
)
ADDUCT_TO_ID: dict[str, int] = {a: i for i, a in enumerate(ADDUCT_VOCAB)}

INSTR_VOCAB: tuple[str, ...] = ("<UNK>", "timstof", "orbitrap", "qtof")
INSTR_TO_ID: dict[str, int] = {k: i for i, k in enumerate(INSTR_VOCAB)}

_GEN1 = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=1024)
_GEN2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_GEN3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)


def parse_ce(ce_ev: Any, ce_orig: Any) -> float:
    for v in (ce_ev, ce_orig):
        try:
            f = float(v)
            if math.isfinite(f) and 0.0 <= f <= 200.0:
                return f
        except Exception:
            pass
    if "," in str(ce_orig or ""):
        return 40.0
    return 35.0


def instr_id(inst: Any) -> int:
    s = str(inst or "").lower()
    if "tims" in s or ("tof" in s and "qtof" not in s):
        return INSTR_TO_ID["timstof"]
    if any(k in s for k in ("orbitrap", "ft", "lumos", "exploris")):
        return INSTR_TO_ID["orbitrap"]
    if "qtof" in s or "tof" in s:
        return INSTR_TO_ID["qtof"]
    return 0


@lru_cache(maxsize=60_000)
def featurize_mol_vector(smiles: str) -> np.ndarray | None:
    """Compute 4285-d multi-radius ECFP + MACCS + NLC/2D descriptor vector in float16."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return None
    f1 = np.clip(_GEN1.GetCountFingerprintAsNumPy(mol), 0, 15).astype(np.float32) / 15.0
    f2 = np.clip(_GEN2.GetCountFingerprintAsNumPy(mol), 0, 15).astype(np.float32) / 15.0
    f3 = np.clip(_GEN3.GetCountFingerprintAsNumPy(mol), 0, 15).astype(np.float32) / 15.0
    maccs = np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
    n_oh = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "O" and a.GetTotalNumHs() >= 1)
    n_nh = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "N" and a.GetTotalNumHs() >= 1)
    n_s = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "S")
    n_p = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "P")
    n_hal = sum(1 for a in mol.GetAtoms() if a.GetSymbol() in ("F", "Cl", "Br", "I"))
    descs = np.array([
        Descriptors.ExactMolWt(mol) / 1000.0,
        Descriptors.MolLogP(mol) / 10.0,
        rdMolDescriptors.CalcTPSA(mol) / 300.0,
        rdMolDescriptors.CalcNumHBD(mol) / 15.0,
        rdMolDescriptors.CalcNumHBA(mol) / 20.0,
        rdMolDescriptors.CalcNumRotatableBonds(mol) / 25.0,
        rdMolDescriptors.CalcNumRings(mol) / 10.0,
        rdMolDescriptors.CalcNumAromaticRings(mol) / 8.0,
        rdMolDescriptors.CalcFractionCSP3(mol),
        mol.GetNumHeavyAtoms() / 70.0,
        Chem.GetFormalCharge(mol) / 2.0,
        n_oh / 15.0,
        n_nh / 10.0,
        n_s / 4.0,
        n_p / 2.0,
        n_hal / 6.0,
        float(rdMolDescriptors.CalcNumAliphaticRings(mol)) / 8.0,
        float(rdMolDescriptors.CalcNumHeterocycles(mol)) / 8.0,
        float(rdMolDescriptors.CalcNumAmideBonds(mol)) / 6.0,
        float(rdMolDescriptors.CalcNumSpiroAtoms(mol)) / 3.0,
        float(rdMolDescriptors.CalcNumBridgeheadAtoms(mol)) / 4.0,
        float(Descriptors.qed(mol)),
    ], dtype=np.float32)
    vec = np.concatenate([f1, f2, f3, maccs, descs], axis=0)
    return np.clip(np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=-1.0), -2.0, 2.0).astype(np.float16)


def clean_peaks(mz: Any, it: Any, prec: float, max_peaks: int = 96) -> np.ndarray | None:
    mza = np.asarray(mz, dtype=np.float32)
    ita = np.asarray(it, dtype=np.float32)
    if len(mza) == 0 or not math.isfinite(prec) or prec <= 40.0:
        return None
    mask = (mza > 10.0) & (mza <= prec + 2.0) & (ita > 0.0)
    if not np.any(mask):
        return None
    mza, ita = mza[mask], ita[mask]
    mx = float(ita.max())
    if mx <= 0.0:
        return None
    ita = ita / mx
    keep = ita >= 0.002
    mza, ita = mza[keep], ita[keep]
    if len(mza) < 3:
        return None
    if len(mza) > max_peaks:
        top = np.argsort(-ita)[:max_peaks]
        mza, ita = mza[top], ita[top]
    order = np.argsort(mza)
    return np.stack([mza[order], ita[order]], axis=-1).astype(np.float32)


def encode_peak_tensor(peaks_list: list[np.ndarray], precs: np.ndarray, max_peaks: int = 96):
    import torch

    b = len(peaks_list)
    feats = np.zeros((b, max_peaks, 7), dtype=np.float32)
    pad_mask = np.ones((b, max_peaks), dtype=bool)
    for i, (pk, pr) in enumerate(zip(peaks_list, precs)):
        n = min(len(pk), max_peaks)
        mz, it = pk[:n, 0], pk[:n, 1]
        nl = np.maximum(0.0, float(pr) - mz)
        feats[i, :n, 0] = mz / 1000.0
        feats[i, :n, 1] = mz / max(float(pr), 50.0)
        feats[i, :n, 2] = nl / 1000.0
        feats[i, :n, 3] = mz - np.round(mz)
        feats[i, :n, 4] = nl - np.round(nl)
        feats[i, :n, 5] = np.log1p(it * 100.0) / 4.62
        feats[i, :n, 6] = np.argsort(np.argsort(-it)).astype(np.float32) / max(n, 1)
        pad_mask[i, :n] = False
    return torch.from_numpy(feats), torch.from_numpy(pad_mask)


def build_ms2clip_model(cfg: dict[str, Any] | None = None):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    c = cfg or MS2CLIP_CFG

    class FourierPeakEmbed(nn.Module):
        def __init__(self, d_model: int = 384):
            super().__init__()
            freqs = 2.0 * math.pi * torch.exp(torch.linspace(math.log(0.01), math.log(50.0), 48))
            self.register_buffer("freqs", freqs)
            self.proj = nn.Sequential(nn.Linear(7 + 48 * 4, d_model), nn.GELU(), nn.LayerNorm(d_model))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            mz, nl = x[..., 0:1] * 1000.0, x[..., 2:3] * 1000.0
            a1, a2 = mz * self.freqs, nl * self.freqs
            return self.proj(torch.cat([x, torch.sin(a1), torch.cos(a1), torch.sin(a2), torch.cos(a2)], dim=-1))

    class MolResBlock(nn.Module):
        def __init__(self, d: int, drop: float = 0.12):
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.net(x)

    class MS2ClipModel(nn.Module):
        def __init__(self, fp_dim: int, d_spec: int, d_emb: int, n_layers: int, n_heads: int):
            super().__init__()
            self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB), 64)
            self.mode_emb = nn.Embedding(2, 32)
            self.instr_emb = nn.Embedding(len(INSTR_VOCAB), 32)
            self.ce_proj = nn.Linear(1, 32)
            self.cond_to_spec = nn.Linear(160, d_spec)
            self.cond_to_film = nn.Sequential(nn.Linear(160, 768), nn.GELU(), nn.Linear(768, 768 * 2))

            self.cls_tok = nn.Parameter(torch.randn(1, 1, d_spec) * 0.02)
            self.peak_embed = FourierPeakEmbed(d_spec)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_spec, nhead=n_heads, dim_feedforward=d_spec * 3,
                dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
            )
            self.spec_enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
            self.spec_head = nn.Sequential(nn.LayerNorm(d_spec), nn.Linear(d_spec, d_emb))

            self.mol_in = nn.Sequential(nn.Linear(fp_dim, 768), nn.LayerNorm(768), nn.GELU(), nn.Dropout(0.1))
            self.mol_blocks = nn.Sequential(MolResBlock(768), MolResBlock(768), MolResBlock(768))
            self.mol_head = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d_emb))
            self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

        def encode_cond(self, add_id, mode_id, instr_i, ce):
            return torch.cat([
                self.adduct_emb(add_id),
                self.mode_emb(mode_id),
                self.instr_emb(instr_i),
                torch.tanh(self.ce_proj(ce.unsqueeze(-1) / 100.0)),
            ], dim=-1)

        def encode_spec(self, pk_feats, pad_mask, cond):
            b = pk_feats.size(0)
            x = torch.cat([self.cls_tok.expand(b, -1, -1), self.cond_to_spec(cond).unsqueeze(1), self.peak_embed(pk_feats)], dim=1)
            full_mask = torch.cat([torch.zeros((b, 2), dtype=torch.bool, device=pad_mask.device), pad_mask], dim=1)
            return F.normalize(self.spec_head(self.spec_enc(x, src_key_padding_mask=full_mask)[:, 0]), dim=-1)

        def encode_mol(self, fp_x, cond):
            h = self.mol_in(fp_x)
            gamma, beta = self.cond_to_film(cond).chunk(2, dim=-1)
            h = h * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
            return F.normalize(self.mol_head(self.mol_blocks(h)), dim=-1)

    return MS2ClipModel(c["fp_dim"], c["d_spec"], c["d_emb"], c["n_layers"], c["n_heads"])


def spectrum_quality_weight(peaks: np.ndarray, ce_orig: str) -> float:
    """Upweight rich, stepped, high-entropy spectra vs sparse low-CE scans."""
    p = peaks[:, 1]
    p = p / (p.sum() + 1e-9)
    ent = float(-(p * np.log(p + 1e-9)).sum())
    n_pk = min(len(peaks), 40) / 40.0
    stepped_bonus = 1.25 if "," in str(ce_orig) else 1.0
    return max(0.25, (0.4 + 0.35 * min(ent / 3.0, 1.5) + 0.25 * n_pk) * stepped_bonus)


@register_stage("timstof_ms2clip")
@dataclass
class TimsTOFMS2ClipBlock:
    """Drop-in Pillar P3 Lego Stage scoring candidates with `ms2clip_all`, `ms2clip_pos`, `ms2clip_neg`, `ms2clip_max`."""
    ckpt_path: str = ""
    name: str = "timstof_ms2clip"
    protect_rank1: bool = False
    session_guard_s: float | None = None
    _model: Any = field(default=None, init=False, repr=False)

    def _locate_ckpt(self, env: RuntimeEnv) -> Path | None:
        if self.ckpt_path and Path(self.ckpt_path).is_file():
            return Path(self.ckpt_path)
        for root in (env.work_dir, env.input_dir, env.root_dir):
            if root.exists():
                hits = list(root.rglob("ms2clip_timstof_fold0.pt"))
                if hits:
                    return hits[0]
        return None

    def run(self, state: PipelineState, env: RuntimeEnv) -> dict[str, Any]:
        try:
            import torch
        except ImportError:
            return {"status": "torch_unavailable_skipped"}
        ckpt = self._locate_ckpt(env)
        if ckpt is None:
            return {"status": "ckpt_not_found_skipped"}

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if self._model is None:
            payload = torch.load(ckpt, map_location="cpu", weights_only=False)
            m = build_ms2clip_model(payload.get("cfg", MS2CLIP_CFG))
            m.load_state_dict(payload["state_dict"], strict=True)
            self._model = m.to(device).eval()

        queries = state.artifacts.get("queries", {})
        scored = 0
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            for mid in state.molecule_ids:
                q = queries.get(mid)
                lst = state.candidates.get(mid, [])
                if q is None or not lst:
                    continue
                recs = []
                for sp in q.spectra:
                    pk = clean_peaks(sp.mzs, sp.intensities, sp.precursor_mz, MS2CLIP_CFG["max_peaks"])
                    if pk is not None:
                        mo = 1 if "neg" in sp.ionization_mode.lower() else 0
                        w = spectrum_quality_weight(pk, sp.collision_energy_orig)
                        recs.append((ADDUCT_TO_ID.get(sp.adduct.strip(), 0), mo, instr_id(sp.instrument_type), parse_ce(None, sp.collision_energy_orig), sp.precursor_mz, pk, w))
                if not recs:
                    continue

                vecs = [featurize_mol_vector(c.smiles) for c in lst]
                valid_idx = [i for i, v in enumerate(vecs) if v is not None]
                if not valid_idx:
                    continue
                fp_t = torch.from_numpy(np.stack([vecs[i] for i in valid_idx], axis=0).astype(np.float32)).to(device)

                pk_f, pk_m = encode_peak_tensor([r[5] for r in recs], np.array([r[4] for r in recs], dtype=np.float32), MS2CLIP_CFG["max_peaks"])
                cond = self._model.encode_cond(
                    torch.tensor([r[0] for r in recs], device=device, dtype=torch.long),
                    torch.tensor([r[1] for r in recs], device=device, dtype=torch.long),
                    torch.tensor([r[2] for r in recs], device=device, dtype=torch.long),
                    torch.tensor([r[3] for r in recs], device=device, dtype=torch.float32),
                )
                z_sp = self._model.encode_spec(pk_f.to(device), pk_m.to(device), cond)  # [S, D]

                all_s = np.zeros((len(recs), len(valid_idx)), dtype=np.float64)
                for s_i in range(len(recs)):
                    z_m = self._model.encode_mol(fp_t, cond[s_i : s_i + 1].expand(len(valid_idx), -1))
                    all_s[s_i] = (z_m @ z_sp[s_i]).float().cpu().numpy()

                ws = np.array([r[6] for r in recs], dtype=np.float64)
                modes = np.array([r[1] for r in recs], dtype=np.int32)
                w_all = (all_s * ws[:, None]).sum(axis=0) / ws.sum()
                mx_all = all_s.max(axis=0)
                pos_mask, neg_mask = (modes == 0), (modes == 1)
                w_pos = (all_s[pos_mask] * ws[pos_mask, None]).sum(axis=0) / ws[pos_mask].sum() if pos_mask.any() else None
                w_neg = (all_s[neg_mask] * ws[neg_mask, None]).sum(axis=0) / ws[neg_mask].sum() if neg_mask.any() else None

                for k, cand_i in enumerate(valid_idx):
                    lst[cand_i].scores["ms2clip_all"] = float(w_all[k])
                    lst[cand_i].scores["ms2clip_max"] = float(mx_all[k])
                    if w_pos is not None:
                        lst[cand_i].scores["ms2clip_pos"] = float(w_pos[k])
                    if w_neg is not None:
                        lst[cand_i].scores["ms2clip_neg"] = float(w_neg[k])
                scored += 1
        return {"molecules_scored": scored}
