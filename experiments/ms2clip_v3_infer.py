"""Self-contained inference and architecture module for MS2-CLIP v3-Large (Wave-2B).

Dual-head Transformer spectrum encoder (8 layers, d=512, 8 heads) + Residual MLP molecule encoder:
  1. Contrastive L2-normalized 512-d embedding (`spec_emb`, `mol_emb`)
  2. Auxiliary 4285-d fingerprint/descriptor prediction head (`fp_logits`) trained with BCE + SmoothL1
Designed to be completely standalone for offline Kaggle inference without modifying `mslab/*.py`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ADDUCT_VOCAB_V3: tuple[str, ...] = (
    "<UNK>", "[M+H]+", "[M-H]-", "[M+Na]+", "[M+CH2O2-H]-", "[M+NH4]+",
    "[M-H2O+H]+", "[M+H-H2O]+", "[M+K]+", "[M+Cl]-", "[M-H2O-H]-",
    "[2M+H]+", "[2M-H]-", "[2M+Na]+", "[M+FA-H]-", "[M+HCOO]-",
)
ADDUCT_TO_ID_V3: dict[str, int] = {a: i for i, a in enumerate(ADDUCT_VOCAB_V3)}

INSTR_VOCAB_V3: tuple[str, ...] = ("<UNK>", "timstof", "orbitrap", "qtof")
INSTR_TO_ID_V3: dict[str, int] = {k: i for i, k in enumerate(INSTR_VOCAB_V3)}

MS2CLIP_V3_CFG: dict[str, Any] = {
    "d_model": 512,
    "n_layers": 8,
    "n_heads": 8,
    "d_ff": 2048,
    "d_emb": 512,
    "dropout": 0.10,
    "max_peaks": 64,
    "mol_dim": 4285,
    "fp_bin_dim": 4263,
    "desc_dim": 22,
    "n_adducts": 16,
    "n_instrs": 8,
    "n_modes": 3,
}


def clean_peaks_v3(mz: Any, it: Any, prec: float, max_peaks: int = 64) -> np.ndarray | None:
    """Filter valid fragments (10 < mz <= prec + 2), normalize, keep top-K by intensity, sort by m/z."""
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


def encode_peak_tensor_v3(
    peaks_list: list[np.ndarray],
    precs: np.ndarray,
    max_peaks: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode peaks into 6 channels: [mz/1000, nl/1000, sqrt(it), log1p(100*it)/ln101, mz/prec, rank_norm]."""
    b = len(peaks_list)
    feats = np.zeros((b, max_peaks, 6), dtype=np.float32)
    pad_mask = np.ones((b, max_peaks), dtype=bool)
    log_denom = math.log(101.0)
    for i, (pk, pr) in enumerate(zip(peaks_list, precs)):
        if len(pk) == 0:
            continue
        if len(pk) > max_peaks:
            top = np.argsort(-pk[:, 1])[:max_peaks]
            top = top[np.argsort(pk[top, 0])]
            pk = pk[top]
        n = len(pk)
        mz = pk[:, 0]
        it = np.clip(pk[:, 1], 0.0, 1.0)
        pr_safe = max(float(pr), 1.0)
        nl = np.maximum(0.0, pr_safe - mz)
        feats[i, :n, 0] = mz / 1000.0
        feats[i, :n, 1] = nl / 1000.0
        feats[i, :n, 2] = np.sqrt(it)
        feats[i, :n, 3] = np.log1p(100.0 * it) / log_denom
        feats[i, :n, 4] = mz / pr_safe
        if n > 1:
            ranks = np.argsort(np.argsort(-it)).astype(np.float32) / float(n - 1)
        else:
            ranks = np.zeros(1, dtype=np.float32)
        feats[i, :n, 5] = ranks
        pad_mask[i, :n] = False
    return torch.from_numpy(feats), torch.from_numpy(pad_mask)


class MS2ClipV3LargeNet(nn.Module):
    """8-layer Dual-Head Contrastive + Fingerprint Spectrum-Molecule Architecture."""

    def __init__(self, cfg: dict[str, Any] | None = None):
        super().__init__()
        c = dict(MS2CLIP_V3_CFG)
        if cfg:
            c.update(cfg)
        self.cfg = c
        d_model = int(c["d_model"])
        d_emb = int(c["d_emb"])
        mol_dim = int(c["mol_dim"])
        drop = float(c["dropout"])

        self.peak_proj = nn.Sequential(
            nn.Linear(6, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.adduct_emb = nn.Embedding(int(c["n_adducts"]), 64)
        self.instr_emb = nn.Embedding(int(c["n_instrs"]), 32)
        self.mode_emb = nn.Embedding(int(c["n_modes"]), 32)
        prec_freqs = 2.0 * math.pi * torch.exp(torch.linspace(math.log(0.5), math.log(32.0), 8))
        self.register_buffer("prec_freqs", prec_freqs)
        self.prec_mlp = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 64))
        self.ce_mlp = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, 32))
        self.cond_proj = nn.Sequential(
            nn.Linear(64 + 32 + 32 + 64 + 32, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=int(c["n_heads"]),
            dim_feedforward=int(c["d_ff"]),
            dropout=drop,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spec_enc = nn.TransformerEncoder(enc_layer, num_layers=int(c["n_layers"]))

        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.spec_proj = nn.Linear(d_model, d_emb)
        self.fp_head = nn.Linear(d_model, mol_dim)

        self.mol_in = nn.Sequential(
            nn.Linear(mol_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.mol_res = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.mol_out = nn.Sequential(
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Linear(1024, d_emb),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def encode_spectrum(
        self,
        pk_feats: torch.Tensor,
        pad_mask: torch.Tensor,
        add_id: torch.Tensor,
        mode_id: torch.Tensor,
        instr_id: torch.Tensor,
        ce: torch.Tensor,
        prec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = pk_feats.size(0)
        p_norm = (prec.unsqueeze(-1) / 1000.0) * self.prec_freqs
        prec_four = torch.cat([torch.sin(p_norm), torch.cos(p_norm)], dim=-1)
        cond_in = torch.cat([
            self.adduct_emb(add_id),
            self.instr_emb(instr_id),
            self.mode_emb(mode_id),
            self.prec_mlp(prec_four),
            self.ce_mlp(ce.unsqueeze(-1) / 100.0),
        ], dim=-1)
        cond_tok = self.cond_proj(cond_in).unsqueeze(1)
        peak_toks = self.peak_proj(pk_feats)
        seq = torch.cat([self.cls_tok.expand(b, -1, -1), cond_tok, peak_toks], dim=1)
        full_mask = torch.cat(
            [torch.zeros((b, 2), dtype=torch.bool, device=pad_mask.device), pad_mask],
            dim=1,
        )
        h = self.spec_enc(seq, src_key_padding_mask=full_mask)
        h_cls = h[:, 0]
        valid = (~pad_mask).unsqueeze(-1).to(h.dtype)
        h_peaks = (h[:, 2:] * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        fused = self.fusion_mlp(torch.cat([h_cls, h_peaks], dim=-1))
        spec_emb = F.normalize(self.spec_proj(fused), dim=-1)
        fp_logits = self.fp_head(fused)
        return spec_emb, fp_logits

    def encode_mol(self, mol_vecs: torch.Tensor) -> torch.Tensor:
        h = self.mol_in(mol_vecs)
        h = h + self.mol_res(h)
        return F.normalize(self.mol_out(h), dim=-1)

    @torch.no_grad()
    def score_candidates(
        self,
        spec_emb: torch.Tensor,
        fp_logits: torch.Tensor,
        mol_vecs: torch.Tensor,
        mol_emb: torch.Tensor | None = None,
        fp_alpha: float = 0.20,
    ) -> torch.Tensor:
        """Compute `[B_spec, N_cand]` similarity combining contrastive cosine + predicted FP cosine."""
        if mol_emb is None:
            mol_emb = self.encode_mol(mol_vecs)
        cos_sim = spec_emb.float() @ mol_emb.float().T
        if fp_alpha == 0.0:
            return cos_sim
        fb = int(self.cfg.get("fp_bin_dim", 4263))
        pred_fp = F.normalize(torch.sigmoid(fp_logits[:, :fb].float()), dim=-1)
        cand_fp = F.normalize((mol_vecs[:, :fb] > 0).float(), dim=-1)
        fp_sim = pred_fp @ cand_fp.T
        return (cos_sim + float(fp_alpha) * fp_sim).float()


def load_ms2clip_v3_checkpoint(ckpt_path: str, device: torch.device | str = "cpu"):
    """Load fp16/fp32 saved MS2ClipV3LargeNet checkpoint for inference."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = raw.get("cfg", MS2CLIP_V3_CFG)
    model = MS2ClipV3LargeNet(cfg)
    model.load_state_dict(raw["state_dict"], strict=True)
    model = model.to(device).eval()
    return model, raw
