"""Orthogonal Model 1B: `TimsCrossIso` — Joint Multi-Spectrum Pos+Neg Peak-to-Candidate Cross-Attention
+ Differential Same-Formula Isomer Set-Transformer (`tims_cross_iso_infer.py`).

100% self-contained PyTorch module shared by RTX 5090 training (`train_tims_cross_iso.py`)
and offline Kaggle T4 inference (never imports training loops).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mslab.neural_timstof import ADDUCT_TO_ID, ADDUCT_VOCAB, INSTR_TO_ID, INSTR_VOCAB


TIMSCROSS_CFG: dict[str, Any] = {
    "fp_dim": 4285,
    "d": 256,
    "n_heads": 8,
    "n_spec_layers": 3,
    "n_set_layers": 2,
    "q_abs": 3,
    "q_rel": 3,
    "max_specs": 4,
    "peaks_per_spec": 64,
    "drop": 0.12,
}


def select_diverse_spectra_recs(recs: Sequence[tuple], max_specs: int = 4) -> list[tuple]:
    """Select up to `max_specs` diverse spectra covering both polarities, distinct adducts, and CE spread."""
    if len(recs) <= max_specs:
        return list(recs)
    selected: list[tuple] = []
    used = set()

    # 1. Best quality negative & positive representatives first
    for want_mode in (1, 0):
        cands = [(rc[7], idx) for idx, rc in enumerate(recs) if rc[2] == want_mode and idx not in used]
        if cands:
            cands.sort(reverse=True)
            win = cands[0][1]
            selected.append(recs[win])
            used.add(win)
            if len(selected) >= max_specs:
                return selected

    # 2. Greedily add diverse (mode, adduct, ce_bin) by quality weight
    seen_sigs = {(r[2], r[1], round(float(r[4]) / 15.0)) for r in selected}
    rem = sorted([(rc[7], idx) for idx, rc in enumerate(recs) if idx not in used], reverse=True)
    for _, idx in rem:
        rc = recs[idx]
        sig = (rc[2], rc[1], round(float(rc[4]) / 15.0))
        if sig not in seen_sigs:
            selected.append(rc)
            used.add(idx)
            seen_sigs.add(sig)
            if len(selected) >= max_specs:
                return selected

    for _, idx in rem:
        if idx not in used:
            selected.append(recs[idx])
            if len(selected) >= max_specs:
                break
    return selected


def pack_multi_spec_batch(
    spec_lists: Sequence[Sequence[tuple]],
    max_specs: int = 4,
    peaks_per_spec: int = 64,
) -> dict[str, torch.Tensor]:
    """Pack a batch of B molecules, each with up to `max_specs` tuples:
    `(m_idx_or_0, ad_i, mode_i, in_i, ce_f, prec, pks(N,2), qw, ...)`.
    Returns padded tensors of shape `(B, L_max, ...)` where token 0 is always `[CLS]` (unpadded).
    """
    B = len(spec_lists)
    per_mol_peaks: list[list[tuple]] = []
    max_p = 1
    for recs in spec_lists:
        picked = select_diverse_spectra_recs(recs, max_specs=max_specs)
        tokens: list[tuple] = []
        for s_slot, rc in enumerate(picked):
            ad_i, mode_i, in_i, ce_f, prec, pks = int(rc[1]), int(rc[2]), int(rc[3]), float(rc[4]), float(rc[5]), rc[6]
            n_p = min(len(pks), peaks_per_spec)
            if n_p == 0:
                continue
            if len(pks) > peaks_per_spec:
                top_ix = np.argsort(-pks[:, 1])[:peaks_per_spec]
                top_ix.sort()
                sub = pks[top_ix]
            else:
                sub = pks
            mz = sub[:, 0].astype(np.float32)
            it = sub[:, 1].astype(np.float32)
            nl = np.maximum(0.0, prec - mz).astype(np.float32)
            rk_it = np.argsort(np.argsort(-it)).astype(np.float32) / max(len(it), 1)
            for j in range(len(mz)):
                tokens.append((
                    mz[j], nl[j], prec, it[j], float(rk_it[j]),
                    ad_i, mode_i, in_i, ce_f, s_slot,
                ))
        per_mol_peaks.append(tokens)
        if len(tokens) > max_p:
            max_p = len(tokens)

    L = 1 + max_p
    p_feats = np.zeros((B, L, 7), dtype=np.float32)
    p_mz = np.zeros((B, L), dtype=np.float32)
    p_nl = np.zeros((B, L), dtype=np.float32)
    p_it = np.zeros((B, L), dtype=np.float32)
    p_ad = np.zeros((B, L), dtype=np.int64)
    p_mo = np.zeros((B, L), dtype=np.int64)
    p_in = np.zeros((B, L), dtype=np.int64)
    p_ce = np.zeros((B, L), dtype=np.float32)
    p_sl = np.zeros((B, L), dtype=np.int64)
    pad = np.ones((B, L), dtype=bool)
    pad[:, 0] = False  # CLS token always valid
    p_it[:, 0] = 0.25

    for bi, toks in enumerate(per_mol_peaks):
        for j, (mz_v, nl_v, pr_v, it_v, rk_v, ad_i, mo_i, in_i, ce_v, sl_i) in enumerate(toks, start=1):
            p_feats[bi, j, 0] = mz_v / 1000.0
            p_feats[bi, j, 1] = mz_v / max(pr_v, 50.0)
            p_feats[bi, j, 2] = nl_v / 1000.0
            p_feats[bi, j, 3] = mz_v - np.round(mz_v)
            p_feats[bi, j, 4] = nl_v - np.round(nl_v)
            p_feats[bi, j, 5] = np.log1p(it_v * 100.0) / 4.62
            p_feats[bi, j, 6] = rk_v
            p_mz[bi, j] = mz_v
            p_nl[bi, j] = nl_v
            p_it[bi, j] = it_v
            p_ad[bi, j] = ad_i
            p_mo[bi, j] = mo_i
            p_in[bi, j] = in_i
            p_ce[bi, j] = ce_v / 100.0
            p_sl[bi, j] = sl_i
            pad[bi, j] = False

    return {
        "p_feats": torch.from_numpy(p_feats),
        "p_mz": torch.from_numpy(p_mz),
        "p_nl": torch.from_numpy(p_nl),
        "p_it": torch.from_numpy(p_it),
        "p_ad": torch.from_numpy(p_ad),
        "p_mo": torch.from_numpy(p_mo),
        "p_in": torch.from_numpy(p_in),
        "p_ce": torch.from_numpy(p_ce),
        "p_sl": torch.from_numpy(p_sl),
        "s_pad": torch.from_numpy(pad),
    }


class _SinEmb(nn.Module):
    def __init__(self, dim: int = 96, lo: float = -2.3, hi: float = 3.3):
        super().__init__()
        freqs = 2.0 * math.pi / torch.pow(10.0, torch.linspace(lo, hi, dim // 2))
        self.register_buffer("inv", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x.unsqueeze(-1) * self.inv
        return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)


class _SwiGLUBlock(nn.Module):
    def __init__(self, d: int, heads: int, drop: float = 0.12):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        hdim = ((int(d * 8 / 3) + 31) // 32) * 32
        self.w12 = nn.Linear(d, 2 * hdim)
        self.w3 = nn.Linear(hdim, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(B, N, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        mask = torch.zeros((B, 1, 1, N), device=x.device, dtype=q.dtype)
        mask = mask.masked_fill(pad_mask[:, None, None, :], -1e4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, N, D)))
        u, g = self.w12(self.n2(x)).chunk(2, dim=-1)
        return x + self.drop(self.w3(F.silu(u) * g))


class TimsCrossIsoNet(nn.Module):
    """Joint Multi-Spectrum Peak <-> Differential Isomer Query Cross-Attention + Set Transformer."""

    def __init__(
        self,
        fp_dim: int = 4285,
        d: int = 256,
        n_heads: int = 8,
        n_spec_layers: int = 3,
        n_set_layers: int = 2,
        q_abs: int = 3,
        q_rel: int = 3,
        max_specs: int = 4,
        peaks_per_spec: int = 64,
        drop: float = 0.12,
    ):
        super().__init__()
        self.d = d
        self.heads = n_heads
        self.dh = d // n_heads
        self.q_abs = q_abs
        self.q_rel = q_rel
        self.q_tot = q_abs + q_rel

        self.mz_sin = _SinEmb(96, lo=-2.3, hi=3.3)
        self.nl_sin = _SinEmb(96, lo=-2.3, hi=3.3)
        self.ad_emb = nn.Embedding(len(ADDUCT_VOCAB), 48)
        self.mo_emb = nn.Embedding(2, 16)
        self.in_emb = nn.Embedding(len(INSTR_VOCAB), 16)
        self.sl_emb = nn.Embedding(max_specs, 16)
        self.ce_proj = nn.Linear(1, 16)

        self.peak_proj = nn.Sequential(
            nn.Linear(7 + 96 + 96 + 48 + 16 + 16 + 16 + 16, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.spec_blocks = nn.ModuleList([_SwiGLUBlock(d, n_heads, drop=drop) for _ in range(n_spec_layers)])
        self.spec_norm = nn.LayerNorm(d)

        # Differential candidate tokenization
        self.fp_abs = nn.Sequential(
            nn.Linear(fp_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(512, q_abs * d),
        )
        self.fp_rel = nn.Sequential(
            nn.Linear(fp_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(384, q_rel * d),
        )
        self.slot_emb = nn.Parameter(torch.randn(1, 1, self.q_tot, d) * 0.02)
        self.cand_norm = nn.LayerNorm(d)

        # Bidirectional Peak <-> Candidate Cross-Attention
        self.s_qkv = nn.Linear(d, 3 * d)
        self.c_qkv = nn.Linear(d, 3 * d)
        self.p2c_out = nn.Linear(d, d)
        self.c2p_out = nn.Linear(d, d)

        self.p2c_mlp = nn.Sequential(nn.Linear(4 * d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
        self.p2c_gate = nn.Linear(d, 1)
        self.c2p_mlp = nn.Sequential(nn.Linear(4 * d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
        self.c2p_gate = nn.Linear(d, 1)

        self.ind_fuse = nn.Sequential(
            nn.Linear(7 * d + 5, 2 * d),
            nn.LayerNorm(2 * d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(2 * d, d),
            nn.LayerNorm(d),
        )
        self.ind_head = nn.Linear(d, 1)

        # Permutation-Equivariant Isomer Set-Transformer
        self.set_in = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.set_blocks = nn.ModuleList([_SwiGLUBlock(d, n_heads, drop=drop) for _ in range(n_set_layers)])
        self.set_norm = nn.LayerNorm(d)
        self.set_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

    def encode_spec_tokens(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = batch["p_feats"].size(0)
        cond = torch.cat([
            self.ad_emb(batch["p_ad"]),
            self.mo_emb(batch["p_mo"]),
            self.in_emb(batch["p_in"]),
            self.sl_emb(batch["p_sl"]),
            torch.tanh(self.ce_proj(batch["p_ce"].unsqueeze(-1))),
        ], dim=-1)
        pin = torch.cat([batch["p_feats"], self.mz_sin(batch["p_mz"]), self.nl_sin(batch["p_nl"]), cond], dim=-1)
        peak_toks = self.peak_proj(pin[:, 1:, :])
        toks = torch.cat([self.cls_tok.expand(B, -1, -1), peak_toks], dim=1)
        s_pad = batch["s_pad"]
        for blk in self.spec_blocks:
            toks = blk(toks, s_pad)
        return self.spec_norm(toks), s_pad, batch["p_it"]

    def score_slate(
        self,
        s_tok: torch.Tensor,
        s_pad: torch.Tensor,
        s_it: torch.Tensor,
        fp_c: torch.Tensor,
        cand_pad: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score a candidate slate `(B, K, fp_dim)` against encoded spectrum tokens `(B, L, d)`."""
        B, K, _ = fp_c.shape
        Ls = s_tok.shape[1]
        Q = self.q_tot
        BK = B * K
        H, Dh = self.heads, self.dh

        if cand_pad is not None and bool(cand_pad.any()):
            cm = (~cand_pad).unsqueeze(-1).to(fp_c.dtype)
            fp_mean = (fp_c * cm).sum(dim=1, keepdim=True) / cm.sum(dim=1, keepdim=True).clamp(min=1.0)
        else:
            fp_mean = fp_c.mean(dim=1, keepdim=True)
        fp_delta = fp_c - fp_mean

        c_abs = self.fp_abs(fp_c).view(B, K, self.q_abs, self.d)
        c_rel = self.fp_rel(fp_delta).view(B, K, self.q_rel, self.d)
        c_tok = self.cand_norm(torch.cat([c_abs, c_rel], dim=2) + self.slot_emb).reshape(BK, Q, self.d)

        qs, ks, vs = self.s_qkv(s_tok).view(B, Ls, 3, H, Dh).permute(2, 0, 3, 1, 4)
        qc, kc, vc = self.c_qkv(c_tok).view(BK, Q, 3, H, Dh).permute(2, 0, 3, 1, 4)

        qs_bk = qs.unsqueeze(1).expand(B, K, H, Ls, Dh).reshape(BK, H, Ls, Dh)
        ks_bk = ks.unsqueeze(1).expand(B, K, H, Ls, Dh).reshape(BK, H, Ls, Dh)
        vs_bk = vs.unsqueeze(1).expand(B, K, H, Ls, Dh).reshape(BK, H, Ls, Dh)
        s_tok_bk = s_tok.unsqueeze(1).expand(B, K, Ls, self.d).reshape(BK, Ls, self.d)
        s_pad_bk = s_pad.unsqueeze(1).expand(B, K, Ls).reshape(BK, Ls)
        s_it_bk = s_it.unsqueeze(1).expand(B, K, Ls).reshape(BK, Ls)

        s_bias = torch.zeros(BK, 1, 1, Ls, device=s_tok.device, dtype=qs.dtype).masked_fill(s_pad_bk[:, None, None, :], -1e4)

        # Peak -> Candidate
        c_p = F.scaled_dot_product_attention(qs_bk, kc, vc)
        c_p = self.p2c_out(c_p.transpose(1, 2).reshape(BK, Ls, self.d))
        p_int = self.p2c_mlp(torch.cat([s_tok_bk, c_p, s_tok_bk * c_p, (s_tok_bk - c_p).abs()], dim=-1))
        e_p = self.p2c_gate(p_int).squeeze(-1)

        p_valid = (~s_pad_bk).to(s_tok.dtype)
        it_w = s_it_bk * p_valid
        it_w = it_w / it_w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        p2c_it = (p_int * it_w.unsqueeze(-1)).sum(dim=1)
        p_att_w = torch.softmax(e_p.masked_fill(s_pad_bk, -1e4), dim=1)
        p2c_att = (p_int * p_att_w.unsqueeze(-1)).sum(dim=1)
        ep_it_mean = (e_p * it_w).sum(dim=1, keepdim=True)
        ep_max = e_p.masked_fill(s_pad_bk, -1e4).max(dim=1, keepdim=True).values.clamp(min=-20.0, max=20.0)

        # Candidate -> Peak
        c_q = F.scaled_dot_product_attention(qc, ks_bk, vs_bk, attn_mask=s_bias)
        c_q = self.c2p_out(c_q.transpose(1, 2).reshape(BK, Q, self.d))
        q_int = self.c2p_mlp(torch.cat([c_tok, c_q, c_tok * c_q, (c_tok - c_q).abs()], dim=-1))
        e_q = self.c2p_gate(q_int).squeeze(-1)

        c2p_abs = q_int[:, : self.q_abs].mean(dim=1)
        c2p_rel = q_int[:, self.q_abs :].mean(dim=1)
        q_att_w = torch.softmax(e_q, dim=1)
        c2p_att = (q_int * q_att_w.unsqueeze(-1)).sum(dim=1)
        eq_abs = e_q[:, : self.q_abs].mean(dim=1, keepdim=True)
        eq_rel = e_q[:, self.q_abs :].mean(dim=1, keepdim=True)
        eq_max = e_q.max(dim=1, keepdim=True).values.clamp(min=-20.0, max=20.0)

        s_cls = s_tok_bk[:, 0]
        c_pool = c_tok[:, : self.q_abs].mean(dim=1)
        ind_feat = torch.cat([
            p2c_it, p2c_att, c2p_abs, c2p_rel, c2p_att,
            s_cls * c_pool, (s_cls - c_pool).abs(),
            ep_it_mean, ep_max, eq_abs, eq_rel, eq_max,
        ], dim=-1)
        h_ind = self.ind_fuse(ind_feat).view(B, K, self.d)
        sc_ind = self.ind_head(h_ind).squeeze(-1)

        if cand_pad is not None and bool(cand_pad.any()):
            cm_h = (~cand_pad).unsqueeze(-1).to(h_ind.dtype)
            h_mean = (h_ind * cm_h).sum(dim=1, keepdim=True) / cm_h.sum(dim=1, keepdim=True).clamp(min=1.0)
            cp_arg = cand_pad
        else:
            h_mean = h_ind.mean(dim=1, keepdim=True)
            cp_arg = torch.zeros((B, K), device=h_ind.device, dtype=torch.bool)

        z = self.set_in(torch.cat([h_ind, h_ind - h_mean], dim=-1))
        for blk in self.set_blocks:
            z = blk(z, cp_arg)
        sc_set = self.set_head(self.set_norm(z)).squeeze(-1)
        if cand_pad is not None and bool(cand_pad.any()):
            sc_set = sc_set.masked_fill(cand_pad, -1e4)
            sc_ind = sc_ind.masked_fill(cand_pad, -1e4)
        return sc_set, sc_ind
