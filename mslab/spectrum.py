"""Layer 1: Spectral math — consensus spectrum, cosine, modified cosine (analog shift), entropy similarity."""
from __future__ import annotations

import math
from typing import Sequence
import numpy as np


def build_consensus_spectrum(
    scans: Sequence[tuple[float, Sequence[float], Sequence[float]]],
    bin_da: float = 0.01,
    topk: int = 60,
    precursor_cut_da: float = 1.5,
    min_peaks: int = 3,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Aggregate multiple scans of (precursor_mz, mzs, intensities) into a unit-norm sqrt-weighted spectrum."""
    if not scans:
        return None
    prec = float(np.median([float(s[0]) for s in scans]))
    acc: dict[int, float] = {}
    for _, mzs_raw, ints_raw in scans:
        mz = np.asarray(mzs_raw, dtype=np.float64)
        it = np.asarray(ints_raw, dtype=np.float64)
        ok = (mz > 0.0) & (mz < prec - precursor_cut_da) & (it > 0.0)
        if not np.any(ok):
            continue
        mz, it = mz[ok], np.sqrt(it[ok] / it[ok].max())
        bins = np.round(mz / bin_da).astype(np.int64)
        for b, v in zip(bins, it):
            acc[int(b)] = acc.get(int(b), 0.0) + float(v)
    if len(acc) < min_peaks:
        return None
    b_arr = np.array(sorted(acc), dtype=np.int64)
    v_arr = np.array([acc[int(b)] for b in b_arr], dtype=np.float64)
    if len(v_arr) > topk:
        keep = np.sort(np.argsort(-v_arr)[:topk])
        b_arr, v_arr = b_arr[keep], v_arr[keep]
    norm = float(np.linalg.norm(v_arr))
    if norm <= 0.0:
        return None
    return prec, b_arr.astype(np.float64) * bin_da, v_arr / norm


def modified_cosine(
    spec_a: tuple[float, np.ndarray, np.ndarray],
    spec_b: tuple[float, np.ndarray, np.ndarray],
    tol_da: float = 0.02,
) -> tuple[float, int]:
    """Greedy 1-to-1 peak matching allowing direct match (delta=0) OR precursor mass shift (pa - pb)."""
    pa, ma, wa = spec_a
    pb, mb, wb = spec_b
    shift = pa - pb
    shifts = (0.0, shift) if abs(shift) > tol_da else (0.0,)
    pairs: list[tuple[float, int, int]] = []
    for d in shifts:
        lo = np.searchsorted(mb, ma - d - tol_da, side="left")
        hi = np.searchsorted(mb, ma - d + tol_da, side="right")
        for i in np.flatnonzero(hi > lo):
            for j in range(int(lo[i]), int(hi[i])):
                pairs.append((float(wa[i] * wb[j]), int(i), int(j)))
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    used_a: set[int] = set()
    used_b: set[int] = set()
    score, matched = 0.0, 0
    for prod, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        score += prod
        matched += 1
    return min(1.0, score), matched


def prep_entropy_peaks(
    mzs: np.ndarray,
    intensities: np.ndarray,
    floor: float = 0.001,
    topk: int = 128,
    apply_weight: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize spectrum to a probability distribution with optional dynamic entropy weighting (Li et al. 2021)."""
    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(intensities, dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    if not np.any(ok):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    mz, it = mz[ok], it[ok]
    it = it / it.max()
    keep = it >= floor
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if len(mz) > topk:
        idx = np.argsort(-it)[:topk]
        mz, it = mz[idx], it[idx]
    order = np.argsort(mz)
    mz, p = mz[order], it[order]
    p = p / p.sum()
    if apply_weight and len(p) > 1:
        s = float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))
        if s < 3.0:
            w = 0.25 + s * 0.25
            p = np.power(p, w)
            p = p / p.sum()
    return mz, p


def spectral_entropy_similarity(
    mz_a: np.ndarray,
    p_a: np.ndarray,
    mz_b: np.ndarray,
    p_b: np.ndarray,
    tol_da: float = 0.02,
) -> float:
    """Unweighted/weighted MS/MS spectral entropy similarity in [0, 1] used by ICEBERG & GLACIER."""
    if len(mz_a) == 0 or len(mz_b) == 0:
        return 0.0
    ln2 = math.log(2.0)

    def _xlogx(x: float) -> float:
        return x * math.log(x) if x > 0.0 else 0.0

    # Greedy nearest match within tol_da
    lo = np.searchsorted(mz_b, mz_a - tol_da, side="left")
    hi = np.searchsorted(mz_b, mz_a + tol_da, side="right")
    pairs: list[tuple[float, int, int]] = []
    for i in np.flatnonzero(hi > lo):
        for j in range(int(lo[i]), int(hi[i])):
            pairs.append((abs(float(mz_a[i] - mz_b[j])), int(i), int(j)))
    pairs.sort()
    used_a: set[int] = set()
    used_b: set[int] = set()
    sim_sum = 0.0
    for _, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pa, pb = float(p_a[i]), float(p_b[j])
        sim_sum += _xlogx(pa + pb) - _xlogx(pa) - _xlogx(pb)
    return float(np.clip(sim_sum / (2.0 * ln2), 0.0, 1.0))
