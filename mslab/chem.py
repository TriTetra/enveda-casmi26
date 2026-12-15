"""Layer 1: Exact monoisotopic masses, 29-adduct neutral mass conversions, H1N1 proxies, NIST guard."""
from __future__ import annotations

import math
import re
from functools import lru_cache
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

ATOM_MASSES: dict[str, float] = {
    "H": 1.00782503223,
    "C": 12.00000000000,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "F": 18.99840316273,
    "Na": 22.9897692820,
    "Si": 27.9769265350,
    "P": 30.97376199842,
    "S": 31.97207117440,
    "Cl": 34.9688526820,
    "K": 38.96370648640,
    "Br": 78.9183376000,
    "I": 126.904471900,
}

ELECTRON = 0.000548579909
PROTON = ATOM_MASSES["H"] - ELECTRON          # 1.00727645232
H2O = 2 * ATOM_MASSES["H"] + ATOM_MASSES["O"] # 18.01056468403
NH3 = ATOM_MASSES["N"] + 3 * ATOM_MASSES["H"] # 17.02654910112
NH4_PLUS = NH3 + PROTON                       # 18.03382555344
NA_PLUS = ATOM_MASSES["Na"] - ELECTRON        # 22.9892207021
K_PLUS = ATOM_MASSES["K"] - ELECTRON          # 38.9631579065
CL_MINUS = ATOM_MASSES["Cl"] + ELECTRON       # 34.9694012619
HCOOH = ATOM_MASSES["C"] + 2 * ATOM_MASSES["H"] + 2 * ATOM_MASSES["O"]  # 46.005479304
CH3COOH = 2 * ATOM_MASSES["C"] + 4 * ATOM_MASSES["H"] + 2 * ATOM_MASSES["O"]  # 60.021129368

# Adduct -> (mult_M, charge_abs, shift_da):  precursor_mz = (mult_M * M + shift_da) / charge_abs
ADDUCT_RULES: dict[str, tuple[int, int, float]] = {
    "[M+H]+": (1, 1, +PROTON),
    "[M+Na]+": (1, 1, +NA_PLUS),
    "[M+K]+": (1, 1, +K_PLUS),
    "[M+NH4]+": (1, 1, +NH4_PLUS),
    "[M-H2O+H]+": (1, 1, +PROTON - H2O),
    "[M+H-H2O]+": (1, 1, +PROTON - H2O),
    "[M-2H2O+H]+": (1, 1, +PROTON - 2 * H2O),
    "[2M+H]+": (2, 1, +PROTON),
    "[2M+Na]+": (2, 1, +NA_PLUS),
    "[2M+NH4]+": (2, 1, +NH4_PLUS),
    "[M+2H]2+": (1, 2, +2 * PROTON),
    "[M]+": (1, 1, -ELECTRON),
    "[M-H]-": (1, 1, -PROTON),
    "[M+Cl]-": (1, 1, +CL_MINUS),
    "[M+CH2O2-H]-": (1, 1, +HCOOH - PROTON),
    "[M+FA-H]-": (1, 1, +HCOOH - PROTON),
    "[M+HCOO]-": (1, 1, +HCOOH - PROTON),
    "[M+C2H4O2-H]-": (1, 1, +CH3COOH - PROTON),
    "[M+Hac-H]-": (1, 1, +CH3COOH - PROTON),
    "[M-H2O-H]-": (1, 1, -PROTON - H2O),
    "[2M-H]-": (2, 1, -PROTON),
    "[M-2H]2-": (1, 2, -2 * PROTON),
    "[2M+Na-2H]-": (2, 1, +NA_PLUS - 2 * PROTON),
    "[2M+CH2O2-H]-": (2, 1, +HCOOH - PROTON),
    "[M-H2O]+": (1, 1, -H2O - ELECTRON),
    "[M-CH3]-": (1, 1, -(ATOM_MASSES["C"] + 3 * ATOM_MASSES["H"]) + ELECTRON),
    "[M-2H]-": (1, 1, -2 * PROTON - ELECTRON),
}


def neutral_mass_scalar(precursor_mz: float, adduct: str) -> float | None:
    """Convert observed (precursor_mz, adduct) to neutral monoisotopic mass M."""
    if not math.isfinite(precursor_mz) or precursor_mz <= 0:
        return None
    rule = ADDUCT_RULES.get(str(adduct).strip())
    if rule is None:
        return None
    mult, z, shift = rule
    m = (precursor_mz * z - shift) / mult
    return m if m > 0 else None


def neutral_mass_series(precursor_mz: pd.Series, adduct: pd.Series) -> pd.Series:
    return pd.Series(
        [neutral_mass_scalar(float(p), str(a)) for p, a in zip(precursor_mz, adduct)],
        index=precursor_mz.index,
        dtype="float64",
    )


@lru_cache(maxsize=200_000)
def formula_mass(formula: str) -> float | None:
    if not formula:
        return None
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if not parts or "".join(a + b for a, b in parts) != formula:
        return None
    if any(a not in ATOM_MASSES for a, _ in parts):
        return None
    return sum(ATOM_MASSES[a] * int(b or 1) for a, b in parts)


@lru_cache(maxsize=200_000)
def smiles_exact_mass_and_formula(smiles: str) -> tuple[float | None, str]:
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return None, ""
    return float(Descriptors.ExactMolWt(mol)), rdMolDescriptors.CalcMolFormula(mol)


def ppm_error(candidate_mass: float, query_neutral_mass: float) -> float:
    """Signed ppm difference: (candidate_mass - query_neutral_mass) / query_neutral_mass * 1e6."""
    return (candidate_mass - query_neutral_mass) / query_neutral_mass * 1e6


def h1n1_proxy_spectrum(
    mzs: np.ndarray,
    intensities: np.ndarray,
    precursor_mz: float,
    adduct: str,
    ionization_mode: str,
    cut_da: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Relabel [M+NH4]+ or [M-H2O+H]+ positive spectrum as an [M+H]+ proxy for GLACIER."""
    if str(ionization_mode).lower() != "positive" or not math.isfinite(precursor_mz):
        return None
    ad = str(adduct).strip()
    if ad == "[M+NH4]+":
        m_neutral = precursor_mz - NH4_PLUS
        cut = m_neutral + PROTON - cut_da
    elif ad in ("[M-H2O+H]+", "[M+H-H2O]+"):
        m_neutral = precursor_mz + H2O - PROTON
        cut = precursor_mz - cut_da
    else:
        return None
    mzs = np.asarray(mzs, dtype=np.float64)
    intensities = np.asarray(intensities, dtype=np.float64)
    keep = (mzs < cut) & (intensities > 0)
    if not np.any(keep):
        return None
    return mzs[keep], intensities[keep], float(m_neutral + PROTON)


def filter_nist_clean(df: pd.DataFrame, lib_cols: tuple[str, ...] = ("ingest_lib", "source_library", "library")) -> pd.DataFrame:
    """Enforce competition rule compliance: drop any row whose library column mentions NIST."""
    mask = np.ones(len(df), dtype=bool)
    for col in lib_cols:
        if col in df.columns:
            mask &= ~df[col].astype(str).str.lower().str.contains("nist", na=False).to_numpy()
    return df.loc[mask].reset_index(drop=True)
