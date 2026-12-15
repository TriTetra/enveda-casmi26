"""Layer 1/3 helper: Full 1-step & 2-step natural-product biotransformation site generator.

Supports 20+ additions (OH, Me, OMe, Hex, Pen, dHex, GlcA, C-Hex, Ac, Mal, Coum, Caff, Fer, Gall,
Prenyl, SO3), corresponding removals, bond saturation/hydration (+H2, -H2, +H2O, -H2O, carbonyl,
chain CH2), and positional isomer shifts (MOVABLE groups: +X/-X).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog("rdApp.*")

MAX_PRODUCTS_PER_STEP = 250
_TWO_H = 2.0 * 1.00782503223


@dataclass(frozen=True)
class AddEdit:
    name: str
    frag: str
    site: str


@dataclass(frozen=True)
class RemoveEdit:
    name: str
    smarts: str


_HEXOSE = "C1OC(CO)C(O)C(O)C1O"
_PENTOSE = "C1OCC(O)C(O)C1O"
_DEOXYHEX = "C1OC(C)C(O)C(O)C1O"
_GLCA = "C1OC(C(=O)O)C(O)C(O)C1O"
_OH_SITE = "[OX2H1]"
_NH_SITE = "[NX3;!H0]"

ADD_EDITS: tuple[AddEdit, ...] = (
    AddEdit("+OH", "O", "[#6;!H0;!$([#6]=O);!$([#6]O)]"),
    AddEdit("+Me(O)", "C", _OH_SITE),
    AddEdit("+Me(N)", "C", _NH_SITE),
    AddEdit("+Me(c)", "C", "[c;H1]"),
    AddEdit("+OMe", "OC", "[c;H1]"),
    AddEdit("+Me(C)", "C", "[CX4;!H0]"),
    AddEdit("+Hex", _HEXOSE, _OH_SITE),
    AddEdit("+Pen", _PENTOSE, _OH_SITE),
    AddEdit("+dHex", _DEOXYHEX, _OH_SITE),
    AddEdit("+GlcA", _GLCA, _OH_SITE),
    AddEdit("+C-Hex", _HEXOSE, "[c;H1]"),
    AddEdit("+Ac", "C(C)=O", _OH_SITE),
    AddEdit("+Mal", "C(=O)CC(=O)O", _OH_SITE),
    AddEdit("+Coum", "C(=O)C=Cc1ccc(O)cc1", _OH_SITE),
    AddEdit("+Caff", "C(=O)C=Cc1ccc(O)c(O)c1", _OH_SITE),
    AddEdit("+Fer", "C(=O)C=Cc1ccc(O)c(OC)c1", _OH_SITE),
    AddEdit("+Gall", "C(=O)c1cc(O)c(O)c(O)c1", _OH_SITE),
    AddEdit("+Prenyl", "CC=C(C)C", "[c;H1]"),
    AddEdit("+O-Prenyl", "CC=C(C)C", _OH_SITE),
    AddEdit("+SO3", "S(=O)(=O)O", _OH_SITE),
)

REMOVE_EDITS: tuple[RemoveEdit, ...] = (
    RemoveEdit("-OH", "[#6][OX2H1]"),
    RemoveEdit("-Me(O)", "[OX2][CH3]"),
    RemoveEdit("-Me(N)", "[NX3][CH3]"),
    RemoveEdit("-Me(c)", "c[CH3]"),
    RemoveEdit("-OMe", "[#6][OX2][CH3]"),
    RemoveEdit("-Me(C)", "[CX4][CH3]"),
    RemoveEdit("-Hex", "[OX2,c]-[CH1;R1]1O[CH1;R1]([CH2][OH])[CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]"),
    RemoveEdit("-Pen", "[OX2]-[CH1;R1]1O[CH2;R1][CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]"),
    RemoveEdit("-dHex", "[OX2]-[CH1;R1]1O[CH1;R1]([CH3])[CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]"),
    RemoveEdit("-GlcA", "[OX2]-[CH1;R1]1O[CH1;R1](C(=O)[OH])[CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]"),
    RemoveEdit("-Ac", "[OX2][CX3](=O)[CH3]"),
    RemoveEdit("-Mal", "[OX2][CX3](=O)[CH2][CX3](=O)[OH]"),
    RemoveEdit("-Coum", "[OX2][CX3](=O)C=Cc1ccc([OH])cc1"),
    RemoveEdit("-Caff", "[OX2][CX3](=O)C=Cc1ccc([OH])c([OH])c1"),
    RemoveEdit("-Fer", "[OX2][CX3](=O)C=Cc1ccc([OH])c(O[CH3])c1"),
    RemoveEdit("-Gall", "[OX2][CX3](=O)c1cc([OH])c([OH])c([OH])c1"),
    RemoveEdit("-Prenyl", "[c,O][CH2][CH]=C([CH3])[CH3]"),
    RemoveEdit("-SO3", "[OX2]S(=O)(=O)[OH]"),
)

ADD_BY_NAME = {e.name: e for e in ADD_EDITS}
SITE_PATTERNS = {e.name: Chem.MolFromSmarts(e.site) for e in ADD_EDITS}
FRAG_MOLS = {e.name: Chem.MolFromSmiles(e.frag) for e in ADD_EDITS}
REMOVE_PATTERNS = {e.name: Chem.MolFromSmarts(e.smarts) for e in REMOVE_EDITS}
BOND_EDITS = frozenset(("+H2", "-H2", "+H2O", "-H2O"))
SPECIAL_EDITS = frozenset(("+H2(CO)", "-H2(CO)", "+CH2(ch)", "-CH2(ch)"))
MOVABLE = frozenset({
    "OH", "Me(O)", "Me(c)", "Me(C)", "OMe", "Hex", "Pen", "dHex", "GlcA",
    "Ac", "Mal", "Coum", "Caff", "Fer", "Gall", "Prenyl", "SO3",
})

EDIT_MASS: dict[str, float] = {e.name: float(ExactMolWt(FRAG_MOLS[e.name])) - _TWO_H for e in ADD_EDITS}
for _re in REMOVE_EDITS:
    EDIT_MASS[_re.name] = -EDIT_MASS["+" + _re.name[1:]]
EDIT_MASS.update({
    "+H2": 2.015650064, "-H2": -2.015650064,
    "+H2O": 18.010564684, "-H2O": -18.010564684,
    "+H2(CO)": 2.015650064, "-H2(CO)": -2.015650064,
    "+CH2(ch)": 14.015650064, "-CH2(ch)": -14.015650064,
})
ALL_EDITS: tuple[str, ...] = tuple(EDIT_MASS.keys())


def _finish(rw: Chem.RWMol) -> str | None:
    try:
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        smi = Chem.MolToSmiles(m, canonical=True)
        return smi if "." not in smi else None
    except Exception:
        return None


def _apply_add(mol: Chem.Mol, edit: AddEdit) -> set[str]:
    out: set[str] = set()
    frag = FRAG_MOLS[edit.name]
    for (a,) in mol.GetSubstructMatches(SITE_PATTERNS[edit.name], uniquify=True, maxMatches=150):
        combo = Chem.RWMol(Chem.CombineMols(mol, frag))
        anchor = combo.GetAtomWithIdx(a)
        anchor.SetNoImplicit(False)
        if anchor.GetNumExplicitHs() > 0:
            anchor.SetNumExplicitHs(anchor.GetNumExplicitHs() - 1)
        combo.AddBond(a, mol.GetNumAtoms(), Chem.BondType.SINGLE)
        smi = _finish(combo)
        if smi:
            out.add(smi)
    return out


def _apply_remove(mol: Chem.Mol, name: str) -> set[str]:
    out: set[str] = set()
    for match in mol.GetSubstructMatches(REMOVE_PATTERNS[name], uniquify=True, maxMatches=150):
        rw = Chem.RWMol(mol)
        anchor = rw.GetAtomWithIdx(match[0])
        if anchor.GetIsAromatic() and anchor.GetSymbol() == "N":
            anchor.SetNumExplicitHs(anchor.GetNumExplicitHs() + 1)
        for idx in sorted(match[1:], reverse=True):
            rw.RemoveAtom(idx)
        smi = _finish(rw)
        if smi:
            out.add(smi)
    return out


def _apply_bond(mol: Chem.Mol, name: str) -> set[str]:
    out: set[str] = set()
    for b in mol.GetBonds():
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if b.GetIsAromatic() or a1.GetSymbol() != "C" or a2.GetSymbol() != "C":
            continue
        bt = b.GetBondType()
        if name == "+H2" and bt == Chem.BondType.DOUBLE:
            rw = Chem.RWMol(mol)
            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
        elif name == "-H2" and bt == Chem.BondType.SINGLE and a1.GetTotalNumHs() and a2.GetTotalNumHs():
            rw = Chem.RWMol(mol)
            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
        elif name == "+H2O" and bt == Chem.BondType.DOUBLE:
            rw = Chem.RWMol(mol)
            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
            o = rw.AddAtom(Chem.Atom(8))
            rw.AddBond(a1.GetIdx(), o, Chem.BondType.SINGLE)
        elif name == "-H2O" and bt == Chem.BondType.SINGLE and a2.GetTotalNumHs():
            oh = [n for n in a1.GetNeighbors() if n.GetSymbol() == "O" and n.GetTotalNumHs() == 1]
            if not oh:
                continue
            rw = Chem.RWMol(mol)
            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
            rw.RemoveAtom(oh[0].GetIdx())
        else:
            continue
        for a in rw.GetAtoms():
            a.SetNoImplicit(False)
            if not a.GetIsAromatic():
                a.SetNumExplicitHs(0)
        smi = _finish(rw)
        if smi:
            out.add(smi)
    return out


def _apply_special(mol: Chem.Mol, name: str) -> set[str]:
    out: set[str] = set()
    if name in ("+H2(CO)", "-H2(CO)"):
        for b in mol.GetBonds():
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if a1.GetSymbol() == "O":
                a1, a2 = a2, a1
            if a1.GetSymbol() != "C" or a2.GetSymbol() != "O" or b.GetIsAromatic():
                continue
            if (
                name == "+H2(CO)"
                and b.GetBondType() == Chem.BondType.DOUBLE
                and a2.GetDegree() == 1
                and not any(n.GetSymbol() in "ON" and n.GetIdx() != a2.GetIdx() for n in a1.GetNeighbors())
            ):
                rw = Chem.RWMol(mol)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
            elif (
                name == "-H2(CO)"
                and b.GetBondType() == Chem.BondType.SINGLE
                and a2.GetTotalNumHs() == 1
                and a2.GetDegree() == 1
                and a1.GetTotalNumHs() >= 1
                and not a1.GetIsAromatic()
            ):
                rw = Chem.RWMol(mol)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
            else:
                continue
            for a in (rw.GetAtomWithIdx(a1.GetIdx()), rw.GetAtomWithIdx(a2.GetIdx())):
                a.SetNoImplicit(False)
                a.SetNumExplicitHs(0)
            smi = _finish(rw)
            if smi:
                out.add(smi)
    elif name == "+CH2(ch)":
        for b in mol.GetBonds():
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if (
                b.GetBondType() != Chem.BondType.SINGLE
                or b.IsInRing()
                or a1.GetSymbol() != "C"
                or a2.GetSymbol() != "C"
                or a1.GetIsAromatic()
                or a2.GetIsAromatic()
            ):
                continue
            rw = Chem.RWMol(mol)
            rw.RemoveBond(a1.GetIdx(), a2.GetIdx())
            c = rw.AddAtom(Chem.Atom(6))
            rw.AddBond(a1.GetIdx(), c, Chem.BondType.SINGLE)
            rw.AddBond(c, a2.GetIdx(), Chem.BondType.SINGLE)
            smi = _finish(rw)
            if smi:
                out.add(smi)
    elif name == "-CH2(ch)":
        for a in mol.GetAtoms():
            if a.GetSymbol() != "C" or a.IsInRing() or a.GetDegree() != 2 or a.GetTotalNumHs() != 2:
                continue
            n1, n2 = [n.GetIdx() for n in a.GetNeighbors()]
            if any(mol.GetAtomWithIdx(n).GetSymbol() != "C" for n in (n1, n2)):
                continue
            rw = Chem.RWMol(mol)
            rw.AddBond(n1, n2, Chem.BondType.SINGLE)
            rw.RemoveAtom(a.GetIdx())
            smi = _finish(rw)
            if smi:
                out.add(smi)
    return out


@lru_cache(maxsize=50_000)
def apply_edit(smi: str, name: str) -> tuple[str, ...]:
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None:
        return ()
    if name in ADD_BY_NAME:
        res = _apply_add(mol, ADD_BY_NAME[name])
    elif name in REMOVE_PATTERNS:
        res = _apply_remove(mol, name)
    elif name in SPECIAL_EDITS:
        res = _apply_special(mol, name)
    else:
        res = _apply_bond(mol, name)
    out = sorted(res)
    if len(out) > MAX_PRODUCTS_PER_STEP:
        out = out[:MAX_PRODUCTS_PER_STEP]
    return tuple(out)


def matching_edit_paths(delta_mz: float, tol_da: float, max_steps: int = 1) -> list[tuple[str, ...]]:
    """Return edit paths whose summed mass shift equals `delta_mz` within `tol_da`."""
    paths: list[tuple[str, ...]] = []
    for k in range(1, max_steps + 1):
        for combo in itertools.combinations_with_replacement(ALL_EDITS, k):
            if abs(sum(EDIT_MASS[c] for c in combo) - delta_mz) <= tol_da:
                names = {c[1:] for c in combo}
                inv = [n for n in names if "+" + n in combo and "-" + n in combo]
                if inv and not (k == 2 and inv[0] in MOVABLE):
                    continue
                paths.append(combo)
    return paths


def generate_analogs_for_delta(
    smi: str,
    delta_mz: float,
    tol_da: float = 0.008,
    max_steps: int = 1,
    max_products: int = 64,
) -> list[str]:
    """Generate unique SMILES products by applying matching edit paths to `smi`."""
    cur_all: list[str] = []
    seen: set[str] = set()
    for path in matching_edit_paths(delta_mz, tol_da, max_steps=max_steps):
        cur = {smi}
        for step_name in path:
            nxt: set[str] = set()
            for s in cur:
                nxt.update(apply_edit(s, step_name))
            cur = nxt
            if not cur:
                break
        for p in sorted(cur):
            if p not in seen:
                seen.add(p)
                cur_all.append(p)
                if len(cur_all) >= max_products:
                    return cur_all
    return cur_all


def unique_step_deltas(max_steps: int = 1) -> np.ndarray:
    vals = []
    for k in range(1, max_steps + 1):
        for combo in itertools.combinations_with_replacement(ALL_EDITS, k):
            vals.append(sum(EDIT_MASS[c] for c in combo))
    return np.unique(np.round(np.asarray(vals, dtype=np.float64), 5))
