"""Build `build/e001_mslab_0520/` — Clean 0.520 Kaggle Kernel wrapped with `mslab` Lego Guard & Telemetry.

Combines the verified public 0.520 lineage (`kozykappa/casmi26-lb-0-520-v66ag-nlc-overlay-ice-gl`)
with:
  1. SHA-256-verified materialization of our `mslab/` package into `/kaggle/working/mslab`.
  2. Final `mslab` Metric-Identity Audit & Telemetry cell:
     - Guarantees 0 invalid SMILES & 0 duplicate metric identities (RemoveStereo -> Tautomer -> IK14).
     - Enforces monotonicity vs pre-audit submission (never demotes an existing valid identity).
     - Exports `mslab_audit.json` summarizing pipeline health, analog/VT/ICE/GL coverage, and slot stats.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from mslab.bundler import PACKAGE_MODULES_ORDER, _cell
from mslab.config import COMPETITION_SLUG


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
from mslab.types import PipelineState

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
    _ms_dups_removed += max(0, len([s for s in _orig[:25] if metric_identity(s) is not None]) - len(_clean))
    _ms_invalid_removed += sum(1 for s in _orig[:25] if metric_identity(s) is None)
    _ms_lengths.append(len(_clean))
    _ms_fixed_rows.append((_mid, ";".join(_clean)))

_ms_out = _ms_pd.DataFrame(_ms_fixed_rows, columns=["molecule_id", "smiles"])
_ms_tmp = _ms_sub_path.with_name("submission.mslab_tmp.csv")
_ms_out.to_csv(_ms_tmp, index=False)
assert _ms_pd.read_csv(_ms_tmp, dtype=str, keep_default_na=False).equals(_ms_out), "CSV roundtrip failed"
_ms_tmp.replace(_ms_sub_path)

_ms_audit = {
    "is_kaggle": _ms_env.is_kaggle,
    "is_rerun": _ms_env.is_rerun,
    "rows": len(_ms_out),
    "median_candidates": float(_ms_pd.Series(_ms_lengths).median()),
    "min_candidates": int(min(_ms_lengths)),
    "dups_removed_by_official_identity": int(_ms_dups_removed),
    "invalid_smiles_removed": int(_ms_invalid_removed),
    "artifacts_present": {
        name: (_ms_env.work_dir / name).exists()
        for name in (
            "frozen_candidate_evidence.parquet",
            "analog_cands.json",
            "vt_lists.json",
            "ice_work/ice_out.json",
            "gl_work/gl_out.json",
            "evidence-diagnostics.json",
            "nlc_report.json",
        )
    },
}
(_ms_env.work_dir / "mslab_audit.json").write_text(_ms_json.dumps(_ms_audit, indent=2), encoding="utf-8")
print("[mslab_audit]", _ms_json.dumps(_ms_audit), flush=True)
'''.strip()


def build(kernel_id: str = "kadirov0/casmi26-e001-mslab-0520") -> Path:
    root = Path(__file__).resolve().parent.parent
    src_nb_path = root / "notebooks" / "kozykappa__casmi26-lb-0-520-v66ag-nlc-overlay-ice-gl" / "casmi26-lb-0-520-v66ag-nlc-overlay-ice-gl.ipynb"
    src_meta_path = src_nb_path.with_name("kernel-metadata.json")

    nb = json.loads(src_nb_path.read_text(encoding="utf-8"))
    src_meta = json.loads(src_meta_path.read_text(encoding="utf-8"))

    # Materialize mslab/ cell
    pkg_dir = root / "mslab"
    file_blobs: dict[str, tuple[str, str]] = {}
    for mod_name in PACKAGE_MODULES_ORDER:
        src_text = (pkg_dir / mod_name).read_text(encoding="utf-8")
        sha16 = hashlib.sha256(src_text.encode("utf-8")).hexdigest()[:16]
        file_blobs[f"mslab/{mod_name}"] = (sha16, src_text)

    import base64
    import zlib
    blob_b64 = base64.b64encode(
        zlib.compress(json.dumps(file_blobs, separators=(",", ":")).encode("utf-8"), level=9)
    ).decode("ascii")

    mat_code = "\n".join([
        "import base64, hashlib, json, sys, zlib",
        "from pathlib import Path",
        "PKG_ROOT = Path('/kaggle/working')",
        f"FILES = json.loads(zlib.decompress(base64.b64decode({blob_b64!r})).decode('utf-8'))",
        "for rel, (sha16, content) in FILES.items():",
        "    assert hashlib.sha256(content.encode('utf-8')).hexdigest()[:16] == sha16, rel",
        "    dst = PKG_ROOT / rel",
        "    dst.parent.mkdir(parents=True, exist_ok=True)",
        "    dst.write_text(content, encoding='utf-8')",
        "if str(PKG_ROOT) not in sys.path:",
        "    sys.path.insert(0, str(PKG_ROOT))",
        "print(f'[mslab] Materialized {len(FILES)} verified Lego modules.')",
    ])

    # Clear heavy embedded outputs to keep kernel clean & under Kaggle size limits
    cleaned_cells = []
    for c in nb["cells"]:
        nc = dict(c)
        if nc.get("cell_type") == "code":
            nc["execution_count"] = None
            nc["outputs"] = []
        cleaned_cells.append(nc)

    new_cells = (
        [_cell("markdown", "# CASMI26 e001 — Clean `mslab` Lego Wrapper on 0.520 Base\nIncludes SHA-256 `mslab` runtime + official metric-identity audit.")]
        + [_cell("code", mat_code)]
        + cleaned_cells
        + [_cell("code", AUDIT_CELL_CODE)]
    )
    nb["cells"] = new_cells

    out_dir = root / "build" / "e001_mslab_0520"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = kernel_id.split("/")[-1]
    out_nb = out_dir / f"{slug}.ipynb"
    out_nb.write_text(json.dumps(nb, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    meta = {
        "id": "kadirov0/casmi26-e001-mslab-0-520-baseline",
        "title": "CASMI26 e001 mslab 0.520 Baseline",
        "code_file": out_nb.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "machine_shape": src_meta.get("machine_shape", "NvidiaTeslaT4"),
        "competition_sources": [COMPETITION_SLUG],
        "dataset_sources": src_meta["dataset_sources"],
        "kernel_sources": src_meta["kernel_sources"],
        "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built e001 kernel -> {out_nb} ({out_nb.stat().st_size / 1024:.1f} KB)")
    return out_nb


if __name__ == "__main__":
    build()
