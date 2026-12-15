"""Automated Architectural Cross-Check Tests for `mslab` Lego Clean Architecture."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from mslab import analog, blocks, meta_ranker, neural_timstof, nlc  # noqa: F401 - ensure all stages register
from mslab.bundler import PACKAGE_MODULES_ORDER
from mslab.stage import STAGE_REGISTRY

# Strict downward-only layer map
LAYER_OF: dict[str, int] = {
    "__init__": 0,
    "config": 0,
    "types": 0,
    "chem": 1,
    "metric": 1,
    "spectrum": 1,
    "analog_gen": 1,
    "stage": 2,
    "blocks": 3,
    "nlc": 3,
    "analog": 3,
    "meta_ranker": 3,
    "neural_timstof": 3,
    "validation": 4,
    "bundler": 5,
    "__main__": 6,
}


def test_strict_downward_layer_dependencies():
    """Verify zero circular imports and zero upward layer dependencies via AST."""
    pkg_dir = Path(__file__).resolve().parent.parent / "mslab"
    for py_file in sorted(pkg_dir.glob("*.py")):
        mod_name = py_file.stem
        assert mod_name in LAYER_OF, f"Unregistered module layer: {mod_name}"
        my_layer = LAYER_OF[mod_name]
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                targets = [node.module]
            for tgt in targets:
                if tgt.startswith("mslab."):
                    sub = tgt.split(".")[1]
                    assert sub in LAYER_OF, f"Unknown mslab import {tgt} in {mod_name}"
                    assert LAYER_OF[sub] < my_layer, (
                        f"Layer violation: {mod_name} (L{my_layer}) imports {sub} (L{LAYER_OF[sub]})"
                    )


def test_stage_registry_completeness_and_protocol():
    expected = {
        "leader_safe_wrrf",
        "timstof_mass_prior",
        "formula_consensus",
        "isomer_simulator_fusion",
        "tail_restore",
        "neutral_loss_consistency",
        "hybrid_library_pool_analog_retriever",
        "meta_ranker",
        "timstof_ms2clip",
    }
    assert expected <= set(STAGE_REGISTRY.keys())
    for name in expected:
        cls = STAGE_REGISTRY[name]
        # Every block class exposes the required Stage attributes
        fields = getattr(cls, "__dataclass_fields__", {})
        for req in ("name", "protect_rank1", "session_guard_s"):
            assert req in fields, f"{name} missing field {req}"
        assert callable(getattr(cls, "run", None)), f"{name} missing run()"


def test_e001_bundle_integrity_and_size():
    root = Path(__file__).resolve().parent.parent
    nb_path = root / "build" / "e001_mslab_0520" / "casmi26-e001-mslab-0520.ipynb"
    meta_path = nb_path.with_name("kernel-metadata.json")
    assert nb_path.is_file() and meta_path.is_file()
    # Kaggle notebook size limit safety (< 1.05 MB)
    assert nb_path.stat().st_size < 1_050_000

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["enable_internet"] is False and meta["enable_gpu"] is True
    assert len(meta["dataset_sources"]) == 16
    assert meta["kernel_sources"] == ["popwenman/casmi26-scorer-train-v80"]

    # Cell 1 must hold exact SHA-256 hashes matching current mslab/ files on disk
    mat_src = "".join(nb["cells"][1]["source"])
    ns = {}
    exec(mat_src.split("for rel")[0], ns)
    files_dict = ns["FILES"]
    pkg_dir = root / "mslab"
    for mod in PACKAGE_MODULES_ORDER:
        rel = f"mslab/{mod}"
        assert rel in files_dict, f"Missing {rel} in e001 bundle"
        sha16, content = files_dict[rel]
        disk_content = (pkg_dir / mod).read_text(encoding="utf-8")
        assert content == disk_content, f"Stale bundled code for {rel} — rebuild e001!"
        assert hashlib.sha256(disk_content.encode("utf-8")).hexdigest()[:16] == sha16


def test_e001_audit_cell_logic_on_synthetic_submission(tmp_path: Path):
    """Execute the exact e001 AUDIT_CELL_CODE logic against a local temp workspace."""
    import pandas as pd
    from experiments.build_e001_0520_mslab import AUDIT_CELL_CODE

    work = tmp_path / "work"
    data = tmp_path / "data"
    work.mkdir()
    data.mkdir()

    # Sample submission with 2 molecules
    sample_df = pd.DataFrame([("m1", "CCO"), ("m2", "CCO")], columns=["molecule_id", "smiles"])
    sample_df.to_csv(data / "sample_submission.csv", index=False)

    # Submission containing a stereo duplicate on m1 and an invalid SMILES on m2
    sub_df = pd.DataFrame(
        [
            ("m1", "C[C@H](O)C(=O)O;C[C@@H](O)C(=O)O;c1ccccc1"),
            ("m2", "INVALID_SMILES;CCN;CCO"),
        ],
        columns=["molecule_id", "smiles"],
    )
    sub_df.to_csv(work / "submission.csv", index=False)

    # Patch detect_runtime in audit namespace to point at tmp_path
    from mslab.config import RuntimeEnv

    fake_env = RuntimeEnv(
        is_kaggle=False,
        is_rerun=False,
        root_dir=tmp_path,
        data_dir=data,
        input_dir=data,
        work_dir=work,
    )
    patched = AUDIT_CELL_CODE.replace(
        "from mslab.config import detect_runtime as _ms_detect",
        "",
    ).replace("_ms_env = _ms_detect()", "")
    ns = {"_ms_env": fake_env}
    exec(patched, ns)

    cleaned = pd.read_csv(work / "submission.csv", dtype=str)
    assert cleaned.loc[0, "smiles"] == "C[C@H](O)C(=O)O;c1ccccc1"
    assert cleaned.loc[1, "smiles"] == "CCN;CCO"
    audit = json.loads((work / "mslab_audit.json").read_text(encoding="utf-8"))
    assert audit["dups_removed_by_official_identity"] == 1
    assert audit["invalid_smiles_removed"] == 1

