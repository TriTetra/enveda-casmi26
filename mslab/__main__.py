"""Layer 6: CLI entry point (`python -m mslab ...`)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd

from mslab.bundler import bundle_kaggle_kernel
from mslab.config import COMPETITION_SLUG, detect_runtime
from mslab.metric import metric_identity


def cmd_info(_args: argparse.Namespace) -> None:
    env = detect_runtime()
    info = {
        "is_kaggle": env.is_kaggle,
        "is_rerun": env.is_rerun,
        "data_dir": str(env.data_dir),
        "train_exists": env.train_parquet.is_file(),
        "test_exists": env.test_parquet.is_file(),
        "kaggle_token_loaded": bool(__import__("os").environ.get("KAGGLE_API_TOKEN")),
    }
    print(json.dumps(info, indent=2))


def cmd_validate_sub(args: argparse.Namespace) -> None:
    env = detect_runtime()
    sub = pd.read_csv(args.submission, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ["molecule_id", "smiles"], f"Bad columns: {list(sub.columns)}"
    if env.sample_submission.is_file():
        sample = pd.read_csv(env.sample_submission, dtype=str)
        assert sub["molecule_id"].tolist() == sample["molecule_id"].tolist(), "molecule_id order mismatch!"

    dup_identities, invalid_smiles, lengths = 0, 0, []
    for mid, raw in zip(sub["molecule_id"], sub["smiles"]):
        smis = [s.strip() for s in raw.split(";") if s.strip()]
        assert 1 <= len(smis) <= 25, f"{mid}: invalid length {len(smis)}"
        lengths.append(len(smis))
        seen = set()
        for s in smis:
            ident = metric_identity(s)
            if ident is None:
                invalid_smiles += 1
            elif ident in seen:
                dup_identities += 1
            else:
                seen.add(ident)
    report = {
        "rows": len(sub),
        "median_candidates": float(pd.Series(lengths).median()),
        "invalid_smiles": invalid_smiles,
        "duplicate_metric_identities": dup_identities,
        "status": "PASS" if (invalid_smiles == 0 and dup_identities == 0) else "WARN_WASTED_SLOTS",
    }
    print(json.dumps(report, indent=2))
    if args.strict and report["status"] != "PASS":
        sys.exit(1)


def cmd_leaderboard(_args: argparse.Namespace) -> None:
    detect_runtime()
    kaggle_exe = Path(sys.executable).with_name("kaggle.exe")
    cmd = [str(kaggle_exe) if kaggle_exe.is_file() else "kaggle", "competitions", "leaderboard", COMPETITION_SLUG, "-s"]
    r = subprocess.run(cmd, text=True, capture_output=True)
    print("\n".join(r.stdout.splitlines()[:25]))


def cmd_bundle(args: argparse.Namespace) -> None:
    nb_path = bundle_kaggle_kernel(
        entry_script=Path(args.script),
        out_dir=Path(args.out_dir),
        kernel_id=args.kernel_id,
        title=args.title,
        dataset_sources=args.datasets,
        kernel_sources=args.kernels,
    )
    print(f"Bundled Kaggle kernel -> {nb_path}")


def main() -> None:
    p = argparse.ArgumentParser(prog="mslab", description="Enveda CASMI 2026 Lego Lab CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Check runtime environment and paths").set_defaults(func=cmd_info)

    vp = sub.add_parser("validate-sub", help="Audit submission CSV for duplicate metric identities & format")
    vp.add_argument("submission")
    vp.add_argument("--strict", action="store_true")
    vp.set_defaults(func=cmd_validate_sub)

    sub.add_parser("leaderboard", help="Show top Kaggle leaderboard rows").set_defaults(func=cmd_leaderboard)

    bp = sub.add_parser("bundle", help="Compile entry script + mslab into a clean Kaggle notebook")
    bp.add_argument("script")
    bp.add_argument("-o", "--out-dir", default="build/kernel")
    bp.add_argument("--kernel-id", required=True, help="username/kernel-slug")
    bp.add_argument("--title", required=True)
    bp.add_argument("--datasets", nargs="*", default=[])
    bp.add_argument("--kernels", nargs="*", default=[])
    bp.set_defaults(func=cmd_bundle)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
