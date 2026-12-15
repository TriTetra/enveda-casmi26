"""Layer 0: Environment, paths, .env loading, and Kaggle hidden-rerun detection."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

COMPETITION_SLUG = "enveda-CASMI26-molecule-id-mass-spectra"
VISIBLE_TEST_MD5 = "654e030e4173780e945252b4a5adf70b"


def load_dotenv_file(env_path: Path | None = None) -> dict[str, str]:
    """Load key=value pairs from .env into os.environ without overwriting set vars."""
    path = env_path or (Path(__file__).resolve().parent.parent / ".env")
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip("'\"")
        if k and v:
            loaded[k] = v
            os.environ.setdefault(k, v)
    return loaded


@dataclass(frozen=True)
class RuntimeEnv:
    is_kaggle: bool
    is_rerun: bool
    root_dir: Path
    data_dir: Path
    input_dir: Path
    work_dir: Path

    @property
    def train_parquet(self) -> Path:
        return self.data_dir / "train.parquet"

    @property
    def test_parquet(self) -> Path:
        return self.data_dir / "test.parquet"

    @property
    def sample_submission(self) -> Path:
        return self.data_dir / "sample_submission.csv"


def compute_test_signature(test_parquet: Path) -> str:
    """MD5 of sorted spectrum_ids — detects Kaggle's hidden test swap."""
    import pyarrow.parquet as pq

    ids = pq.read_table(test_parquet, columns=["spectrum_id"]).column("spectrum_id").to_pylist()
    joined = ",".join(sorted(str(x) for x in ids))
    return hashlib.md5(joined.encode("utf-8")).hexdigest()


def detect_runtime(root: Path | None = None) -> RuntimeEnv:
    """Auto-detect local workstation vs Kaggle commit vs Kaggle hidden scoring rerun."""
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        candidates = (
            kaggle_input / f"competitions/{COMPETITION_SLUG}",
            kaggle_input / COMPETITION_SLUG,
            kaggle_input / COMPETITION_SLUG.lower(),
        )
        comp_dir = next(
            (p for p in candidates if (p / "test.parquet").is_file()),
            candidates[0],
        )
        sig = compute_test_signature(comp_dir / "test.parquet") if (comp_dir / "test.parquet").is_file() else ""
        is_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or (bool(sig) and sig != VISIBLE_TEST_MD5)
        work = Path("/kaggle/working")
        return RuntimeEnv(
            is_kaggle=True,
            is_rerun=is_rerun,
            root_dir=work,
            data_dir=comp_dir,
            input_dir=kaggle_input,
            work_dir=work,
        )

    repo_root = (root or Path(__file__).resolve().parent.parent).resolve()
    load_dotenv_file(repo_root / ".env")
    work = repo_root / "runs" / "latest"
    return RuntimeEnv(
        is_kaggle=False,
        is_rerun=False,
        root_dir=repo_root,
        data_dir=repo_root / "data",
        input_dir=repo_root / "data" / "external",
        work_dir=work,
    )
