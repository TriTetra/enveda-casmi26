"""Layer 2: Lego Stage protocol, Registry, and Fail-Closed PipelineRunner."""
from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from mslab.config import RuntimeEnv
from mslab.metric import fast_metric_identity, metric_identity
from mslab.types import CandidateEntry, PipelineState


@dataclass
class StageTelemetry:
    stage: str
    status: str  # "ok" | "skipped_guard" | "rolled_back"
    elapsed_s: float
    changed_lists: int = 0
    rank1_swaps: int = 0
    total_candidates: int = 0
    detail: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class Stage(Protocol):
    """Every Lego block implements this clean interface."""
    name: str
    protect_rank1: bool
    session_guard_s: float | None

    def run(self, state: PipelineState, env: RuntimeEnv) -> dict[str, Any] | None:
        ...


STAGE_REGISTRY: dict[str, Callable[..., Stage]] = {}


def register_stage(name: str):
    def _decorator(cls_or_fn: Callable[..., Stage]) -> Callable[..., Stage]:
        STAGE_REGISTRY[name] = cls_or_fn
        return cls_or_fn
    return _decorator


def canonicalize_and_dedup_state(state: PipelineState, top_k: int = 25, fast: bool = False) -> int:
    """Enforce zero duplicate metric identities across every molecule's candidate list."""
    key_fn = fast_metric_identity if fast else metric_identity
    dropped = 0
    for mid in state.molecule_ids:
        raw = state.candidates.get(mid, [])
        clean: list[CandidateEntry] = []
        seen: set[tuple] = set()
        for entry in raw:
            ident = key_fn(entry.smiles)
            if ident is None:
                dropped += 1
                continue
            if ident in seen:
                dropped += 1
                continue
            seen.add(ident)
            if not entry.ik14:
                entry.ik14 = ident[0]
            clean.append(entry)
            if len(clean) >= top_k:
                break
        state.candidates[mid] = clean
    return dropped


class PipelineRunner:
    """Executes an ordered sequence of Lego Stages with invariants, Rank-1 shields, and atomic rollback."""

    def __init__(
        self,
        stages: list[Stage],
        top_k: int = 25,
        fail_closed: bool = True,
        library_shield_tau: float = 0.90,
    ) -> None:
        self.stages = list(stages)
        self.top_k = top_k
        self.fail_closed = fail_closed
        self.library_shield_tau = library_shield_tau
        self.telemetry: list[StageTelemetry] = []

    def run(self, state: PipelineState, env: RuntimeEnv, checkpoint_dir: Path | None = None) -> PipelineState:
        t_pipeline = time.time()
        canonicalize_and_dedup_state(state, top_k=self.top_k, fast=(self.top_k > 25))
        if checkpoint_dir is not None:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

        for idx, stage in enumerate(self.stages, start=1):
            elapsed_total = time.time() - t_pipeline
            if stage.session_guard_s is not None and elapsed_total > stage.session_guard_s:
                self.telemetry.append(
                    StageTelemetry(stage=stage.name, status="skipped_guard", elapsed_s=0.0)
                )
                continue

            snap = state.snapshot_lists()
            t0 = time.time()
            try:
                detail = stage.run(state, env) or {}
                is_last = idx == len(self.stages)
                canonicalize_and_dedup_state(state, top_k=self.top_k, fast=(not is_last or self.top_k > 25))

                # Enforce Rank-1 protection when requested by stage or high-confidence library shield
                for mid in state.molecule_ids:
                    old_lst = snap.get(mid, [])
                    new_lst = state.candidates.get(mid, [])
                    if not new_lst and old_lst:
                        state.candidates[mid] = [c.copy() for c in old_lst]
                        continue
                    lib_max = float(state.query_meta.get(mid, {}).get("library_max", 0.0))
                    must_lock_r1 = stage.protect_rank1 or (lib_max >= self.library_shield_tau)
                    if must_lock_r1 and old_lst and new_lst:
                        old_r1_id = metric_identity(old_lst[0].smiles)
                        new_r1_id = metric_identity(new_lst[0].smiles)
                        if old_r1_id is not None and new_r1_id != old_r1_id:
                            rest = [c for c in new_lst if metric_identity(c.smiles) != old_r1_id]
                            state.candidates[mid] = ([old_lst[0].copy()] + rest)[: self.top_k]

                changed, r1_swaps, total_cands = 0, 0, 0
                for mid in state.molecule_ids:
                    before_smis = [c.smiles for c in snap.get(mid, [])]
                    after_smis = [c.smiles for c in state.candidates.get(mid, [])]
                    total_cands += len(after_smis)
                    if after_smis != before_smis:
                        changed += 1
                        if before_smis and after_smis and metric_identity(after_smis[0]) != metric_identity(before_smis[0]):
                            r1_swaps += 1

                tel = StageTelemetry(
                    stage=stage.name,
                    status="ok",
                    elapsed_s=round(time.time() - t0, 3),
                    changed_lists=changed,
                    rank1_swaps=r1_swaps,
                    total_candidates=total_cands,
                    detail=detail,
                )
                self.telemetry.append(tel)
                if checkpoint_dir is not None:
                    state.to_submission_df(top_k=self.top_k).to_csv(
                        checkpoint_dir / f"sub_{idx:02d}_{stage.name}.csv", index=False
                    )
            except Exception as exc:
                state.restore_lists(snap)
                err_msg = f"{type(exc).__name__}: {exc}"
                self.telemetry.append(
                    StageTelemetry(
                        stage=stage.name,
                        status="rolled_back",
                        elapsed_s=round(time.time() - t0, 3),
                        error=err_msg,
                    )
                )
                if not self.fail_closed:
                    raise
                traceback.print_exc()

        if checkpoint_dir is not None:
            manifest = [t.__dict__ for t in self.telemetry]
            (checkpoint_dir / "run_manifest.json").write_text(
                json.dumps(manifest, indent=2, default=str), encoding="utf-8"
            )
        return state
