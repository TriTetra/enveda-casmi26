"""mslab — Layered Lego Clean Architecture for Enveda CASMI 2026.

Layer rules (downward-only imports):
  0  config, types        Paths, runtime detection (LOCAL vs KAGGLE, IS_RERUN), core data structures
  1  chem, metric, spec   Exact masses, 29 adducts, official metric_identity (MRR@25), cosine/entropy/NLC math
  2  stage, registry      Stage protocol, fail-closed StageRunner, atomic rollback, manifest telemetry
  3  blocks/*             Plug-and-play retrieval, priors, neural/simulator fusion, meta-ranker blocks
  4  validation           Identity-disjoint Class-1 / Class-2 / Class-3 CV & scaffold bootstrap CI
  5  bundler, kaggle_ops  Compile modular Lego pipelines into offline Kaggle submission notebooks
  6  __main__             CLI entry point (`python -m mslab ...`)
"""
__version__ = "0.1.0"
