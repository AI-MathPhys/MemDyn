# Changelog

All notable changes to **`memdyn`** are documented in this file.
This project follows [Semantic Versioning](https://semver.org/).

## [1.0.1] - 2026-12-05

- Added published Zenodo archive DOI badge (`10.5281/zenodo.24874726`), citation DOI, and companion processed dataset archive links to `README.md`, `CITATION.cff`, and `pyproject.toml` (no code or API changes from `1.0.0`).

## [1.0.0] - 2026-12-05

First stable SemVer release freezing the public `memdyn` API.

### Added
- **Pickle-free model persistence** (`.save(path)` / `.load(path)`) for `MemDynModel`, `MemDynOrtho`, and `ClosedLoopMemDyn` using `.npz` archives with embedded UTF-8 JSON metadata (`allow_pickle=False`).
- **Trajectory scoring** (`.score(..., metric="r2" | "mse" | "rmse", skip_initial=True)`) and informative `__repr__()` summaries across all three high-level estimators.
- **Unbatched 2D input support** in `MemDynOrtho.predict`, `MemDynOrtho.predict_observed`, and `MemDynOrtho.attribute`, matching `MemDynModel`.
- **Guarded optional imports** in `memdyn.datasets` and `memdyn.cross_domain_datasets` so importing them without `pip install "memdyn[experiments]"` raises a clear, actionable `ImportError`.
- **Verified upstream dataset licenses** in `DATA_LICENSES.md` and `experiments/fetch_data.py` (Crossref & upstream repository audit).

### Changed
- **Canonical `memdyn_*` public naming:** Renamed all 13 legacy `memgrn_*` dataclass fields in `memdyn.theory` (`ClosedLoopIdentifiabilityAuditResult`, `IsoExpressionAuditResult`, `OrthogonalCofactorAuditResult`, `UnitDCGainAndSecondOrderAuditResult`, `OrthoOODGeneralizationAuditResult`, `SelectiveSSMCrossTalkAuditResult`) to `memdyn_*`, retaining deprecated `@property` aliases until `2.0.0`.
- **Clean top-level `memdyn.__all__`:** Removed duplicate `MemGRN*` symbols from `memdyn.__all__` while preserving deprecated PEP 562 module-level fallback aliases (`DeprecationWarning`) until `2.0.0`.
- Updated PyPI development classifier to `Development Status :: 5 - Production/Stable`.

## [0.1.0] - 2026-12-05

- Initial public release of `memdyn` on PyPI and `AI-MathPhys/MemDyn` on GitHub, accompanying *MemDyn: Learning Interacting Dynamical Systems with Source-Isolated Adaptive Memory*.
- Included core JAX RK4 engines, high-level `MemDynModel` / `ClosedLoopMemDyn` / `MemDynOrtho` estimators, gauge-invariant `compute_hysteresis_portrait`, `memdyn-info --check` CLI, full `experiments/` suite, SHA-256-verified dataset collector (`experiments/fetch_data.py`), 22 locked result archives, publication figures, LaTeX tables, and 40-page manuscript PDF.
