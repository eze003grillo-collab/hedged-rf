# Changelog

All notable changes to `hedged-rf` are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [1.0.0] — 2026-01-01

### Added
- Initial public release.
- `fit_hrf`: main entry point implementing the full HRF pipeline.
- `extract_tree_predictions`: helper to build the (T × N) residual matrix from a fitted scikit-learn `RandomForestRegressor`.
- `estimate_mu_ewma` / `estimate_mu_complete`: EWMA + shrinkage mean estimation.
- `estimate_sigma_ewma` / `estimate_sigma_complete`: EWMA + shrinkage covariance estimation.
- `create_cvc_target`: Constant Variance-Covariance shrinkage target.
- `solve_hrf_optimization`: convex solver (CVXPY / OSQP) for the gross-exposure-constrained weight problem.
- Numba-accelerated parallel HAC variance estimation for large forests.
- Full test suite (`pytest`).
- GitHub Actions CI/CD workflow (test matrix + automated PyPI publish on version tags).
- Example script `examples/basic_usage.py`.
