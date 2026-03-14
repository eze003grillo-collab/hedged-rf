"""
Basic Usage Example — hedged-rf
================================

This script demonstrates a complete HRF workflow on synthetic data.
It mirrors the logic used in Beck & Wolf (2025) for inflation forecasting,
but uses simulated AR(1) data so it can run without external data sources.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from hedged_rf import fit_hrf, extract_tree_predictions, predict_hrf


# ---------------------------------------------------------------------------
# 1. Simulate an AR(1) time series
# ---------------------------------------------------------------------------

rng = np.random.default_rng(42)
T_total = 500
phi = 0.7          # AR coefficient
sigma_eps = 0.3    # noise std

y = np.zeros(T_total)
for t in range(1, T_total):
    y[t] = phi * y[t - 1] + rng.normal(0, sigma_eps)

# Build lag features (lags 1–6)
n_lags = 6
X = np.column_stack([y[i: T_total - n_lags + i] for i in range(n_lags)])
y_target = y[n_lags:]

# Train / test split
train_end = 400
X_train, X_test = X[:train_end], X[train_end:]
y_train, y_test = y_target[:train_end], y_target[train_end:]

# ---------------------------------------------------------------------------
# 2. Train standard Random Forest
# ---------------------------------------------------------------------------

rf = RandomForestRegressor(
    n_estimators=500,
    max_features=1 / 3,   # recommended by Medeiros et al. (2021)
    random_state=42,
)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
print(f"Standard RF  — RMSE: {rmse_rf:.4f}")

# ---------------------------------------------------------------------------
# 3. Fit HRF weights on training residuals
# ---------------------------------------------------------------------------

R = extract_tree_predictions(rf, X_train, y_train)
print(f"\nResidual matrix shape: {R.shape}  (T_train × n_trees)")

w = fit_hrf(
    R,
    lambda_param=0.15,
    H=6,
    kappa=2.0,
    verbose=True,
)

# ---------------------------------------------------------------------------
# 4. Generate HRF forecasts
# ---------------------------------------------------------------------------

y_pred_hrf = predict_hrf(rf, X_test, w)

rmse_hrf = np.sqrt(mean_squared_error(y_test, y_pred_hrf))
print(f"\nHedged RF    — RMSE: {rmse_hrf:.4f}")
print(f"Improvement  — {100 * (1 - rmse_hrf / rmse_rf):.2f}%")

# ---------------------------------------------------------------------------
# 5. Inspect the weight distribution
# ---------------------------------------------------------------------------

n_negative = (w < 0).sum()
print(f"\nWeight statistics:")
print(f"  Sum of weights : {w.sum():.6f}  (should be 1.0)")
print(f"  L1 norm        : {np.abs(w).sum():.4f}  (should be ≤ 2.0)")
print(f"  Negative weights: {n_negative} / {len(w)}  ({100*n_negative/len(w):.1f}%)")
print(f"  Min weight     : {w.min():.4f}")
print(f"  Max weight     : {w.max():.4f}")

# ---------------------------------------------------------------------------
# 6. Plot: weight distribution and forecast comparison
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

# Weight distribution
axes[0].hist(w, bins=40, color="steelblue", edgecolor="white", linewidth=0.5)
axes[0].axvline(0, color="red", linestyle="--", linewidth=1.2, label="w = 0")
axes[0].axvline(1 / len(w), color="orange", linestyle="--",
                linewidth=1.2, label=f"Equal weight ({1/len(w):.4f})")
axes[0].set_xlabel("Tree weight", fontsize=12)
axes[0].set_ylabel("Frequency", fontsize=12)
axes[0].set_title("HRF Tree-Weight Distribution", fontsize=13)
axes[0].legend()

# Forecast comparison
t_axis = np.arange(len(y_test))
axes[1].plot(t_axis, y_test, color="black", linewidth=1.2, label="Actual", zorder=3)
axes[1].plot(t_axis, y_pred_rf, color="steelblue", linewidth=1,
             alpha=0.8, label=f"RF  (RMSE={rmse_rf:.4f})")
axes[1].plot(t_axis, y_pred_hrf, color="tomato", linewidth=1,
             alpha=0.9, linestyle="--", label=f"HRF (RMSE={rmse_hrf:.4f})")
axes[1].set_xlabel("Out-of-sample period", fontsize=12)
axes[1].set_ylabel("y", fontsize=12)
axes[1].set_title("Forecast Comparison: RF vs HRF", fontsize=13)
axes[1].legend()

plt.tight_layout()
plt.savefig("hrf_example.png", dpi=150)
plt.show()
print("\nFigure saved to hrf_example.png")
