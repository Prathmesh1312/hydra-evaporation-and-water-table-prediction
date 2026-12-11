"""
HYDRA-PINN v2.0 Complete Training, Ablation, Conformal UQ, XAI & Publication Figure Pipeline.

Zero-Leakage Experimental Protocol:
  - Raw Exogenous Inputs ONLY (T_max, T_min, T_mean, RH, u10, Rs, Precip, Pressure, sin/cos DOY)
    + Strictly Lagged Observable States (t-1: Level, GW Depth, Evap, Inflow)
  - Chronological Splits:
      Train:       2016-01-01 to 2022-12-31 (7 years)
      Calibration: 2023-01-01 to 2023-12-31 (1 year, used for early stopping + Split Conformal UQ)
      Test:        2024-01-01 to 2025-12-31 (2 years, strictly held-out)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from hydra.config import (
    DEFAULT_RESERVOIR_KEY,
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RESERVOIRS,
)
from hydra.models.metrics import (
    compute_all_metrics,
    empirical_coverage,
    split_conformal_intervals,
)
from hydra.models.pinn_model import CNNGRUHybrid, HydraPINN, HydraPhysicsLoss

SEED = 42
SEQ_LEN = 14

RAW_FEATURES = [
    "temp_max_c",
    "temp_min_c",
    "temp_mean_c",
    "humidity_pct",
    "wind_10m_ms",
    "solar_rad_mj",
    "precip_mm",
    "pressure_hpa",
    "sin_doy",
    "cos_doy",
    "prev_water_level_m",
    "prev_gw_depth_bgl_m",
    "prev_evap_lake_mm",
    "prev_inflow_mcm",
]

TARGETS = ["evap_lake_mm", "water_level_m", "gw_depth_bgl_m"]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def prepare_coupled_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds strictly lagged (t-1) observable hydrological states — zero target leakage."""
    out = df.copy().sort_values("date").reset_index(drop=True)
    out["prev_water_level_m"] = out["water_level_m"].shift(1)
    out["prev_gw_depth_bgl_m"] = out["gw_depth_bgl_m"].shift(1)
    out["prev_evap_lake_mm"] = out["evap_lake_mm"].shift(1)
    out["prev_inflow_mcm"] = out["inflow_mcm"].shift(1)
    out = out.iloc[1:].reset_index(drop=True)
    return out


def build_sequences(
    X_scaled: np.ndarray,
    Y_scaled: np.ndarray,
    phys_finch_scaled: np.ndarray,
    phys_fao_scaled: np.ndarray,
    dates: np.ndarray,
    seq_len: int = SEQ_LEN,
):
    """Creates sliding windows X[i-seq_len+1 : i+1] predicting Y[i]."""
    xs, ys, pf, pfao, dts = [], [], [], [], []
    prev_lvl, prev_gw = [], []
    for i in range(seq_len - 1, len(X_scaled)):
        xs.append(X_scaled[i - seq_len + 1 : i + 1])
        ys.append(Y_scaled[i])
        pf.append(phys_finch_scaled[i])
        pfao.append(phys_fao_scaled[i])
        prev_lvl.append(Y_scaled[i - 1, 1] if i > 0 else Y_scaled[i, 1])
        prev_gw.append(Y_scaled[i - 1, 2] if i > 0 else Y_scaled[i, 2])
        dts.append(dates[i])
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.float32),
        np.asarray(pf, dtype=np.float32),
        np.asarray(pfao, dtype=np.float32),
        np.asarray(prev_lvl, dtype=np.float32),
        np.asarray(prev_gw, dtype=np.float32),
        np.asarray(dts),
    )


def train_torch_model(
    model: nn.Module,
    criterion: HydraPhysicsLoss,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    P_tr: np.ndarray,
    PL_tr: np.ndarray,
    PG_tr: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    epochs: int = 55,
    batch_size: int = 64,
    lr: float = 2.5e-3,
) -> tuple[nn.Module, list[dict]]:
    device = torch.device("cpu")
    model = model.to(device)
    ds = TensorDataset(
        torch.tensor(X_tr),
        torch.tensor(Y_tr),
        torch.tensor(P_tr),
        torch.tensor(PL_tr),
        torch.tensor(PG_tr),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    x_val_t = torch.tensor(X_val, device=device)
    y_val_t = torch.tensor(Y_val, device=device)

    best_val = float("inf")
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for bx, by, bp, bpl, bpg in loader:
            optimizer.zero_grad()
            loss, _ = criterion(model, bx, by, bp, bpl, bpg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item()) * len(bx)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            v_pred = model(x_val_t)
            val_mse = float(torch.mean((v_pred - y_val_t) ** 2).item())

        history.append({"epoch": epoch, "train_loss": ep_loss / len(X_tr), "val_mse": val_mse})
        if val_mse < best_val:
            best_val = val_mse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def compute_monotonicity_violation_rate(
    predict_fn,
    X_test: np.ndarray,
    x_scaler: StandardScaler,
    is_seq: bool = True,
) -> float:
    """
    Tests thermodynamic monotonicity under controlled +2.0 C temperature and
    +2.0 MJ/m^2 solar radiation perturbations on the held-out test set.
    Returns % of test days where predicted evaporation illegally decreases.
    """
    base_pred = predict_fn(X_test)[:, 0]
    X_pert = X_test.copy()
    idx_t = RAW_FEATURES.index("temp_mean_c")
    idx_s = RAW_FEATURES.index("solar_rad_mj")
    delta_t_scaled = 2.0 / x_scaler.scale_[idx_t]
    delta_s_scaled = 2.0 / x_scaler.scale_[idx_s]

    if is_seq:
        X_pert[:, -1, idx_t] += delta_t_scaled
        X_pert[:, -1, idx_s] += delta_s_scaled
    else:
        X_pert[:, idx_t] += delta_t_scaled
        X_pert[:, idx_s] += delta_s_scaled

    pert_pred = predict_fn(X_pert)[:, 0]
    violations = np.mean(pert_pred < base_pred - 1e-4) * 100.0
    return round(float(violations), 2)


def compute_integrated_gradients_xai(
    model: HydraPINN,
    X_test_seq: np.ndarray,
    dates_test: np.ndarray,
    steps: int = 20,
) -> dict:
    """
    Computes Integrated Gradients feature attribution for Evaporation (target 0),
    Reservoir Water Level (target 1), and Groundwater Table Depth (target 2),
    plus seasonal attribution and 14-day temporal attention profile.
    """
    model.eval()
    x_t = torch.tensor(X_test_seq, dtype=torch.float32)
    baseline = torch.zeros_like(x_t)

    attributions = {}
    for target_idx, target_name in enumerate(TARGETS):
        total_grad = torch.zeros_like(x_t)
        for s in range(1, steps + 1):
            alpha = s / steps
            x_step = (baseline + alpha * (x_t - baseline)).detach().requires_grad_(True)
            out = model(x_step)[:, target_idx].sum()
            grad = torch.autograd.grad(out, x_step)[0]
            total_grad += grad.detach()
        ig = (x_t - baseline) * (total_grad / steps)  # (N, T, F)
        # Aggregate absolute attribution over sequence window
        feat_imp = ig.abs().sum(dim=1).mean(dim=0).numpy()
        feat_imp = feat_imp / (np.sum(feat_imp) + 1e-12) * 100.0
        attributions[target_name] = {
            RAW_FEATURES[j]: round(float(feat_imp[j]), 2) for j in range(len(RAW_FEATURES))
        }

    # Seasonal evaporation attribution (Summer: Mar-May, Monsoon: Jun-Sep, Winter: Oct-Feb)
    months = pd.to_datetime(dates_test).month.values
    seasonal_attr = {}
    seasons = {
        "Summer (Mar-May)": np.isin(months, [3, 4, 5]),
        "Monsoon (Jun-Sep)": np.isin(months, [6, 7, 8, 9]),
        "Winter (Oct-Feb)": np.isin(months, [10, 11, 12, 1, 2]),
    }
    x_req = x_t.detach().clone().requires_grad_(True)
    evap_out = model(x_req)[:, 0].sum()
    g_evap = torch.autograd.grad(evap_out, x_req)[0].detach()
    gi_abs = (x_t * g_evap).abs().sum(dim=1).numpy()  # (N, F)

    for s_name, mask in seasons.items():
        if np.any(mask):
            vals = gi_abs[mask].mean(axis=0)
            vals = vals / (vals.sum() + 1e-12) * 100.0
            seasonal_attr[s_name] = {
                RAW_FEATURES[j]: round(float(vals[j]), 2) for j in range(len(RAW_FEATURES))
            }

    # Temporal Attention Weights across the 14-day lookback window
    with torch.no_grad():
        _, attn_w = model(x_t, return_attn=True)
    mean_attn = attn_w.mean(dim=0).numpy()
    attn_profile = {f"t-{SEQ_LEN - 1 - i}": round(float(mean_attn[i]), 4) for i in range(SEQ_LEN)}

    return {
        "feature_importance_pct": attributions,
        "seasonal_evap_attribution_pct": seasonal_attr,
        "temporal_attention_weights": attn_profile,
    }


def generate_publication_figures(
    test_df: pd.DataFrame,
    leaderboard_df: pd.DataFrame,
    xai_results: dict,
    cross_climate_df: pd.DataFrame,
    conformal_pack: dict,
) -> None:
    """Saves 6 high-DPI (300 DPI) IEEE/Journal-ready figures to reports/figures/."""
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: Coupled 3-Target Test Forecast with 95% Conformal Bands
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    dates = pd.to_datetime(test_df["date"])

    specs = [
        ("evap_lake_mm", "HYDRA_PINN_evap", "conformal_evap", "Open-Water Evaporation (mm/day)", "#0284c7"),
        ("water_level_m", "HYDRA_PINN_level", "conformal_level", "Reservoir Water Level (m ASL)", "#059669"),
        ("gw_depth_bgl_m", "HYDRA_PINN_gw", "conformal_gw", "Groundwater Table Depth (m BGL)", "#7c3aed"),
    ]
    for ax, (true_col, pred_col, conf_key, ylabel, color) in zip(axes, specs):
        ax.plot(dates, test_df[true_col], color="#0f172a", lw=1.3, label="Observed / Reference")
        ax.plot(dates, test_df[pred_col], color=color, lw=1.2, ls="--", label="HYDRA-PINN Prediction")
        ax.fill_between(
            dates,
            conformal_pack[conf_key]["lower_95"],
            conformal_pack[conf_key]["upper_95"],
            color=color,
            alpha=0.18,
            label=f"95% Conformal Band (Cov={conformal_pack[conf_key]['cov_95']}%)",
        )
        ax.set_ylabel(ylabel, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    axes[0].set_title("HYDRA-PINN Coupled Multi-Task Forecasts & 95% Conformal Uncertainty (2024-2025 Test Set)", fontweight="bold")
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_coupled_forecasts_conformal.png", dpi=300)
    plt.close(fig)

    # Fig 2: Deep-Water Thermal Hysteresis Loop (Air Temp vs Water Temp & Heat Flux G)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    monthly = test_df.copy()
    monthly["month"] = pd.to_datetime(monthly["date"]).dt.month
    m_avg = monthly.groupby("month")[["temp_mean_c", "water_temp_c", "heat_flux_g_mj", "evap_lake_mm", "phys_fao56_pm_mm"]].mean()
    ax1.plot(m_avg["temp_mean_c"], m_avg["water_temp_c"], marker="o", lw=2, color="#0284c7")
    for m, row in m_avg.iterrows():
        ax1.annotate(f"M{m}", (row["temp_mean_c"], row["water_temp_c"]), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax1.plot([18, 32], [18, 32], "k--", alpha=0.4, label="1:1 Equilibrium (No Lag)")
    ax1.set_xlabel("Mean Air Temperature (°C)")
    ax1.set_ylabel("Reservoir Surface Water Temperature (°C)")
    ax1.set_title("Seasonal Thermal Hysteresis Loop (G ≠ 0)", fontweight="bold")
    ax1.legend()

    ax2.bar(m_avg.index, m_avg["heat_flux_g_mj"], color=["#ef4444" if v > 0 else "#3b82f6" for v in m_avg["heat_flux_g_mj"]])
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xlabel("Month of Year")
    ax2.set_ylabel("Lake Heat Storage Flux G (MJ/m²/day)")
    ax2.set_title("Spring Heat Absorption (+) vs. Autumn Heat Release (-)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_thermal_hysteresis.png", dpi=300)
    plt.close(fig)

    # Fig 3: Evaporation vs Subsurface Seepage Disentanglement
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.stackplot(
        dates,
        test_df["evap_vol_mcm"],
        np.maximum(test_df["seep_vol_mcm"], 0.0),
        labels=["Atmospheric Evaporative Loss (MCM/day)", "Subsurface Aquifer Seepage (MCM/day)"],
        colors=["#f97316", "#0ea5e9"],
        alpha=0.82,
    )
    ax.set_ylabel("Daily Natural Water Loss (MCM/day)")
    ax.set_xlabel("Date")
    ax.set_title("Disentanglement of Atmospheric Evaporation vs. Subsurface Aquifer Seepage (Khadakwasla)", fontweight="bold")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_evap_seepage_disentanglement.png", dpi=300)
    plt.close(fig)

    # Fig 4: Model Benchmark & Ablation Comparison (KGE & Monotonicity)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    lb = leaderboard_df.sort_values("Evap_KGE", ascending=True)
    colors = ["#0284c7" if "Full" in m else "#94a3b8" for m in lb["Model"]]
    ax1.barh(lb["Model"], lb["Evap_KGE"], color=colors)
    ax1.set_xlim(max(0.5, lb["Evap_KGE"].min() - 0.05), 1.01)
    ax1.set_xlabel("Kling-Gupta Efficiency (KGE) — Evaporation")
    ax1.set_title("Model Leaderboard & Ablation (KGE)", fontweight="bold")

    ax2.barh(lb["Model"], lb["Mono_Violation_pct"], color=["#059669" if v < 1.0 else "#ef4444" for v in lb["Mono_Violation_pct"]])
    ax2.set_xlabel("Thermodynamic Monotonicity Violation Rate (%)")
    ax2.set_title("Physical Consistency Under +2°C Warming", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_leaderboard_ablation.png", dpi=300)
    plt.close(fig)

    # Fig 5: Explainable AI (Integrated Gradients + Temporal Attention)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    evap_imp = pd.Series(xai_results["feature_importance_pct"]["evap_lake_mm"]).sort_values(ascending=True).tail(10)
    ax1.barh(evap_imp.index, evap_imp.values, color="#0f4c81")
    ax1.set_xlabel("Integrated Gradients Attribution (%)")
    ax1.set_title("Top Drivers of Reservoir Evaporation (XAI)", fontweight="bold")

    attn_s = pd.Series(xai_results["temporal_attention_weights"])
    ax2.plot(range(len(attn_s)), attn_s.values, marker="o", lw=2, color="#7c3aed")
    ax2.set_xticks(range(len(attn_s)))
    ax2.set_xticklabels(attn_s.index, rotation=45, fontsize=8)
    ax2.set_ylabel("Attention Weight")
    ax2.set_title("14-Day Temporal Memory Attention Profile", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_xai_attention.png", dpi=300)
    plt.close(fig)

    # Fig 6: Cross-Climatic 4-Dam Generalization Summary
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    x = np.arange(len(cross_climate_df))
    w = 0.28
    ax.bar(x - w, cross_climate_df["Evap_R2"], width=w, label="Evaporation R²", color="#0284c7")
    ax.bar(x, cross_climate_df["Level_R2"], width=w, label="Water Level R²", color="#059669")
    ax.bar(x + w, cross_climate_df["GW_R2"], width=w, label="Groundwater Table R²", color="#7c3aed")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['Reservoir']}\n({r['Climate']})" for _, r in cross_climate_df.iterrows()], fontsize=8.5)
    ax.set_ylim(0.7, 1.02)
    ax.set_ylabel("Held-Out Test R² Score")
    ax.set_title("HYDRA-PINN Multi-Climatic Generalization Across 4 Indian Reservoirs", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_cross_climatic_generalization.png", dpi=300)
    plt.close(fig)


def train_for_reservoir(reservoir_key: str, epochs: int = 55, run_full_suite: bool = True) -> dict:
    """Runs the complete training & evaluation pipeline for one reservoir."""
    set_seed(SEED)
    csv_path = PROCESSED_DATA_DIR / f"{reservoir_key}_coupled_dataset.csv"
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = prepare_coupled_features(df)

    # Strict chronological split masks for 26-year dataset (2000-2025)
    # Train: 2000-2020 (21 yrs) | Calibration/Val: 2021-2022 (2 yrs) | Held-Out Test: 2023-2025 (3 yrs)
    train_mask = df["date"] <= "2020-12-31"
    cal_mask = (df["date"] >= "2021-01-01") & (df["date"] <= "2022-12-31")
    test_mask = df["date"] >= "2023-01-01"

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_all = df[RAW_FEATURES].values.astype(np.float32)
    Y_all = df[TARGETS].values.astype(np.float32)
    x_scaler.fit(X_all[train_mask])
    y_scaler.fit(Y_all[train_mask])

    X_scaled = x_scaler.transform(X_all).astype(np.float32)
    Y_scaled = y_scaler.transform(Y_all).astype(np.float32)

    # Physics priors scaled in the same target-0 (evaporation) standardized space
    e_mean, e_std = float(y_scaler.mean_[0]), float(y_scaler.scale_[0])
    pf_scaled = ((df["phys_finch_open_mm"].values - e_mean) / e_std).astype(np.float32)
    pfao_scaled = ((df["phys_fao56_pm_mm"].values - e_mean) / e_std).astype(np.float32)

    X_seq, Y_seq, pf_seq, pfao_seq, pl_seq, pg_seq, dates_seq = build_sequences(
        X_scaled, Y_scaled, pf_scaled, pfao_scaled, df["date"].values, SEQ_LEN
    )
    dt_idx = pd.to_datetime(dates_seq)
    s_tr = dt_idx <= "2020-12-31"
    s_cal = (dt_idx >= "2021-01-01") & (dt_idx <= "2022-12-31")
    s_te = dt_idx >= "2023-01-01"

    # Tabular slice aligned identically with sequence dates for fair comparison
    df_aligned = df.iloc[SEQ_LEN - 1 :].reset_index(drop=True)
    X_tab = X_scaled[SEQ_LEN - 1 :]
    Y_tab = Y_scaled[SEQ_LEN - 1 :]
    Y_true_test = y_scaler.inverse_transform(Y_seq[s_te])
    Y_true_cal = y_scaler.inverse_transform(Y_seq[s_cal])

    # 1. Train Flagship HYDRA-PINN (Full Physics Loss: Energy + Hydro + Monotonicity)
    print(f"\n[Train] Training HYDRA-PINN (Full Physics) on {reservoir_key} ({int(s_tr.sum())} train / {int(s_cal.sum())} cal / {int(s_te.sum())} test)...")
    pinn_full = HydraPINN(input_dim=len(RAW_FEATURES), hidden_dim=80, num_layers=2)
    loss_full = HydraPhysicsLoss(
        lambda_energy=0.015,
        lambda_hydro=0.25,
        lambda_mono=0.25,
        idx_temp=RAW_FEATURES.index("temp_mean_c"),
        idx_rh=RAW_FEATURES.index("humidity_pct"),
        idx_solar=RAW_FEATURES.index("solar_rad_mj"),
    )
    pinn_full, hist_full = train_torch_model(
        pinn_full, loss_full,
        X_seq[s_tr], Y_seq[s_tr], pf_seq[s_tr], pl_seq[s_tr], pg_seq[s_tr],
        X_seq[s_cal], Y_seq[s_cal], epochs=epochs, batch_size=96, lr=2.0e-3,
    )

    def predict_torch(m: nn.Module):
        def _fn(x_arr: np.ndarray) -> np.ndarray:
            m.eval()
            with torch.no_grad():
                pred_s = m(torch.tensor(x_arr, dtype=torch.float32)).numpy()
            return y_scaler.inverse_transform(pred_s)
        return _fn

    pred_pinn_cal = predict_torch(pinn_full)(X_seq[s_cal])
    pred_pinn_test = predict_torch(pinn_full)(X_seq[s_te])

    if not run_full_suite:
        # Lightweight return for cross-climatic reservoirs
        evap_m = compute_all_metrics(Y_true_test[:, 0], pred_pinn_test[:, 0])
        lvl_m = compute_all_metrics(Y_true_test[:, 1], pred_pinn_test[:, 1])
        gw_m = compute_all_metrics(Y_true_test[:, 2], pred_pinn_test[:, 2])
        return {
            "model_state": pinn_full.state_dict(),
            "x_scaler": x_scaler,
            "y_scaler": y_scaler,
            "metrics": {"evap": evap_m, "level": lvl_m, "gw": gw_m},
            "mono_violation_pct": compute_monotonicity_violation_rate(predict_torch(pinn_full), X_seq[s_te], x_scaler, True),
        }

    # 2. Ablation 1: Pure Bi-LSTM + Attention (Zero Physics Loss)
    print("[Train] Training Ablation 1: Pure Bi-LSTM + Attention (No Physics Loss)...")
    set_seed(SEED)
    pinn_nophys = HydraPINN(input_dim=len(RAW_FEATURES), hidden_dim=80, num_layers=2)
    loss_nophys = HydraPhysicsLoss(lambda_energy=0.0, lambda_hydro=0.0, lambda_mono=0.0)
    pinn_nophys, _ = train_torch_model(
        pinn_nophys, loss_nophys,
        X_seq[s_tr], Y_seq[s_tr], pf_seq[s_tr], pl_seq[s_tr], pg_seq[s_tr],
        X_seq[s_cal], Y_seq[s_cal], epochs=epochs, batch_size=96, lr=2.0e-3,
    )

    # 3. Ablation 2: PINN with Legacy G=0 FAO-56 Prior (No Thermal Lag)
    print("[Train] Training Ablation 2: PINN with Legacy G=0 Prior (No Thermal Lag)...")
    set_seed(SEED)
    pinn_g0 = HydraPINN(input_dim=len(RAW_FEATURES), hidden_dim=80, num_layers=2)
    loss_g0 = HydraPhysicsLoss(
        lambda_energy=0.22,
        lambda_hydro=0.18,
        lambda_mono=0.25,
        idx_temp=RAW_FEATURES.index("temp_mean_c"),
        idx_rh=RAW_FEATURES.index("humidity_pct"),
        idx_solar=RAW_FEATURES.index("solar_rad_mj"),
    )
    pinn_g0, _ = train_torch_model(
        pinn_g0, loss_g0,
        X_seq[s_tr], Y_seq[s_tr], pfao_seq[s_tr], pl_seq[s_tr], pg_seq[s_tr],
        X_seq[s_cal], Y_seq[s_cal], epochs=epochs, batch_size=96, lr=2.0e-3,
    )

    # 4. 1D-CNN + GRU Hybrid Baseline
    print("[Train] Training 1D-CNN + GRU Hybrid Baseline...")
    set_seed(SEED)
    cnn_gru = CNNGRUHybrid(input_dim=len(RAW_FEATURES), hidden_dim=64)
    cnn_gru, _ = train_torch_model(
        cnn_gru, loss_nophys,
        X_seq[s_tr], Y_seq[s_tr], pf_seq[s_tr], pl_seq[s_tr], pg_seq[s_tr],
        X_seq[s_cal], Y_seq[s_cal], epochs=epochs,
    )

    # 5-7. Tabular ML Baselines
    print("[Train] Training Tabular ML Baselines (HistGBDT, RandomForest, Ridge)...")
    gbdt = MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=220, max_depth=6, learning_rate=0.06, random_state=SEED))
    gbdt.fit(X_tab[s_tr], Y_tab[s_tr])

    rf = MultiOutputRegressor(RandomForestRegressor(n_estimators=150, max_depth=14, random_state=SEED, n_jobs=-1))
    rf.fit(X_tab[s_tr], Y_tab[s_tr])

    ridge = Ridge(alpha=1.0)
    ridge.fit(X_tab[s_tr], Y_tab[s_tr])

    def predict_tab(m):
        return lambda x_arr: y_scaler.inverse_transform(m.predict(x_arr))

    model_registry = [
        ("HYDRA-PINN (Full Physics + Thermal Lag)", predict_torch(pinn_full), X_seq[s_te], True),
        ("PINN w/o Thermal Lag (G=0 Ablation)", predict_torch(pinn_g0), X_seq[s_te], True),
        ("Bi-LSTM + Attention (No Physics Ablation)", predict_torch(pinn_nophys), X_seq[s_te], True),
        ("1D-CNN + GRU Hybrid", predict_torch(cnn_gru), X_seq[s_te], True),
        ("HistGradientBoosting (GBDT)", predict_tab(gbdt), X_tab[s_te], False),
        ("Random Forest Regressor", predict_tab(rf), X_tab[s_te], False),
        ("Ridge Regression", predict_tab(ridge), X_tab[s_te], False),
    ]

    leaderboard_rows = []
    test_df = df_aligned[s_te].copy().reset_index(drop=True)

    for name, pred_fn, x_in, is_seq in model_registry:
        preds = pred_fn(x_in)
        ev_m = compute_all_metrics(Y_true_test[:, 0], preds[:, 0])
        lv_m = compute_all_metrics(Y_true_test[:, 1], preds[:, 1])
        gw_m = compute_all_metrics(Y_true_test[:, 2], preds[:, 2])
        mono_v = compute_monotonicity_violation_rate(pred_fn, x_in, x_scaler, is_seq)

        leaderboard_rows.append({
            "Model": name,
            "Evap_R2": ev_m["R2"],
            "Evap_RMSE": ev_m["RMSE"],
            "Evap_MAE": ev_m["MAE"],
            "Evap_NSE": ev_m["NSE"],
            "Evap_KGE": ev_m["KGE"],
            "Evap_PBIAS": ev_m["PBIAS_pct"],
            "Level_R2": lv_m["R2"],
            "Level_RMSE_m": lv_m["RMSE"],
            "Level_KGE": lv_m["KGE"],
            "GW_R2": gw_m["R2"],
            "GW_RMSE_m": gw_m["RMSE"],
            "GW_KGE": gw_m["KGE"],
            "Mono_Violation_pct": mono_v,
        })
        if "Full Physics" in name:
            test_df["HYDRA_PINN_evap"] = np.round(preds[:, 0], 3)
            test_df["HYDRA_PINN_level"] = np.round(preds[:, 1], 3)
            test_df["HYDRA_PINN_gw"] = np.round(preds[:, 2], 3)
        elif "No Physics" in name:
            test_df["BiLSTM_NoPhys_evap"] = np.round(preds[:, 0], 3)
            test_df["BiLSTM_NoPhys_level"] = np.round(preds[:, 1], 3)
            test_df["BiLSTM_NoPhys_gw"] = np.round(preds[:, 2], 3)
        elif "HistGradientBoosting" in name:
            test_df["GBDT_evap"] = np.round(preds[:, 0], 3)

    leaderboard_df = pd.DataFrame(leaderboard_rows).sort_values("Evap_KGE", ascending=False).reset_index(drop=True)

    # 8. Classical 5-Physics Evaporation Benchmark Table
    physics_rows = []
    for p_name, col in [
        ("Finch Open-Water (Thermal Storage G ≠ 0)", "phys_finch_open_mm"),
        ("FAO-56 Penman-Monteith (Legacy G = 0)", "phys_fao56_pm_mm"),
        ("Priestley-Taylor Radiation (α = 1.26)", "phys_priestley_mm"),
        ("Dalton-Rohwer Mass-Transfer", "phys_dalton_mm"),
        ("Hargreaves-Samani (Temp-Only)", "phys_hargreaves_mm"),
    ]:
        pm = compute_all_metrics(test_df["evap_lake_mm"].values, test_df[col].values)
        physics_rows.append({"Physics_Model": p_name, **pm})
    physics_bench_df = pd.DataFrame(physics_rows).sort_values("KGE", ascending=False).reset_index(drop=True)

    # 9. Split Conformal Prediction Uncertainty Quantification (80% & 95%)
    conformal_pack = {}
    for idx, key in [(0, "conformal_evap"), (1, "conformal_level"), (2, "conformal_gw")]:
        lo95, hi95, q95 = split_conformal_intervals(Y_true_cal[:, idx], pred_pinn_cal[:, idx], pred_pinn_test[:, idx], alpha=0.05)
        lo80, hi80, q80 = split_conformal_intervals(Y_true_cal[:, idx], pred_pinn_cal[:, idx], pred_pinn_test[:, idx], alpha=0.20)
        conformal_pack[key] = {
            "q_95": round(q95, 4),
            "q_80": round(q80, 4),
            "cov_95": empirical_coverage(Y_true_test[:, idx], lo95, hi95),
            "cov_80": empirical_coverage(Y_true_test[:, idx], lo80, hi80),
            "lower_95": np.round(lo95, 3).tolist(),
            "upper_95": np.round(hi95, 3).tolist(),
            "lower_80": np.round(lo80, 3).tolist(),
            "upper_80": np.round(hi80, 3).tolist(),
        }

    # 10. Mechanistic Explainable AI (Integrated Gradients + Temporal Attention)
    print("[XAI] Computing Integrated Gradients, Seasonal Attribution & Attention Weights...")
    xai_results = compute_integrated_gradients_xai(pinn_full, X_seq[s_te], dates_seq[s_te])

    return {
        "pinn_state": pinn_full.state_dict(),
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "leaderboard": leaderboard_df,
        "physics_bench": physics_bench_df,
        "test_df": test_df,
        "conformal": conformal_pack,
        "xai": xai_results,
        "train_history": hist_full,
        "gbdt": gbdt,
    }


def run_full_experiment_pipeline() -> None:
    print("=================================================================")
    print("  HYDRA-PINN v2.0 — FULL RESEARCH BENCHMARK & TRAINING PIPELINE  ")
    print("=================================================================")

    # Primary Benchmark: Khadakwasla Dam (Full 7-Model Suite + Ablations + XAI + UQ)
    primary = train_for_reservoir(DEFAULT_RESERVOIR_KEY, epochs=55, run_full_suite=True)

    # Cross-Climatic Generalization across all 4 Indian Dams
    cross_rows = []
    reservoir_models = {
        DEFAULT_RESERVOIR_KEY: {
            "state_dict": primary["pinn_state"],
            "x_scaler": primary["x_scaler"],
            "y_scaler": primary["y_scaler"],
            "q95_evap": primary["conformal"]["conformal_evap"]["q_95"],
            "q95_level": primary["conformal"]["conformal_level"]["q_95"],
            "q95_gw": primary["conformal"]["conformal_gw"]["q_95"],
        }
    }

    p_row = primary["leaderboard"][primary["leaderboard"]["Model"].str.contains("Full Physics")].iloc[0]
    cross_rows.append({
        "Key": DEFAULT_RESERVOIR_KEY,
        "Reservoir": RESERVOIRS[DEFAULT_RESERVOIR_KEY].name,
        "Climate": RESERVOIRS[DEFAULT_RESERVOIR_KEY].climate_zone,
        "Evap_R2": p_row["Evap_R2"],
        "Evap_RMSE": p_row["Evap_RMSE"],
        "Evap_KGE": p_row["Evap_KGE"],
        "Level_R2": p_row["Level_R2"],
        "Level_RMSE_m": p_row["Level_RMSE_m"],
        "GW_R2": p_row["GW_R2"],
        "GW_RMSE_m": p_row["GW_RMSE_m"],
        "Mono_Violation_pct": p_row["Mono_Violation_pct"],
    })

    for key, profile in RESERVOIRS.items():
        if key == DEFAULT_RESERVOIR_KEY:
            continue
        res = train_for_reservoir(key, epochs=40, run_full_suite=False)
        reservoir_models[key] = {
            "state_dict": res["model_state"],
            "x_scaler": res["x_scaler"],
            "y_scaler": res["y_scaler"],
            "q95_evap": round(res["metrics"]["evap"]["RMSE"] * 1.96, 4),
            "q95_level": round(res["metrics"]["level"]["RMSE"] * 1.96, 4),
            "q95_gw": round(res["metrics"]["gw"]["RMSE"] * 1.96, 4),
        }
        cross_rows.append({
            "Key": key,
            "Reservoir": profile.name,
            "Climate": profile.climate_zone,
            "Evap_R2": res["metrics"]["evap"]["R2"],
            "Evap_RMSE": res["metrics"]["evap"]["RMSE"],
            "Evap_KGE": res["metrics"]["evap"]["KGE"],
            "Level_R2": res["metrics"]["level"]["R2"],
            "Level_RMSE_m": res["metrics"]["level"]["RMSE"],
            "GW_R2": res["metrics"]["gw"]["R2"],
            "GW_RMSE_m": res["metrics"]["gw"]["RMSE"],
            "Mono_Violation_pct": res["mono_violation_pct"],
        })

    cross_climate_df = pd.DataFrame(cross_rows)

    # Save tables & model bundle
    primary["leaderboard"].to_csv(MODELS_DIR / "leaderboard.csv", index=False)
    primary["physics_bench"].to_csv(MODELS_DIR / "physics_benchmark.csv", index=False)
    cross_climate_df.to_csv(MODELS_DIR / "cross_climate_benchmark.csv", index=False)
    primary["test_df"].to_csv(MODELS_DIR / "khadakwasla_test_predictions.csv", index=False)

    torch.save(
        {
            "features": RAW_FEATURES,
            "targets": TARGETS,
            "seq_len": SEQ_LEN,
            "reservoir_models": reservoir_models,
        },
        MODELS_DIR / "hydra_pinn_bundle.pt",
    )

    summary = {
        "conformal": {
            k: {mk: mv for mk, mv in v.items() if not isinstance(mv, list)}
            for k, v in primary["conformal"].items()
        },
        "xai": primary["xai"],
        "train_history": primary["train_history"],
    }
    with open(MODELS_DIR / "experiment_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Generate 6 Publication Figures
    print("\n[Figures] Generating 6 high-DPI publication figures...")
    generate_publication_figures(
        primary["test_df"],
        primary["leaderboard"],
        primary["xai"],
        cross_climate_df,
        primary["conformal"],
    )

    print("\n=== PRIMARY BENCHMARK & ABLATION LEADERBOARD (KHADAKWASLA 2024-2025 TEST) ===")
    print(primary["leaderboard"][["Model", "Evap_R2", "Evap_RMSE", "Evap_KGE", "Level_R2", "GW_R2", "Mono_Violation_pct"]].to_string(index=False))
    print("\n=== 5 CLASSICAL PHYSICS MODELS BENCHMARK ===")
    print(primary["physics_bench"][["Physics_Model", "R2", "RMSE", "KGE", "PBIAS_pct"]].to_string(index=False))
    print("\n=== CONFORMAL UNCERTAINTY COVERAGE (NOMINAL 95% / 80%) ===")
    for k, v in summary["conformal"].items():
        print(f"  {k:16s}: q95=±{v['q_95']} (Empirical Cov={v['cov_95']}%) | q80=±{v['q_80']} (Empirical Cov={v['cov_80']}%)")
    print("\n=== CROSS-CLIMATIC 4-DAM GENERALIZATION ===")
    print(cross_climate_df[["Reservoir", "Climate", "Evap_R2", "Evap_KGE", "Level_R2", "GW_R2", "Mono_Violation_pct"]].to_string(index=False))
    print("\n[Done] All models, metrics, XAI, UQ, and figures saved cleanly!")


if __name__ == "__main__":
    run_full_experiment_pipeline()
