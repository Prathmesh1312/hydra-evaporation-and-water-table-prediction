"""
1D Vertical Lake Thermal Stratification & Multi-Physics Evaporation Benchmark Engine.

Implements:
1. De Bruin (1982) / Finch (2001) Equilibrium Water Temperature & Thermal Heat-Storage Model
   computing dynamic water surface temperature Tw(t) and heat storage flux G(t) != 0,
   resolving seasonal thermal hysteresis in deep reservoirs.
2. Five classical hydrological evaporation models for comparative benchmarking:
   - FAO-56 Penman-Monteith (G = 0 baseline)
   - Finch-Penman Open-Water with Thermal Storage (G != 0)
   - Priestley-Taylor Radiation Model (alpha = 1.26)
   - Dalton-Rohwer Aerodynamic Mass-Transfer Model
   - Hargreaves-Samani Temperature-Only Model (minimal-sensor benchmark)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Physical constants
RHO_W = 1000.0          # Water density (kg/m^3)
CP_W = 4186.0           # Specific heat capacity of water (J / (kg K))
LAMBDA_V = 2.45         # Latent heat of vaporization (MJ/kg)
SIGMA_MJ = 4.903e-9     # Stefan-Boltzmann constant (MJ / (K^4 m^2 day))
ALBEDO_WATER = 0.08     # Open-water shortwave albedo


def saturation_vapor_pressure(temp_c: np.ndarray | float) -> np.ndarray | float:
    """Tetens formula for saturation vapor pressure es(T) in kPa."""
    return 0.6108 * np.exp((17.27 * temp_c) / (temp_c + 237.3))


def slope_vapor_pressure(temp_c: np.ndarray | float) -> np.ndarray | float:
    """Slope of saturation vapor pressure curve Delta(T) in kPa/C."""
    es = saturation_vapor_pressure(temp_c)
    return (4098.0 * es) / ((temp_c + 237.3) ** 2)


def extraterrestrial_radiation_ra(lat_deg: float, doy: np.ndarray) -> np.ndarray:
    """FAO-56 extraterrestrial daily radiation Ra (MJ/m^2/day)."""
    phi = np.deg2rad(lat_deg)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    delta_s = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta_s), -1.0, 1.0))
    g_sc = 0.0820  # MJ m^-2 min^-1
    ra = (24.0 * 60.0 / np.pi) * g_sc * dr * (
        ws * np.sin(phi) * np.sin(delta_s) + np.cos(phi) * np.cos(delta_s) * np.sin(ws)
    )
    return np.maximum(ra, 1.0)


def compute_net_radiation(
    df: pd.DataFrame,
    lat_deg: float,
    elevation_m: float,
    albedo: float = ALBEDO_WATER,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes net radiation Rn (MJ/m^2/day), VPD (kPa), es (kPa), ea (kPa)."""
    t_max = df["temp_max_c"].values.astype(float)
    t_min = df["temp_min_c"].values.astype(float)
    rh = np.clip(df["humidity_pct"].values.astype(float), 5.0, 100.0)
    rs = np.maximum(df["solar_rad_mj"].values.astype(float), 0.5)
    doy = df["doy"].values.astype(float)

    e_tmax = saturation_vapor_pressure(t_max)
    e_tmin = saturation_vapor_pressure(t_min)
    es = 0.5 * (e_tmax + e_tmin)
    ea = es * (rh / 100.0)
    vpd = np.maximum(0.0, es - ea)

    ra = extraterrestrial_radiation_ra(lat_deg, doy)
    rso = np.maximum((0.75 + 2e-5 * elevation_m) * ra, 1.0)
    rs_rso = np.clip(rs / rso, 0.3, 1.0)

    rns = (1.0 - albedo) * rs
    t_max_k = t_max + 273.16
    t_min_k = t_min + 273.16
    rnl = (
        SIGMA_MJ
        * (0.5 * (t_max_k**4 + t_min_k**4))
        * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0.01)))
        * (1.35 * rs_rso - 0.35)
    )
    rn = np.maximum(0.0, rns - rnl)
    return rn, vpd, es, ea


def simulate_thermal_lake_and_physics(
    df: pd.DataFrame,
    lat_deg: float,
    elevation_m: float,
    mean_depth_m: np.ndarray | float = 10.0,
) -> pd.DataFrame:
    """
    Runs the 1D Lake Thermal Stratification / Equilibrium Temperature model (Finch 2001)
    coupled with 5 classical evaporation physics models.

    Returns a copy of df enriched with:
      - net_rad_mj, vpd_kpa, water_temp_c, heat_flux_g_mj
      - phys_fao56_pm_mm       (FAO-56 Penman-Monteith, G = 0)
      - phys_finch_open_mm     (Penman Open-Water with Thermal Heat Storage G != 0)
      - phys_priestley_mm      (Priestley-Taylor radiation model)
      - phys_dalton_mm         (Dalton-Rohwer aerodynamic mass-transfer)
      - phys_hargreaves_mm     (Hargreaves-Samani temperature-only)
    """
    out = df.copy()
    n = len(out)

    t_mean = out["temp_mean_c"].values.astype(float)
    t_max = out["temp_max_c"].values.astype(float)
    t_min = out["temp_min_c"].values.astype(float)
    u2 = np.maximum(out["wind_2m_ms"].values.astype(float), 0.2)
    doy = out["doy"].values.astype(float)

    if "pressure_hpa" in out.columns and not out["pressure_hpa"].isnull().all():
        p_kpa = out["pressure_hpa"].values.astype(float) / 10.0
    else:
        p_kpa = np.full(n, 101.3 * ((293.0 - 0.0065 * elevation_m) / 293.0) ** 5.26)

    gamma = 0.665e-3 * p_kpa
    delta = slope_vapor_pressure(t_mean)
    rn_water, vpd, es, ea = compute_net_radiation(out, lat_deg, elevation_m, albedo=ALBEDO_WATER)
    rn_grass, _, _, _ = compute_net_radiation(out, lat_deg, elevation_m, albedo=0.23)

    if np.isscalar(mean_depth_m):
        z_eff = np.full(n, float(mean_depth_m))
    else:
        z_eff = np.clip(np.asarray(mean_depth_m, dtype=float), 1.5, 45.0)

    # Effective mixed-layer depth (epilimnion thickness ~ min(mean_depth, 12m))
    z_mix = np.minimum(z_eff, 12.0)

    # 1. Equilibrium Water Temperature Te & Dynamic Water Temperature Tw(t) (Finch 2001)
    # Wind function f(u2) in MJ / (m^2 day kPa)
    f_u = 0.26 * (1.0 + 0.54 * u2) * LAMBDA_V  # Penman aerodynamic conductance
    # Radiative linearization coeff (MJ / m^2 day K)
    rad_coeff = 4.0 * SIGMA_MJ * ((t_mean + 273.15) ** 3)
    # Surface heat exchange coefficient (MJ / m^2 day K)
    h_exch = rad_coeff + f_u * (delta + gamma)

    # Equilibrium temperature Te (deg C)
    t_eq = t_mean + (rn_water - f_u * vpd) / np.maximum(h_exch, 0.5)
    t_eq = np.clip(t_eq, 4.0, 36.0)

    # Thermal time constant tau (days): C_w * z_mix / h_exch
    # RHO_W * CP_W = 4.186 MJ / (m^3 K)
    c_vol_mj = (RHO_W * CP_W) / 1e6  # 4.186 MJ/(m^3 K)
    tau_days = np.clip((c_vol_mj * z_mix) / np.maximum(h_exch, 0.5), 2.0, 45.0)

    t_w = np.zeros(n, dtype=float)
    g_flux = np.zeros(n, dtype=float)
    # Initialize water temperature near initial equilibrium
    t_w[0] = float(np.mean(t_eq[: min(14, n)]))
    for i in range(1, n):
        alpha_lag = 1.0 - np.exp(-1.0 / tau_days[i])
        t_w[i] = t_w[i - 1] + alpha_lag * (t_eq[i] - t_w[i - 1])
        # Heat storage flux G > 0 means lake is absorbing heat (warming); G < 0 releasing heat
        g_flux[i] = c_vol_mj * z_mix[i] * (t_w[i] - t_w[i - 1])
    g_flux[0] = g_flux[1] if n > 1 else 0.0
    g_flux = np.clip(g_flux, -0.45 * np.maximum(rn_water, 2.0), 0.45 * np.maximum(rn_water, 2.0))

    # 2. Five Classical Physics Evaporation Benchmarks
    # (a) FAO-56 Penman-Monteith (grass reference, G = 0)
    e_fao56 = (
        0.408 * delta * rn_grass + gamma * (900.0 / (t_mean + 273.0)) * u2 * vpd
    ) / (delta + gamma * (1.0 + 0.34 * u2))
    e_fao56 = np.clip(e_fao56, 0.2, 16.0)

    # (b) Finch-Penman Open-Water with Thermal Storage (G != 0) & water-surface VPD
    es_w = saturation_vapor_pressure(t_w)
    vpd_water = np.maximum(0.0, es_w - ea)
    delta_w = slope_vapor_pressure(t_w)
    avail_energy = np.maximum(0.1, rn_water - g_flux)
    e_finch = (
        (delta_w * avail_energy + gamma * f_u * vpd_water)
        / ((delta_w + gamma) * LAMBDA_V)
    )
    e_finch = np.clip(e_finch, 0.3, 16.5)

    # (c) Priestley-Taylor Radiation Model (alpha = 1.26)
    e_pt = 1.26 * (delta / (delta + gamma)) * (avail_energy / LAMBDA_V)
    e_pt = np.clip(e_pt, 0.2, 16.0)

    # (d) Dalton-Rohwer Aerodynamic Mass-Transfer Model (calibrated Rohwer/Penman wind function)
    e_dalton = 1.85 * (1.0 + 0.22 * u2) * (vpd_water ** 0.72)
    e_dalton = np.clip(e_dalton, 0.2, 16.5)

    # (e) Hargreaves-Samani Temperature-Only Model (low-sensor rural benchmark)
    ra = extraterrestrial_radiation_ra(lat_deg, doy)
    td = np.maximum(t_max - t_min, 1.0)
    e_harg = 0.0023 * (t_mean + 17.8) * np.sqrt(td) * (ra / LAMBDA_V)
    e_harg = np.clip(e_harg, 0.2, 16.0)

    out["net_rad_mj"] = np.round(rn_water, 3)
    out["vpd_kpa"] = np.round(vpd, 3)
    out["water_temp_c"] = np.round(t_w, 2)
    out["heat_flux_g_mj"] = np.round(g_flux, 3)
    out["thermal_tau_days"] = np.round(tau_days, 2)
    out["phys_fao56_pm_mm"] = np.round(e_fao56, 3)
    out["phys_finch_open_mm"] = np.round(e_finch, 3)
    out["phys_priestley_mm"] = np.round(e_pt, 3)
    out["phys_dalton_mm"] = np.round(e_dalton, 3)
    out["phys_hargreaves_mm"] = np.round(e_harg, 3)

    return out
