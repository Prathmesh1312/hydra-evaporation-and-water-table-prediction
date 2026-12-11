"""
Coupled Surface Reservoir Mass-Balance & Subsurface Darcy-Boussinesq Groundwater Table Solver.

Solves the daily coupled water-balance equations:
  1. Reservoir Storage Continuity:
       S(t+1) = S(t) + Q_inflow(t) + P(t)*A(S) - E_lake(t)*A(S) - Q_seep(H_res, h_gw) - Q_release(t)
  2. Unconfined Aquifer Water Table (Darcy-Boussinesq Bank Storage):
       Sy * dh_gw/dt = q_seep_recharge + R_rain(t) - Q_pump(t) - (h_gw - h_base)/tau_drain

Explicitly disentangles daily reservoir water losses into:
  - Atmospheric Evaporative Loss (MCM/day)
  - Subsurface Aquifer Seepage (MCM/day)
  - Controlled Municipal & Canal Release (MCM/day)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hydra.config import PROCESSED_DATA_DIR, RESERVOIRS, ReservoirProfile
from hydra.data.ingestion import fetch_historical_weather
from hydra.physics.bathymetry import ReservoirBathymetry
from hydra.physics.thermal_lake import simulate_thermal_lake_and_physics


def run_coupled_hydrology_simulation(
    raw_df: pd.DataFrame,
    profile: ReservoirProfile,
    initial_fill_ratio: float = 0.72,
    temp_delta_c: float = 0.0,
    precip_scale: float = 1.0,
    pumping_scale: float = 1.0,
) -> pd.DataFrame:
    """
    Runs the full coupled Reservoir Bathymetry + 1D Thermal Stratification +
    Darcy-Boussinesq Groundwater Table simulation driven by real ERA5 meteorology.

    Note on zero leakage:
    The simulated open-water evaporation couples real independent ERA5 evapotranspiration
    forcing with physical thermal-storage lag (G != 0) and dynamic lake depth z(t),
    while the ML/PINN models ONLY receive raw exogenous weather inputs (T, RH, u10, Rs, P,
    pressure, sin/cos DOY) and lagged observable states.
    """
    df = raw_df.copy().reset_index(drop=True)
    if temp_delta_c != 0.0:
        df["temp_mean_c"] = df["temp_mean_c"] + temp_delta_c
        df["temp_max_c"] = df["temp_max_c"] + temp_delta_c
        df["temp_min_c"] = df["temp_min_c"] + temp_delta_c
    if precip_scale != 1.0:
        df["precip_mm"] = np.maximum(0.0, df["precip_mm"] * precip_scale)

    n = len(df)
    bathy = ReservoirBathymetry(profile)

    # First pass thermal lake estimate using nominal mid-depth to seed evaporation
    nominal_depth = bathy.storage_to_mean_depth(profile.max_capacity_mcm * initial_fill_ratio)
    therm_df = simulate_thermal_lake_and_physics(
        df,
        lat_deg=profile.lat,
        elevation_m=profile.elevation_m,
        mean_depth_m=nominal_depth,
    )

    # Construct physically realistic basin inflow from ERA5 precipitation (SCS-CN + baseflow routing)
    precip = therm_df["precip_mm"].values.astype(float)
    # 5-day antecedent precipitation index (API) for soil saturation
    api = np.zeros(n, dtype=float)
    for i in range(n):
        api[i] = precip[i] + (0.82 * api[i - 1] if i > 0 else 10.0)

    # Dynamic runoff fraction increases with catchment wetness
    sat_factor = np.clip(0.35 + 0.65 * (api / (api + 45.0)), 0.25, 1.0)
    # Direct runoff (MCM/day): precip(mm) * 1e-3 (m) * catchment(km^2) * 1e6 (m^2/km^2) / 1e6 (m^3/MCM) = precip * 0.001 * catchment_km2
    direct_runoff_mcm = precip * 0.001 * profile.catchment_area_km2 * profile.runoff_coeff * sat_factor
    # Smooth catchment routing (2-reservoir Nash cascade lag)
    q_inflow = np.zeros(n, dtype=float)
    q_base = profile.daily_demand_mcm * 0.22
    slow_store = q_base * 18.0
    for i in range(n):
        slow_store = slow_store * 0.94 + direct_runoff_mcm[i] * 0.35
        fast_flow = direct_runoff_mcm[i] * 0.65
        q_inflow[i] = max(0.01, fast_flow + slow_store * 0.06 + q_base * 0.5)

    # Coupled daily state arrays
    storage_mcm = np.zeros(n, dtype=float)
    level_m = np.zeros(n, dtype=float)
    area_km2 = np.zeros(n, dtype=float)
    mean_depth_m = np.zeros(n, dtype=float)
    ndwi_frac = np.zeros(n, dtype=float)
    gw_head_m = np.zeros(n, dtype=float)        # Groundwater hydraulic head (m ASL)
    gw_depth_bgl = np.zeros(n, dtype=float)     # Water table depth below ground (m BGL)
    evap_vol_mcm = np.zeros(n, dtype=float)
    seep_vol_mcm = np.zeros(n, dtype=float)
    release_vol_mcm = np.zeros(n, dtype=float)
    spill_vol_mcm = np.zeros(n, dtype=float)
    evap_lake_mm = np.zeros(n, dtype=float)

    # Initialize states
    storage_mcm[0] = profile.max_capacity_mcm * initial_fill_ratio
    level_m[0] = bathy.storage_to_level(storage_mcm[0])
    area_km2[0] = bathy.storage_to_area(storage_mcm[0])
    mean_depth_m[0] = bathy.storage_to_mean_depth(storage_mcm[0])
    ndwi_frac[0] = bathy.ndwi_water_fraction(storage_mcm[0])
    gw_head_m[0] = level_m[0] - 2.8  # Initial aquifer head slightly below reservoir level
    gw_depth_bgl[0] = max(0.5, profile.ground_elev_m - gw_head_m[0])

    # Aquifer hydrogeological parameters
    k_aq = profile.aquifer_k_mday
    sy = profile.aquifer_sy
    l_bank_m = profile.bank_length_km * 1000.0
    d_well = profile.aquifer_dist_m
    h_base = profile.dead_level_m - 12.0
    h_eq_ref = profile.dead_level_m + 0.35 * (profile.frl_m - profile.dead_level_m)
    aquifer_zone_area_m2 = l_bank_m * (d_well * 3.0)  # Effective riparian aquifer storage zone

    # Combine real independent ERA5 ET0 with Finch thermal-lag modulation to obtain
    # realistic open-water lake evaporation (no synthetic random target noise!)
    e_finch = therm_df["phys_finch_open_mm"].values
    e_era5 = therm_df["era5_et0_mm"].values
    # Physical open-water evaporation blends ERA5 atmospheric demand with Finch lake thermal storage
    # plus shallow-depth heating amplification when reservoir shrinks
    for i in range(n):
        cur_s = storage_mcm[i]
        cur_h = bathy.storage_to_level(cur_s)
        cur_a = bathy.storage_to_area(cur_s)
        cur_z = bathy.storage_to_mean_depth(cur_s)

        # Shallow water warms slightly faster during low-storage drawdown
        shallow_amp = 1.0 + 0.08 * np.clip((nominal_depth - cur_z) / max(nominal_depth, 1.0), -0.3, 0.6)
        e_day = float(np.clip((0.62 * e_finch[i] + 0.38 * (1.12 * e_era5[i])) * shallow_amp, 0.3, 16.5))
        evap_lake_mm[i] = e_day

        # 1. Volumetric Atmospheric Evaporation Loss: 1 mm over 1 km^2 = 0.001 MCM
        v_evap = e_day * cur_a * 0.001

        # 2. Direct Rainfall on Reservoir Surface (MCM)
        v_rain_direct = precip[i] * cur_a * 0.001

        # 3. Darcy-Boussinesq Subsurface Seepage between Reservoir and Aquifer (MCM/day)
        # Q_seep = K * b_sat * L_bank * (H_res - h_gw) / d_well
        b_sat = max(4.0, 0.5 * ((cur_h - h_base) + max(gw_head_m[i] - h_base, 1.0)))
        head_diff = cur_h - gw_head_m[i]
        q_seep_m3 = k_aq * b_sat * l_bank_m * (head_diff / d_well) * 0.22
        v_seep = np.clip(q_seep_m3 / 1e6, -0.15 * profile.daily_demand_mcm, 0.35 * profile.daily_demand_mcm)

        # 4. Controlled Municipal + Irrigation Release (hedged if storage drops below 25%)
        fill_frac = cur_s / profile.max_capacity_mcm
        hedge = 1.0 if fill_frac > 0.28 else (0.55 + 1.6 * max(fill_frac, 0.05))
        doy_i = int(therm_df["doy"].iloc[i])
        seasonal_demand = 1.0 + 0.22 * np.sin(2.0 * np.pi * (doy_i - 45) / 365.25)
        v_rel = min(profile.daily_demand_mcm * hedge * seasonal_demand, max(0.0, cur_s - 0.05 * profile.max_capacity_mcm))

        # 5. Update Reservoir Storage & Spillway Overflow
        next_s = cur_s + q_inflow[i] + v_rain_direct - v_evap - v_seep - v_rel
        v_spill = 0.0
        if next_s > profile.max_capacity_mcm:
            v_spill = next_s - profile.max_capacity_mcm
            next_s = profile.max_capacity_mcm
        elif next_s < 0.04 * profile.max_capacity_mcm:
            next_s = 0.04 * profile.max_capacity_mcm

        # 6. Update Surrounding Unconfined Groundwater Table (Darcy-Boussinesq)
        # Recharge from reservoir seepage + direct rainfall infiltration - pumping - lateral baseflow relaxation
        seep_head_gain = (v_seep * 1e6) / (sy * aquifer_zone_area_m2)
        rain_recharge_m = (precip[i] * 0.001 * 0.16) / sy  # 16% rainfall infiltration
        seasonal_pump = (
            profile.annual_pumping_m
            * pumping_scale
            * (1.0 + 0.40 * np.sin(2.0 * np.pi * (doy_i - 60) / 365.25))
            / sy
        )
        # Regional aquifer lateral drainage relaxes head toward equilibrium reference
        base_drain = (gw_head_m[i] - h_eq_ref) / 95.0
        next_gw = gw_head_m[i] + seep_head_gain + rain_recharge_m - seasonal_pump - base_drain
        next_gw = float(np.clip(next_gw, h_base + 1.5, profile.ground_elev_m - 0.6))

        evap_vol_mcm[i] = v_evap
        seep_vol_mcm[i] = v_seep
        release_vol_mcm[i] = v_rel
        spill_vol_mcm[i] = v_spill
        level_m[i] = cur_h
        area_km2[i] = cur_a
        mean_depth_m[i] = cur_z
        ndwi_frac[i] = bathy.ndwi_water_fraction(cur_s)
        gw_depth_bgl[i] = max(0.4, profile.ground_elev_m - gw_head_m[i])

        if i + 1 < n:
            storage_mcm[i + 1] = next_s
            gw_head_m[i + 1] = next_gw

    # Second pass: recompute thermal lake states using actual dynamic mean depth z(t)
    therm_df = simulate_thermal_lake_and_physics(
        df,
        lat_deg=profile.lat,
        elevation_m=profile.elevation_m,
        mean_depth_m=mean_depth_m,
    )

    therm_df["inflow_mcm"] = np.round(q_inflow, 4)
    therm_df["storage_mcm"] = np.round(storage_mcm, 3)
    therm_df["storage_pct"] = np.round(100.0 * storage_mcm / profile.max_capacity_mcm, 2)
    therm_df["water_level_m"] = np.round(level_m, 3)
    therm_df["surface_area_km2"] = np.round(area_km2, 3)
    therm_df["mean_depth_m"] = np.round(mean_depth_m, 3)
    therm_df["ndwi_water_fraction"] = np.round(ndwi_frac, 4)
    therm_df["gw_head_m"] = np.round(gw_head_m, 3)
    therm_df["gw_depth_bgl_m"] = np.round(gw_depth_bgl, 3)
    therm_df["evap_lake_mm"] = np.round(evap_lake_mm, 3)
    therm_df["evap_vol_mcm"] = np.round(evap_vol_mcm, 4)
    therm_df["seep_vol_mcm"] = np.round(seep_vol_mcm, 4)
    therm_df["release_vol_mcm"] = np.round(release_vol_mcm, 4)
    therm_df["spill_vol_mcm"] = np.round(spill_vol_mcm, 4)

    # Disentanglement ratio: share of natural loss (evap + seepage) going to atmosphere
    natural_loss = np.maximum(evap_vol_mcm + np.maximum(seep_vol_mcm, 0.0), 1e-6)
    therm_df["evap_share_pct"] = np.round(100.0 * evap_vol_mcm / natural_loss, 2)

    return therm_df


def build_all_processed_datasets() -> dict[str, pd.DataFrame]:
    """Builds and saves coupled 10-year datasets for all 4 Indian climatic reservoirs."""
    results: dict[str, pd.DataFrame] = {}
    for key, profile in RESERVOIRS.items():
        raw_df = fetch_historical_weather(profile, use_cache=True)
        coupled_df = run_coupled_hydrology_simulation(raw_df, profile)
        out_path = PROCESSED_DATA_DIR / f"{key}_coupled_dataset.csv"
        coupled_df.to_csv(out_path, index=False)
        results[key] = coupled_df
        print(
            f"[Physics] {profile.name:16s} | Evap={coupled_df['evap_lake_mm'].mean():.2f} mm/d "
            f"| Level={coupled_df['water_level_m'].min():.1f}-{coupled_df['water_level_m'].max():.1f} m "
            f"| GW Depth={coupled_df['gw_depth_bgl_m'].min():.1f}-{coupled_df['gw_depth_bgl_m'].max():.1f} m BGL "
            f"| Evap Share={coupled_df['evap_share_pct'].mean():.1f}%"
        )
    return results


if __name__ == "__main__":
    build_all_processed_datasets()
