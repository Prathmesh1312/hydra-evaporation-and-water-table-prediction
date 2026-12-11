# 🌊 HYDRA-PINN v2.0: Dual-Domain Physics-Informed Deep Learning for Coupled Reservoir Evaporation, Dynamic 3D Bathymetry & Groundwater Table Forecasting

An end-to-end, research-grade **Physics-Informed Deep Learning (PINN)** and **Interactive 3D/2D Digital Twin** platform that jointly forecasts:
1. **Open-Water Reservoir Evaporation** ($E_{\text{lake}}$, mm/day) with 1D vertical thermal heat-storage lag ($G \neq 0$)
2. **Dynamic Reservoir Water Level** ($H_{\text{res}}$, m ASL) via 3D Elevation–Area–Capacity ($H\text{-}A\text{-}V$) bathymetry
3. **Adjacent Unconfined Groundwater Table Depth** ($h_{\text{gw}}$, m BGL) via Darcy–Boussinesq aquifer seepage coupling

Built from scratch as a major scientific evolution over v1, HYDRA-PINN v2.0 eliminates synthetic target leakage, resolves the $G=0$ seasonal thermal hysteresis bias, disentangles **atmospheric evaporative loss vs. subsurface aquifer seepage**, provides **distribution-free 95% Split Conformal Prediction intervals**, and validates across **4 Indian climatic regimes** over 10 years of real ECMWF ERA5 reanalysis (2016–2025, 14,612 daily records).

---

## 🔬 Key Scientific Innovations

1. **Zero-Leakage Multi-Source Real Data Pipeline (`hydra/data/ingestion.py`)**
   - Ingests 10 years (2016–2025) of real daily **ECMWF ERA5** reanalysis + live 7-day forecasts via Open-Meteo for **4 Indian reservoirs**:
     - **Khadakwasla Dam** (Pune, Maharashtra — *Semi-Arid Deccan*)
     - **Koyna Dam** (Satara, Maharashtra — *Humid Western Ghats*)
     - **Tehri Dam** (Uttarakhand — *Alpine Himalayan*)
     - **Bisalpur Dam** (Rajasthan — *Arid Semi-Desert*)
   - Strictly chronological splits: **Train (2016–2022)**, **Conformal Calibration/Val (2023)**, **Held-Out Test (2024–2025)**.

2. **Coupled Hydro-Thermodynamic Physics Engine (`hydra/physics/`)**
   - **`thermal_lake.py`**: 1D Lake Thermal Stratification & Equilibrium Temperature model (De Bruin 1982 / Finch 2001) computing dynamic water surface temperature $T_w(t)$ and heat-storage flux $G(t) \neq 0$, plus **5 classical evaporation physics benchmarks** (Finch Open-Water, FAO-56 PM, Priestley-Taylor, Dalton-Rohwer, Hargreaves-Samani).
   - **`bathymetry.py`**: Power-law 3D Elevation–Area–Capacity ($H\text{-}A\text{-}V$) hypsometry ($V \propto h^p, A \propto h^{p-1}$), satellite NDWI-equivalent surface water footprint, and 3D terrain mesh generator.
   - **`aquifer_coupling.py`**: Coupled daily reservoir mass-balance + Darcy–Boussinesq unconfined aquifer solver separating **atmospheric evaporation** from **subsurface seepage**.

3. **HYDRA-PINN Deep Learning Architecture (`hydra/models/pinn_model.py`)**
   - **Bi-LSTM + Temporal Self-Attention** over 14-day sliding windows jointly predicting $(E_{\text{lake}}, H_{\text{res}}, h_{\text{gw}})$.
   - **Composite Physics-Informed Loss**:
     $$\mathcal{L}_{\text{HYDRA-PINN}} = \mathcal{L}_{\text{data}} + \lambda_1 \mathcal{L}_{\text{energy}} + \lambda_2 \mathcal{L}_{\text{hydro\_continuity}} + \lambda_3 \mathcal{L}_{\text{mono}}$$
     where $\mathcal{L}_{\text{mono}}$ uses PyTorch `autograd` to enforce thermodynamic monotonicity ($\partial \hat{E}/\partial T \ge 0$, $\partial \hat{E}/\partial R_s \ge 0$, $\partial \hat{E}/\partial RH \le 0$).

4. **Hydrological Evaluation, Conformal UQ & Explainable AI (`hydra/models/trainer.py`)**
   - Evaluates **7 models** (HYDRA-PINN, $G=0$ Ablation, No-Physics Bi-LSTM Ablation, 1D-CNN+GRU, HistGBDT, Random Forest, Ridge) using **$R^2$, RMSE, MAE, NSE, Kling-Gupta Efficiency (KGE), Willmott's $d$, PBIAS, and Monotonicity Violation Rate (%)**.
   - **Split Conformal Prediction** for verified 80% & 95% uncertainty bands.
   - **Integrated Gradients XAI**, seasonal driver shift analysis, and 14-day temporal attention visualization.

5. **Interactive 7-Tab 3D/2D Streamlit Digital Twin (`app.py`)**
   - Live 7-Day Coupled Forecast, Interactive 3D Reservoir Bathymetry & 2D Aquifer Cross-Section, Thermal Hysteresis & 5-Physics Benchmarks, PINN Leaderboard & Ablations, XAI & Conformal UQ, 4-Dam Cross-Climate Comparison, and CMIP6 Warming & Pumping Stress Simulator.

---

## 🛠️ Project Structure

```text
hydra-evaporation-and-water-table-prediction/
├── app.py                                # 7-Tab Interactive 3D/2D Streamlit Digital Twin
├── requirements.txt                      # Python dependencies
├── hydra/
│   ├── config.py                         # Physical & hydrogeological registry for 4 Indian dams
│   ├── data/
│   │   └── ingestion.py                  # Open-Meteo ERA5 10-year archive & live 7-day forecast client
│   ├── physics/
│   │   ├── bathymetry.py                 # 3D H-A-V hypsometry & basin mesh generator
│   │   ├── thermal_lake.py               # 1D thermal storage (G != 0) + 5 classical physics models
│   │   └── aquifer_coupling.py           # Coupled reservoir mass-balance & Darcy-Boussinesq aquifer solver
│   └── models/
│       ├── metrics.py                    # R2, RMSE, NSE, KGE, Willmott d, PBIAS, Split Conformal UQ
│       ├── pinn_model.py                 # PyTorch HYDRA-PINN, CNN-GRU & Autograd Physics Loss
│       └── trainer.py                    # End-to-end training, ablations, XAI, UQ & 300-DPI figures
├── data/                                 # Cached ERA5 raw & coupled processed datasets (4 dams)
├── models/                               # Saved PyTorch bundle, leaderboards & XAI/UQ summary JSON
├── reports/figures/                      # 6 publication-grade 300-DPI figures
└── docs/                                 # Publication-ready IEEE Research Paper manuscript & PDF
```

---

## 🚀 Quick Start

```bash
# 1. Fetch 10-year ERA5 reanalysis for all 4 climatic reservoirs
python -m hydra.data.ingestion

# 2. Run coupled thermal-bathymetry-aquifer physics solver
python -m hydra.physics.aquifer_coupling

# 3. Train HYDRA-PINN, ablations, baselines, XAI, Conformal UQ & generate 6 figures
python -m hydra.models.trainer

# 4. Launch the interactive 3D/2D Digital Twin dashboard
streamlit run app.py
```
