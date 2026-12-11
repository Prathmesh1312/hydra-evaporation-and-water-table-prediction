"""
HYDRA-PINN v2.0 Configuration & Reservoir Physical Registry
Contains real hydrological, bathymetric, and aquifer parameters for 4 Indian reservoirs
spanning Semi-Arid, Humid Tropical, Alpine Himalayan, and Arid climates.
"""
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCS_DIR = BASE_DIR / "docs"

for _d in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR, DOCS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ReservoirProfile:
    key: str
    name: str
    region: str
    climate_zone: str
    lat: float
    lon: float
    elevation_m: float          # Dam bed / reference elevation (m ASL)
    dead_level_m: float         # Minimum drawdown / dead storage level (m ASL)
    frl_m: float                # Full Reservoir Level (m ASL)
    max_capacity_mcm: float     # Gross storage capacity (Million Cubic Meters)
    max_area_km2: float         # Surface area at FRL (km^2)
    shape_exponent_p: float     # Hypsometric basin shape factor (V ~ h^p, A ~ h^(p-1))
    catchment_area_km2: float   # Effective runoff catchment area (km^2)
    runoff_coeff: float         # Basin SCS runoff coefficient
    aquifer_k_mday: float       # Hydraulic conductivity K (m/day) of adjacent unconfined aquifer
    aquifer_sy: float           # Specific yield Sy of unconfined aquifer (dimensionless)
    bank_length_km: float       # Effective wetted perimeter interacting with aquifer (km)
    aquifer_dist_m: float       # Observation well distance from reservoir bank (m)
    ground_elev_m: float        # Ground surface elevation at observation well (m ASL)
    daily_demand_mcm: float     # Average municipal + canal release demand (MCM/day)
    annual_pumping_m: float     # Background groundwater pumping rate (m/day equivalent)


RESERVOIRS: dict[str, ReservoirProfile] = {
    "khadakwasla": ReservoirProfile(
        key="khadakwasla",
        name="Khadakwasla Dam",
        region="Pune, Maharashtra",
        climate_zone="Semi-Arid Deccan",
        lat=18.4419,
        lon=73.7628,
        elevation_m=560.0,
        dead_level_m=566.0,
        frl_m=582.47,
        max_capacity_mcm=86.0,
        max_area_km2=14.8,
        shape_exponent_p=2.35,
        catchment_area_km2=501.8,
        runoff_coeff=0.36,
        aquifer_k_mday=4.2,       # Weathered Deccan basalt
        aquifer_sy=0.06,
        bank_length_km=18.5,
        aquifer_dist_m=350.0,
        ground_elev_m=584.5,
        daily_demand_mcm=0.52,
        annual_pumping_m=0.0045,
    ),
    "koyna": ReservoirProfile(
        key="koyna",
        name="Koyna Dam",
        region="Satara, Maharashtra",
        climate_zone="Humid Western Ghats",
        lat=17.3986,
        lon=73.7490,
        elevation_m=580.0,
        dead_level_m=609.6,
        frl_m=657.9,
        max_capacity_mcm=2797.0,
        max_area_km2=115.3,
        shape_exponent_p=2.60,
        catchment_area_km2=891.8,
        runoff_coeff=0.58,
        aquifer_k_mday=3.5,
        aquifer_sy=0.05,
        bank_length_km=72.0,
        aquifer_dist_m=450.0,
        ground_elev_m=660.0,
        daily_demand_mcm=5.8,
        annual_pumping_m=0.0025,
    ),
    "tehri": ReservoirProfile(
        key="tehri",
        name="Tehri Dam",
        region="Tehri Garhwal, Uttarakhand",
        climate_zone="Alpine Himalayan",
        lat=30.3775,
        lon=78.4800,
        elevation_m=640.0,
        dead_level_m=740.0,
        frl_m=830.0,
        max_capacity_mcm=3540.0,
        max_area_km2=52.0,
        shape_exponent_p=2.85,
        catchment_area_km2=7511.0,
        runoff_coeff=0.45,
        aquifer_k_mday=2.4,       # Fractured Himalayan phyllite/quartzite
        aquifer_sy=0.04,
        bank_length_km=65.0,
        aquifer_dist_m=500.0,
        ground_elev_m=835.0,
        daily_demand_mcm=7.2,
        annual_pumping_m=0.0018,
    ),
    "bisalpur": ReservoirProfile(
        key="bisalpur",
        name="Bisalpur Dam",
        region="Tonk, Rajasthan",
        climate_zone="Arid Semi-Desert",
        lat=25.9255,
        lon=75.4567,
        elevation_m=295.0,
        dead_level_m=303.5,
        frl_m=315.5,
        max_capacity_mcm=1095.0,
        max_area_km2=218.0,
        shape_exponent_p=2.15,    # Wide, shallow desert reservoir
        catchment_area_km2=27700.0,
        runoff_coeff=0.14,
        aquifer_k_mday=8.5,       # Alluvial / sandy loam aquifer
        aquifer_sy=0.12,
        bank_length_km=58.0,
        aquifer_dist_m=400.0,
        ground_elev_m=317.5,
        daily_demand_mcm=1.85,
        annual_pumping_m=0.0085,
    ),
    "nagarjuna_sagar": ReservoirProfile(
        key="nagarjuna_sagar",
        name="Nagarjuna Sagar Dam",
        region="Nalgonda, Telangana / AP",
        climate_zone="Tropical Savanna (Krishna)",
        lat=16.5760,
        lon=79.3125,
        elevation_m=120.0,
        dead_level_m=155.4,
        frl_m=179.8,
        max_capacity_mcm=11472.0,
        max_area_km2=285.0,
        shape_exponent_p=2.45,
        catchment_area_km2=215185.0,
        runoff_coeff=0.16,
        aquifer_k_mday=5.8,       # Fractured granitic/quartzite basin
        aquifer_sy=0.07,
        bank_length_km=95.0,
        aquifer_dist_m=420.0,
        ground_elev_m=182.0,
        daily_demand_mcm=19.5,
        annual_pumping_m=0.0062,
    ),
    "mettur": ReservoirProfile(
        key="mettur",
        name="Mettur Dam (Stanley)",
        region="Salem, Tamil Nadu",
        climate_zone="Rain-Shadow Tropical (Cauvery)",
        lat=11.8000,
        lon=77.8075,
        elevation_m=190.0,
        dead_level_m=213.4,
        frl_m=240.8,
        max_capacity_mcm=2647.0,
        max_area_km2=153.5,
        shape_exponent_p=2.30,
        catchment_area_km2=42200.0,
        runoff_coeff=0.22,
        aquifer_k_mday=6.4,       # Charnockite / gneissic weathered zone
        aquifer_sy=0.08,
        bank_length_km=64.0,
        aquifer_dist_m=380.0,
        ground_elev_m=243.5,
        daily_demand_mcm=6.8,
        annual_pumping_m=0.0072,
    ),
}

DEFAULT_RESERVOIR_KEY = "khadakwasla"
DEFAULT_START_DATE = "2000-01-01"
DEFAULT_END_DATE = "2025-12-31"
PUNE_DAILY_DEMAND_LITERS = 1.4e9  # 1,400 MLD

# Real Historical Indian Extreme Hydrological Case Studies (extracted from 26-yr ERA5)
HISTORICAL_CASES = [
    {
        "id": "maharashtra_drought_2015_16",
        "title": "2015–2016 Maharashtra Severe El Niño Drought",
        "reservoir_key": "khadakwasla",
        "start_date": "2015-03-01",
        "end_date": "2016-06-30",
        "description": "Consecutive weak monsoons and extreme pre-monsoon heatwaves drove Khadakwasla storage near critical drawdown while riparian groundwater tables dropped sharply.",
    },
    {
        "id": "pune_monsoon_flood_2019",
        "title": "2019 Western Ghats Extreme Monsoon & Dam Surge",
        "reservoir_key": "koyna",
        "start_date": "2019-06-01",
        "end_date": "2019-11-30",
        "description": "Record-breaking Western Ghats rainfall (>4,500 mm) rapidly filled Koyna Dam, reversing aquifer head gradients and triggering massive spillway discharge.",
    },
    {
        "id": "cauvery_crisis_2016_17",
        "title": "2016–2017 Cauvery Basin & Tamil Nadu Water Crisis",
        "reservoir_key": "mettur",
        "start_date": "2016-06-01",
        "end_date": "2017-08-31",
        "description": "Failure of both Southwest and Northeast monsoons left Mettur Dam severely depleted under sustained tropical evaporative demand and heavy agricultural groundwater extraction.",
    },
    {
        "id": "el_nino_heatwave_2023_24",
        "title": "2023–2024 El Niño Extreme Heatwave & Evaporative Spike",
        "reservoir_key": "bisalpur",
        "start_date": "2023-03-01",
        "end_date": "2024-07-31",
        "description": "Record spring/summer temperatures across Rajasthan pushed arid open-water evaporation at shallow Bisalpur Dam past 95% of total natural water loss.",
    },
]
