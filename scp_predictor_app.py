"""
SCP Strain Predictor — Streamlit App (Redesigned)
==================================================
Predicts:
  • Protein Productivity (g/L/h)
  • Total OPEX ($/kg protein)
  • GHG Emissions (kg CO2eq/kg protein)

How to run:
  pip install streamlit scikit-learn pandas numpy matplotlib
  streamlit run scp_predictor_app.py

Place this file in the same folder as your 5 CSV files.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneOut
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BioPredict · SCP Analyzer",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp { background: #f0f4f0; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d2818 0%, #0a2010 50%, #061a0c 100%);
    border-right: none;
    box-shadow: 4px 0 24px rgba(0,0,0,0.3);
}
section[data-testid="stSidebar"] * { color: #c8e6c9 !important; }
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stNumberInput label {
    color: #81c784 !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
}
section[data-testid="stSidebar"] input {
    background: #0a2010 !important;
    border: 1px solid #2d5a27 !important;
    color: #e8f5e9 !important;
    border-radius: 8px !important;
    font-family: 'DM Mono', monospace !important;
}
section[data-testid="stSidebar"] .stSelectbox > div > div {
    background: #0a2010 !important;
    border: 1px solid #2d5a27 !important;
    border-radius: 8px !important;
}

.main .block-container { padding: 2rem 2.5rem; max-width: 1400px; }

div[data-testid="metric-container"] {
    background: white;
    border-radius: 16px;
    padding: 20px 24px;
    box-shadow: 0 2px 16px rgba(0,80,0,0.08);
    border-left: 4px solid #2e7d32;
}
div[data-testid="metric-container"] * { color: #111111 !important; }
div[data-testid="metric-container"] [data-testid="stMetricLabel"] * {
    color: #2a5a2a !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] * {
    font-size: 22px !important;
    font-weight: 700 !important;
    color: #111111 !important;
    font-family: 'DM Mono', monospace !important;
}

.stTabs [data-baseweb="tab-list"] {
    background: white;
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 8px 20px;
    font-weight: 500;
    font-size: 13px;
    color: #5a7a5a;
}
.stTabs [aria-selected="true"] {
    background: #2e7d32 !important;
    color: white !important;
}

hr { border-color: #d4e8d4; }
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #f0f4f0; }
::-webkit-scrollbar-thumb { background: #a5c8a5; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SVG LOGO
# ─────────────────────────────────────────────────────────────────────────────
LOGO_SVG = """
<svg width="52" height="52" viewBox="0 0 52 52" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="vg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:#43a047"/>
      <stop offset="100%" style="stop-color:#1b5e20"/>
    </linearGradient>
    <linearGradient id="lg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:#81c784;stop-opacity:0.9"/>
      <stop offset="100%" style="stop-color:#2e7d32;stop-opacity:0.9"/>
    </linearGradient>
  </defs>
  <rect x="14" y="18" width="24" height="26" rx="6" fill="url(#vg)" opacity="0.95"/>
  <rect x="20" y="12" width="12" height="8"  rx="3" fill="#2e7d32"/>
  <rect x="18" y="9"  width="16" height="5"  rx="2.5" fill="#1b5e20"/>
  <circle cx="22" cy="36" r="3"   fill="white" opacity="0.22"/>
  <circle cx="30" cy="30" r="2"   fill="white" opacity="0.18"/>
  <circle cx="25" cy="26" r="1.5" fill="white" opacity="0.15"/>
  <path d="M32 8 Q44 4 42 18 Q36 14 32 8 Z" fill="url(#lg)" opacity="0.92"/>
  <line x1="32" y1="8" x2="41" y2="17" stroke="white" stroke-width="0.8" opacity="0.45"/>
  <rect x="8"  y="27" width="6" height="3" rx="1.5" fill="#388e3c" opacity="0.8"/>
  <rect x="38" y="32" width="6" height="3" rx="1.5" fill="#388e3c" opacity="0.8"/>
</svg>
"""

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
PRESETS = {
    "Strain 1": dict(mu_max=0.350, Yx_s=0.538, protein_content_pct=54.7,  Ks=0.027, m_s=0.0546, Yx_o2=0.74, substrate_efficiency=0.961, growth_efficiency=0.868, final_biomass_mean=59.23, fermentation_time_mean=47.67, heat_mean=236.87),
    "Strain 2": dict(mu_max=0.483, Yx_s=0.540, protein_content_pct=50.6,  Ks=0.291, m_s=0.0533, Yx_o2=0.58, substrate_efficiency=0.961, growth_efficiency=0.908, final_biomass_mean=76.80, fermentation_time_mean=36.00, heat_mean=296.87),
    "Strain 3": dict(mu_max=0.273, Yx_s=0.564, protein_content_pct=65.7,  Ks=0.135, m_s=0.0316, Yx_o2=0.74, substrate_efficiency=0.975, growth_efficiency=0.893, final_biomass_mean=79.87, fermentation_time_mean=37.33, heat_mean=302.10),
    "Strain 4": dict(mu_max=0.256, Yx_s=0.467, protein_content_pct=58.8,  Ks=0.125, m_s=0.0239, Yx_o2=0.53, substrate_efficiency=0.965, growth_efficiency=0.912, final_biomass_mean=67.57, fermentation_time_mean=46.00, heat_mean=278.43),
    "Strain 5": dict(mu_max=0.289, Yx_s=0.600, protein_content_pct=51.4,  Ks=0.122, m_s=0.0282, Yx_o2=0.81, substrate_efficiency=0.968, growth_efficiency=0.906, final_biomass_mean=76.80, fermentation_time_mean=48.33, heat_mean=309.63),
    "Strain 6": dict(mu_max=0.554, Yx_s=0.553, protein_content_pct=79.0,  Ks=0.154, m_s=0.0388, Yx_o2=0.74, substrate_efficiency=0.961, growth_efficiency=0.867, final_biomass_mean=92.40, fermentation_time_mean=36.33, heat_mean=369.60),
}

FEATURE_META = {
    "mu_max":                 {"label": "Max Growth Rate (µmax)",     "unit": "h⁻¹",   "min": 0.15,  "max": 0.70,  "step": 0.001,  "group": "🧬 Biological"},
    "Yx_s":                   {"label": "Biomass Yield on Substrate",  "unit": "g/g",   "min": 0.30,  "max": 0.75,  "step": 0.001,  "group": "🧬 Biological"},
    "protein_content_pct":    {"label": "Protein Content",            "unit": "%",     "min": 30.0,  "max": 90.0,  "step": 0.1,    "group": "🧬 Biological"},
    "Ks":                     {"label": "Substrate Affinity (Ks)",     "unit": "g/L",   "min": 0.01,  "max": 0.50,  "step": 0.001,  "group": "🧬 Biological"},
    "m_s":                    {"label": "Maintenance Coefficient",     "unit": "g/g/h", "min": 0.01,  "max": 0.10,  "step": 0.0001, "group": "🧬 Biological"},
    "Yx_o2":                  {"label": "Biomass Yield on O₂",         "unit": "g/g",   "min": 0.30,  "max": 1.00,  "step": 0.001,  "group": "🧬 Biological"},
    "substrate_efficiency":   {"label": "Substrate Efficiency",       "unit": "ratio", "min": 0.85,  "max": 1.00,  "step": 0.001,  "group": "⚗️ Fermentation"},
    "growth_efficiency":      {"label": "Growth Efficiency (µ/µmax)",  "unit": "ratio", "min": 0.60,  "max": 1.00,  "step": 0.001,  "group": "⚗️ Fermentation"},
    "final_biomass_mean":     {"label": "Final Biomass",              "unit": "g/L",   "min": 30.0,  "max": 150.0, "step": 0.1,    "group": "⚗️ Fermentation"},
    "fermentation_time_mean": {"label": "Fermentation Time",          "unit": "hours", "min": 20.0,  "max": 80.0,  "step": 0.1,    "group": "⚗️ Fermentation"},
    "heat_mean":              {"label": "Heat Generated",             "unit": "kcal/L","min": 100.0, "max": 600.0, "step": 0.1,    "group": "⚗️ Fermentation"},
}

TARGET_INFO = [
    ("protein_productivity_mean",     "Protein Productivity", "g/L/h",       "#2e7d32", 1.2, "≥ 1.2", True),
    ("total_opex_usd_per_kg",         "Total OPEX",           "$/kg",         "#f57f17", 2.8, "≤ 2.8", False),
    ("ghg_emissions_kg_co2eq_per_kg", "GHG Emissions",        "kg CO₂eq/kg", "#1565c0", 0.9, "≤ 0.9", False),
]

FEAT_SHORT = {
    "mu_max": "µmax", "Yx_s": "Yx/s", "protein_content_pct": "Protein %",
    "Ks": "Ks", "m_s": "ms", "Yx_o2": "Yx/O₂",
    "substrate_efficiency": "Substr. Eff.", "growth_efficiency": "Growth Eff.",
    "final_biomass_mean": "Biomass", "fermentation_time_mean": "Ferm. Time", "heat_mean": "Heat",
}

STRAIN_COLORS = ["#2e7d32","#558b2f","#00796b","#1565c0","#6a1b9a","#e65100"]


# ─────────────────────────────────────────────────────────────────────────────
# MODEL TRAINING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="⚗️  Loading data and training models...")
def load_and_train(data_dir="./"):
    strain        = pd.read_csv(data_dir + "strain_data.csv")
    fermentation  = pd.read_csv(data_dir + "fermentation_data.csv")
    production    = pd.read_csv(data_dir + "production_data.csv")
    environmental = pd.read_csv(data_dir + "environmental_data.csv")

    fermentation  = fermentation.drop(columns=["o2_limited","fermentation_mode"])
    environmental = environmental.drop(columns=["land_use_m2_per_kg_protein","eutrophication_kg_N_eq",
                                                 "substrate_emissions_component","energy_emissions_component"])
    production    = production.drop(columns=["protein_productivity_g_L_h","land_use_m2_per_kg"])

    ferm_agg = fermentation.groupby("strain_id").agg(
        mu_actual_h_mean          = ("mu_actual_h",               "mean"),
        final_biomass_mean        = ("final_biomass_g_L",          "mean"),
        protein_conc_mean         = ("protein_concentration_g_L",  "mean"),
        protein_productivity_mean = ("protein_productivity_g_L_h", "mean"),
        fermentation_time_mean    = ("fermentation_time_h",        "mean"),
        substrate_consumed_mean   = ("substrate_consumed_g_L",     "mean"),
        substrate_fed_mean        = ("substrate_total_fed_g_L",    "mean"),
        heat_mean                 = ("heat_generated_kcal_L",      "mean"),
    ).reset_index()

    master = (strain.merge(ferm_agg, on="strain_id")
                    .merge(production, on="strain_id")
                    .merge(environmental, on="strain_id"))

    master["substrate_efficiency"] = master["substrate_consumed_mean"] / master["substrate_fed_mean"]
    master["growth_efficiency"]    = master["mu_actual_h_mean"] / master["mu_max"]

    def augment(df, n=10, noise=0.07, seed=42):
        np.random.seed(seed)
        num_cols = df.select_dtypes(include="number").columns.tolist()
        rows = []
        for _, row in df.iterrows():
            for i in range(n):
                nr = row.copy()
                nr[num_cols] = row[num_cols].values * (1 + np.random.uniform(-noise, noise, len(num_cols)))
                nr["strain_id"] = f"{row['strain_id']}_aug{i+1}"
                rows.append(nr)
        return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)

    master_aug = augment(master)

    FEATURES = ["mu_max","Yx_s","protein_content_pct","Ks","m_s","Yx_o2",
                "substrate_efficiency","growth_efficiency",
                "final_biomass_mean","fermentation_time_mean","heat_mean"]
    TARGETS  = ["protein_productivity_mean","total_opex_usd_per_kg","ghg_emissions_kg_co2eq_per_kg"]

    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(master_aug[FEATURES])

    models, r2_scores = {}, {}
    for t in TARGETS:
        m = GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                       learning_rate=0.05, subsample=0.8, random_state=42)
        m.fit(X_sc, master_aug[t])
        models[t]    = m
        r2_scores[t] = round(r2_score(master_aug[t], m.predict(X_sc)), 4)

    return master, master_aug, scaler, models, FEATURES, TARGETS, r2_scores


def predict(inputs, scaler, models, features, targets):
    x    = pd.DataFrame([inputs], columns=features)
    x_sc = scaler.transform(x)
    return {t: float(models[t].predict(x_sc)[0]) for t in targets}


def composite_score(pred):
    prot = min(pred["protein_productivity_mean"] / 2.0, 1.0)
    opex = max(0, 1 - (pred["total_opex_usd_per_kg"]         - 2.0) / 2.0)
    ghg  = max(0, 1 - (pred["ghg_emissions_kg_co2eq_per_kg"] - 0.7) / 0.7)
    return round((prot * 0.40 + opex * 0.35 + ghg * 0.25) * 100)


master, master_aug, scaler, models, FEATURES, TARGETS, r2_scores = load_and_train("./")


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
MOLECULE_SVG = """
<svg width="64" height="64" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <radialGradient id="atom1" cx="50%" cy="50%" r="50%">
      <stop offset="0%" style="stop-color:#81c784"/>
      <stop offset="100%" style="stop-color:#2e7d32"/>
    </radialGradient>
    <radialGradient id="atom2" cx="50%" cy="50%" r="50%">
      <stop offset="0%" style="stop-color:#a5d6a7"/>
      <stop offset="100%" style="stop-color:#43a047"/>
    </radialGradient>
    <radialGradient id="atom3" cx="50%" cy="50%" r="50%">
      <stop offset="0%" style="stop-color:#c8e6c9"/>
      <stop offset="100%" style="stop-color:#66bb6a"/>
    </radialGradient>
  </defs>
  <!-- Bonds -->
  <line x1="32" y1="32" x2="14" y2="16" stroke="#4caf50" stroke-width="2.2" stroke-linecap="round" opacity="0.8"/>
  <line x1="32" y1="32" x2="50" y2="16" stroke="#4caf50" stroke-width="2.2" stroke-linecap="round" opacity="0.8"/>
  <line x1="32" y1="32" x2="12" y2="44" stroke="#4caf50" stroke-width="2.2" stroke-linecap="round" opacity="0.8"/>
  <line x1="32" y1="32" x2="52" y2="44" stroke="#4caf50" stroke-width="2.2" stroke-linecap="round" opacity="0.8"/>
  <line x1="32" y1="32" x2="32" y2="56" stroke="#4caf50" stroke-width="2.2" stroke-linecap="round" opacity="0.8"/>
  <!-- Secondary bonds -->
  <line x1="14" y1="16" x2="50" y2="16" stroke="#2e7d32" stroke-width="1.2" stroke-linecap="round" opacity="0.4"/>
  <line x1="12" y1="44" x2="52" y2="44" stroke="#2e7d32" stroke-width="1.2" stroke-linecap="round" opacity="0.4"/>
  <!-- Outer atoms -->
  <circle cx="14" cy="16" r="7" fill="url(#atom2)" opacity="0.95"/>
  <circle cx="50" cy="16" r="6" fill="url(#atom3)" opacity="0.95"/>
  <circle cx="12" cy="44" r="6" fill="url(#atom3)" opacity="0.95"/>
  <circle cx="52" cy="44" r="7" fill="url(#atom2)" opacity="0.95"/>
  <circle cx="32" cy="56" r="5" fill="url(#atom3)" opacity="0.90"/>
  <!-- Center atom (largest) -->
  <circle cx="32" cy="32" r="10" fill="url(#atom1)" opacity="1"/>
  <!-- Atom labels -->
  <text x="14" y="20" text-anchor="middle" fill="white" font-size="6" font-weight="700" font-family="sans-serif">N</text>
  <text x="50" y="20" text-anchor="middle" fill="white" font-size="5.5" font-weight="700" font-family="sans-serif">C</text>
  <text x="12" y="48" text-anchor="middle" fill="white" font-size="5.5" font-weight="700" font-family="sans-serif">O</text>
  <text x="52" y="48" text-anchor="middle" fill="white" font-size="6" font-weight="700" font-family="sans-serif">N</text>
  <text x="32" y="60" text-anchor="middle" fill="white" font-size="5" font-weight="700" font-family="sans-serif">H</text>
  <text x="32" y="36" text-anchor="middle" fill="white" font-size="7" font-weight="800" font-family="sans-serif">AA</text>
</svg>
"""

with st.sidebar:
    # Brand + Set Parameters header
    st.markdown("""
    <div style="padding:16px 0 6px;">
        <div style="font-size:32px;font-weight:900;color:#e8f5e9;
                    letter-spacing:-0.03em;line-height:1.1;">BioPredict</div>
        <div style="font-size:13px;color:#4caf50;letter-spacing:0.14em;
                    text-transform:uppercase;font-weight:600;margin-top:4px;">SCP Analyzer</div>
    </div>
    <div style="height:1px;background:linear-gradient(90deg,#2d5a27,transparent);
                margin:10px 0 14px;"></div>
    <div style="padding:12px 16px;
                background:linear-gradient(90deg,#1a3d1a,#0d2818);
                border-left:3px solid #4caf50;border-radius:0 10px 10px 0;">
        <div style="font-size:15px;font-weight:700;color:#e8f5e9;
                    letter-spacing:0.03em;margin-bottom:6px;">⚙️ Set Parameters</div>
        <div style="font-size:12px;color:#81c784;line-height:1.6;">
            Adjust the biological and fermentation inputs below to predict your strain's performance
        </div>
    </div>
    <div style="height:1px;background:linear-gradient(90deg,#2d5a27,transparent);
                margin:14px 0 6px;"></div>
    """, unsafe_allow_html=True)

    st.markdown("""<div style="font-size:10px;color:#66bb6a;letter-spacing:0.12em;
                               text-transform:uppercase;font-weight:600;margin-bottom:6px;">
                   Load Strain Preset</div>""", unsafe_allow_html=True)
    preset_choice = st.selectbox("", ["— Enter custom values —"] + list(PRESETS.keys()),
                                 label_visibility="collapsed")
    preset_vals = PRESETS.get(preset_choice, None)

    input_values = {}
    for group in ["🧬 Biological", "⚗️ Fermentation"]:
        st.markdown(f"""<div style="font-size:10px;color:#66bb6a;letter-spacing:0.12em;
                                    text-transform:uppercase;font-weight:600;
                                    margin-top:16px;margin-bottom:8px;
                                    border-top:1px solid #1a3d1a;padding-top:14px;">{group}</div>""",
                    unsafe_allow_html=True)
        for feat in [f for f in FEATURES if FEATURE_META[f]["group"] == group]:
            meta    = FEATURE_META[feat]
            default = float(np.clip(
                preset_vals[feat] if preset_vals else master[feat].mean(),
                meta["min"], meta["max"]
            ))
            input_values[feat] = st.number_input(
                label=f"{meta['label']} ({meta['unit']})",
                min_value=float(meta["min"]), max_value=float(meta["max"]),
                value=default, step=float(meta["step"]), format="%.4f",
                key=f"inp_{feat}",
                help=f"Valid range: {meta['min']} – {meta['max']} {meta['unit']}",
            )

    st.markdown("""<div style="height:1px;background:linear-gradient(90deg,#2d5a27,transparent);
                               margin:20px 0 14px;"></div>""", unsafe_allow_html=True)
    st.markdown("""<div style="font-size:10px;color:#66bb6a;letter-spacing:0.1em;
                               text-transform:uppercase;font-weight:600;margin-bottom:8px;">
                   Model R² Scores</div>""", unsafe_allow_html=True)
    labels_short = ["Protein Prod.", "Total OPEX", "GHG Emissions"]
    for label, (t, r2) in zip(labels_short, r2_scores.items()):
        st.markdown(f"""
        <div style="margin-bottom:10px;">
            <div style="display:flex;justify-content:space-between;font-size:10px;
                        color:#a5d6a7;margin-bottom:3px;">
                <span>{label}</span>
                <span style="color:#66bb6a;font-weight:600;">R² {r2}</span>
            </div>
            <div style="background:#0a2010;border-radius:4px;height:4px;">
                <div style="width:{int(r2*100)}%;background:linear-gradient(90deg,#43a047,#81c784);
                            border-radius:4px;height:100%;"></div>
            </div>
        </div>""", unsafe_allow_html=True)
    st.markdown("""<div style="font-size:9px;color:#2d5a27;margin-top:8px;text-align:center;">
                   Gradient Boosting · n=66 augmented samples</div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN — HEADER
# ─────────────────────────────────────────────────────────────────────────────
c_logo, c_title = st.columns([0.09, 0.91])
with c_logo:
    st.markdown(LOGO_SVG.replace('width="52" height="52"', 'width="72" height="72"').replace('viewBox="0 0 52 52"', 'viewBox="0 0 52 52"'), unsafe_allow_html=True)
with c_title:
    st.markdown("""
    <div style="padding-top:4px;">
        <span style="font-size:38px;font-weight:900;color:#1a3a1a;letter-spacing:-0.03em;">BioPredict</span>
        <span style="font-size:16px;color:#4caf50;font-weight:600;margin-left:14px;letter-spacing:0.04em;">
            Single Cell Protein Performance Analyzer
        </span>
        <div style="font-size:13px;color:#7a9a7a;margin-top:4px;">
            Predict protein productivity, production cost, and environmental impact from strain parameters
        </div>
    </div>""", unsafe_allow_html=True)

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION & SCORE
# ─────────────────────────────────────────────────────────────────────────────
input_arr = [input_values[f] for f in FEATURES]
pred      = predict(input_arr, scaler, models, FEATURES, TARGETS)
score     = composite_score(pred)

if score >= 80:   sc, sl, sbg, sbd = "#2e7d32","Excellent","#e8f5e9","#a5d6a7"
elif score >= 60: sc, sl, sbg, sbd = "#558b2f","Good",     "#f1f8e9","#c5e1a5"
elif score >= 40: sc, sl, sbg, sbd = "#f57f17","Moderate", "#fff8e1","#ffe082"
else:             sc, sl, sbg, sbd = "#c62828","Poor",     "#ffebee","#ef9a9a"

prot_val = pred["protein_productivity_mean"]
opex_val = pred["total_opex_usd_per_kg"]
ghg_val  = pred["ghg_emissions_kg_co2eq_per_kg"]

col_sc, col_m1, col_m2, col_m3 = st.columns([1.1, 1, 1, 1])

with col_sc:
    st.markdown(f"""
    <div style="background:{sbg};border:2px solid {sbd};border-radius:20px;
                padding:24px 20px;text-align:center;
                box-shadow:0 4px 20px rgba(0,80,0,0.1);height:100%;">
        <div style="font-size:10px;color:#5a7a5a;letter-spacing:0.14em;
                    text-transform:uppercase;font-weight:600;margin-bottom:6px;">Viability Score</div>
        <div style="font-size:68px;font-weight:900;color:{sc};
                    line-height:1;font-family:'DM Mono',monospace;">{score}</div>
        <div style="display:inline-block;margin-top:8px;padding:5px 18px;
                    background:{sc};color:white;border-radius:20px;
                    font-size:11px;font-weight:700;letter-spacing:0.08em;">{sl.upper()}</div>
        <div style="font-size:10px;color:#7a9a7a;margin-top:12px;line-height:1.8;">
            40% Productivity · 35% Cost · 25% GHG
        </div>
    </div>""", unsafe_allow_html=True)

def metric_card(col, icon, title, value, unit, on_target, good_msg, bad_msg):
    color = "#2e7d32" if on_target else "#c62828"
    bg    = "#e8f5e9" if on_target else "#ffebee"
    badge_bg = "#2e7d32" if on_target else "#c62828"
    delta_txt = good_msg if on_target else bad_msg
    delta_icon = "✓" if on_target else "✗"
    with col:
        st.markdown(f"""
        <div style="background:white; border-radius:16px; padding:20px 22px;
                    box-shadow:0 2px 16px rgba(0,80,0,0.08);
                    border-left:5px solid {color}; height:100%;">
            <div style="font-size:10px; font-weight:700; color:#3a5a3a;
                        letter-spacing:0.08em; text-transform:uppercase;
                        margin-bottom:8px;">{icon} {title}</div>
            <div style="font-size:26px; font-weight:800; color:#111111;
                        font-family:'DM Mono',monospace; margin-bottom:6px;
                        line-height:1.1;">{value}</div>
            <div style="font-size:11px; color:#555555; margin-bottom:8px;">{unit}</div>
            <div style="display:inline-block; padding:3px 12px; border-radius:12px;
                        background:{badge_bg}; color:white;
                        font-size:10px; font-weight:700;">
                {delta_icon} {delta_txt}
            </div>
        </div>
        """, unsafe_allow_html=True)

metric_card(col_m1, "🌿", "Protein Productivity",
            f"{prot_val:.4f}", "g/L/h",
            prot_val >= 1.2, "On target", "Below 1.2 g/L/h")
metric_card(col_m2, "💰", "Total OPEX",
            f"{opex_val:.4f}", "$/kg protein",
            opex_val <= 2.8, "On target", "Above 2.8 $/kg")
metric_card(col_m3, "🌍", "GHG Emissions",
            f"{ghg_val:.4f}", "kg CO₂eq / kg",
            ghg_val  <= 0.9, "On target", "Above 0.9 kg CO₂eq")

# Smart tips
st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
tips = []
if prot_val < 1.2: tips.append(("🌿", "Increase **µmax** or **protein content (%)** to boost protein productivity above 1.2 g/L/h."))
if opex_val > 2.8: tips.append(("💰", "Reduce **Ks** or **maintenance coefficient** to bring operating cost below $2.8/kg."))
if ghg_val  > 0.9: tips.append(("🌍", "Improve **substrate efficiency** or reduce **heat generation** to cut GHG below 0.9 kg CO₂eq/kg."))
if not tips:       tips.append(("✅", "All targets met! This strain profile is commercially and environmentally viable."))

for icon, tip in tips:
    good = icon == "✅"
    st.markdown(f"""
    <div style="background:{'#e8f5e9' if good else '#fff8e1'};
                border-left:4px solid {'#a5d6a7' if good else '#ffe082'};
                border-radius:0 10px 10px 0;padding:10px 16px;
                font-size:13px;color:#2a4a2a;margin-bottom:6px;">
        {icon} {tip}
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
tab1, tab2, tab3 = st.tabs(["📊  Benchmark vs Known Strains",
                             "🌱  Feature Importance",
                             "📈  Model Validation (LOO)"])

plt.rcParams.update({
    "figure.facecolor":"white","axes.facecolor":"#f8faf8",
    "axes.edgecolor":"#d4e8d4","axes.labelcolor":"#3a5a3a",
    "xtick.color":"#3a5a3a","ytick.color":"#3a5a3a",
    "grid.color":"#e0ede0","grid.linewidth":0.6,
    "text.color":"#1a3a1a","font.family":"sans-serif",
})

# ── Tab 1 ─────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown('<h4 style="color:#111111;font-weight:700;">How does your strain compare to the 6 reference strains?</h4>', unsafe_allow_html=True)
    rows = []
    for sid, pv in PRESETS.items():
        p = predict([pv[f] for f in FEATURES], scaler, models, FEATURES, TARGETS)
        p["strain"] = sid
        rows.append(p)
    cur = dict(pred); cur["strain"] = "⭐  Your Input"
    pred_df = pd.concat([pd.DataFrame(rows), pd.DataFrame([cur])], ignore_index=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.patch.set_facecolor("white")
    for ax, (tcol, tlabel, tunit, tcolor, tref, tref_lbl, _) in zip(axes, TARGET_INFO):
        colors = [tcolor if s == "⭐  Your Input" else "#c8e6c9" for s in pred_df["strain"]]
        edges  = [tcolor if s == "⭐  Your Input" else "#81c784" for s in pred_df["strain"]]
        ax.barh(pred_df["strain"], pred_df[tcol], color=colors, edgecolor=edges, linewidth=0.8, height=0.6)
        ax.axvline(tref, color="#c62828", linewidth=1.2, linestyle="--", alpha=0.7, label=f"Target {tref_lbl}")
        ax.set_title(f"{tlabel} ({tunit})", fontsize=10, fontweight="600", color="#1a3a1a", pad=10)
        ax.set_xlabel(tunit, fontsize=8)
        ax.legend(fontsize=7, framealpha=0.8)
        ax.grid(axis="x", alpha=0.4)
        for bar in ax.patches:
            w = bar.get_width()
            ax.text(w + pred_df[tcol].max()*0.01, bar.get_y()+bar.get_height()/2,
                    f"{w:.3f}", va="center", fontsize=7)
    plt.tight_layout(pad=2)
    st.pyplot(fig); plt.close()

# ── Tab 2 ─────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<h4 style="color:#111111;font-weight:700;">Which biological parameters drive each prediction?</h4>', unsafe_allow_html=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.patch.set_facecolor("white")
    for ax, (tcol, tlabel, _, tcolor, *__) in zip(axes, TARGET_INFO):
        fi = pd.Series(models[tcol].feature_importances_,
                       index=[FEAT_SHORT[f] for f in FEATURES]).sort_values(ascending=True)
        colors = [tcolor if v >= 0.15 else "#81c784" if v >= 0.05 else "#c8e6c9" for v in fi.values]
        fi.plot(kind="barh", ax=ax, color=colors, edgecolor="white", linewidth=0.5)
        ax.axvline(0.05, color="#aaa", linestyle="--", linewidth=0.8, alpha=0.6, label="5% threshold")
        ax.set_title(tlabel, fontsize=10, fontweight="600", color="#1a3a1a", pad=10)
        ax.set_xlabel("Importance Score", fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(axis="x", alpha=0.4)
        for i, val in enumerate(fi.values):
            ax.text(val+0.003, i, f"{val:.3f}", va="center", fontsize=7)
    plt.tight_layout(pad=2)
    st.pyplot(fig); plt.close()

    st.markdown('<p style="color:#111111;font-weight:700;font-size:15px;">Top 3 key drivers per target:</p>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    for col, (tcol, tlabel, *_) in zip([c1, c2, c3], TARGET_INFO):
        fi = pd.Series(models[tcol].feature_importances_, index=FEATURES).sort_values(ascending=False)
        with col:
            st.markdown(f"""<div style="background:white;border-radius:12px;padding:16px;
                                        box-shadow:0 2px 12px rgba(0,80,0,0.08);
                                        border-top:3px solid #2e7d32;">
                            <div style="font-size:11px;font-weight:700;color:#1a3a1a;margin-bottom:10px;">
                            {tlabel}</div>""", unsafe_allow_html=True)
            for feat, imp in fi.head(3).items():
                st.markdown(f"""
                <div style="margin-bottom:8px;">
                    <div style="display:flex;justify-content:space-between;font-size:11px;color:#3a5a3a;margin-bottom:3px;">
                        <span>{FEAT_SHORT[feat]}</span>
                        <span style="font-weight:600;color:#2e7d32;">{imp*100:.1f}%</span>
                    </div>
                    <div style="background:#e8f5e9;border-radius:4px;height:5px;">
                        <div style="width:{min(int(imp*300),100)}%;background:linear-gradient(90deg,#43a047,#81c784);
                                    border-radius:4px;height:100%;"></div>
                    </div>
                </div>""", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

# ── Tab 3 ─────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<h4 style="color:#111111;font-weight:700;">Leave-One-Out validation on the 6 original reference strains</h4>', unsafe_allow_html=True)
    X_orig = master[FEATURES]
    sids   = master["strain_id"].tolist()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.patch.set_facecolor("white")

    for ax, (tcol, tlabel, tunit, tcolor, *_) in zip(axes, TARGET_INFO):
        y_true, y_pred_loo = [], []
        for train_idx, test_idx in LeaveOneOut().split(X_orig):
            sc_tmp  = StandardScaler()
            Xtr     = sc_tmp.fit_transform(X_orig.iloc[train_idx])
            Xte     = sc_tmp.transform(X_orig.iloc[test_idx])
            m_tmp   = GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                                 learning_rate=0.05, subsample=0.8, random_state=42)
            m_tmp.fit(Xtr, master[tcol].iloc[train_idx])
            y_pred_loo.append(m_tmp.predict(Xte)[0])
            y_true.append(master[tcol].iloc[test_idx[0]])

        r2_loo = r2_score(y_true, y_pred_loo)
        mn = min(min(y_true), min(y_pred_loo)) * 0.95
        mx = max(max(y_true), max(y_pred_loo)) * 1.05
        ax.plot([mn, mx], [mn, mx], "--", color="#aaa", linewidth=1.2, alpha=0.6, label="Perfect fit")
        for yt, yp, sid, c in zip(y_true, y_pred_loo, sids, STRAIN_COLORS):
            ax.scatter(yt, yp, color=c, s=110, zorder=3, edgecolors="white", linewidth=1.2)
            ax.annotate(sid.replace("Strain_","S"), (yt, yp),
                        textcoords="offset points", xytext=(6,3), fontsize=8)
        r2c = "#2e7d32" if r2_loo > 0.5 else "#f57f17" if r2_loo > 0 else "#c62828"
        ax.set_title(f"{tlabel}\nLOO R² = {r2_loo:.3f}", fontsize=10,
                     fontweight="600", color=r2c, pad=10)
        ax.set_xlabel("Actual Value", fontsize=8)
        ax.set_ylabel("Predicted Value", fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.4)
        ax.set_xlim(mn, mx); ax.set_ylim(mn, mx)

    plt.tight_layout(pad=2)
    st.pyplot(fig); plt.close()

    st.markdown("""
    <div style="background:#e8f5e9;border-left:4px solid #43a047;border-radius:0 12px 12px 0;
                padding:14px 18px;font-size:13px;color:#1a3a1a;margin-top:10px;">
        <strong>ℹ️ About LOO validation:</strong> With only 6 reference strains, removing one removes
        17% of training data — so LOO R² is a strict, honest test. Collecting more real strain
        measurements will significantly improve generalization performance.
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center;padding:16px;color:#7a9a7a;font-size:11px;
            border-top:1px solid #d4e8d4;margin-top:10px;">
    BioPredict · SCP Strain Analyzer &nbsp;|&nbsp; Gradient Boosting Regressor &nbsp;|&nbsp;
    Augmented dataset (n=66) &nbsp;|&nbsp; For research & educational purposes only
</div>""", unsafe_allow_html=True)
