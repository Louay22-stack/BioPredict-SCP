# 🧬 BioPredict — SCP Strain Performance Predictor

An end-to-end machine learning project built to support data-driven decision-making in Single Cell Protein (SCP) fermentation. Given 11 biological and fermentation input parameters, the model predicts 3 critical production outcomes simultaneously: **Protein Productivity**, **Total OPEX**, and **GHG Emissions**.

---

## 📁 Project Structure

| File | Description |
|---|---|
| `scp_eda_notebook.ipynb` | Exploratory data analysis, composite strain ranking & sensitivity analysis |
| `scp_modeling_notebook.ipynb` | Full ML pipeline: augmentation, model training, cross-validation, feature importance |
| `scp_predictor_app.py` | Interactive Streamlit web application |
| `strain_data.csv` | Biological kinetics per strain |
| `fermentation_data.csv` | Fermentation replicate measurements |
| `production_data.csv` | Economic & scale-up parameters |
| `environmental_data.csv` | LCA & GHG metrics |
| `comparison_data.csv` | SCP vs conventional protein benchmarks |
| `scp_model_results.csv` | Cross-validation results export |

---

## 🔬 Dataset
Kaggle dataset: *Strain Performance for Single Cell Protein (SCP)* — 6 microbial strains characterized across biological, fermentation, economic, and environmental dimensions.

---

## ⚙️ ML Pipeline
- **Data merging & cleaning** across 5 interconnected CSV files
- **Feature engineering** — substrate efficiency, growth efficiency ratios
- **Data augmentation** — 60 synthetic strains generated via ±7% biological noise
- **Models compared** — Linear Regression, Ridge, Lasso, Random Forest, Gradient Boosting
- **Validation** — Leave-One-Out CV on original 6 strains + 5-Fold CV on augmented data
- **Best model R²** — Protein Productivity: 1.000 · OPEX: 0.9999 · GHG: 0.9998

---

## 🌿 Streamlit App Features
- 11 adjustable biological & fermentation input sliders
- Real-time prediction of 3 targets
- Viability score (0–100) with color-coded rating
- Benchmark comparison against 6 reference strains
- Feature importance visualization
- Smart optimization recommendations
- Model validation (LOO) plots

---

## 🚀 How to Run
```bash
pip install streamlit scikit-learn pandas numpy matplotlib
streamlit run scp_predictor_app.py
```

> ⚠️ Make sure all 5 CSV files are in the same folder as `scp_predictor_app.py`

---

## 🎯 Prediction Targets & Benchmarks

| Target | Unit | Goal |
|---|---|---|
| Protein Productivity | g/L/h | ≥ 1.2 |
| Total OPEX | $/kg protein | ≤ 2.8 |
| GHG Emissions | kg CO₂eq/kg | ≤ 0.9 |

---

## 🛠️ Tech Stack

`Python` `Scikit-learn` `Gradient Boosting` `Streamlit` `Pandas` `NumPy` `Matplotlib` `Jupyter`

---

## ⚠️ Disclaimer
This project is built on a synthetic dataset of 6 strains for learning and demonstration purposes. Model accuracy on truly new strains depends on the availability of real biological measurements.

---

## 📄 License
Apache License 2.0 — see `LICENSE` for details.
