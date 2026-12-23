# Food Price Prediction and Affordability Analysis in Pakistan
CSL-487 Introduction to Data Science Lab - BS (CS)-6B, Fall 2026

An interactive Streamlit application **plus** the notebook and Tableau deliverables required by the proposal.

## 1. VS Code setup (Windows / macOS / Linux)
1. Install **Python 3.10+** (python.org; on Windows tick *Add Python to PATH*) and **VS Code** with the *Python* extension.
2. `File > Open Folder...` and choose this `food_price_project` folder.
3. Open the terminal: `Terminal > New Terminal`, then create a virtual environment:

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```
4. `Ctrl+Shift+P > Python: Select Interpreter` -> choose the `.venv` one.
5. Install packages: `pip install -r requirements.txt`

## 2. Run
```bash
streamlit run app.py          # opens http://localhost:8501
python run_pipeline.py        # headless: regenerates data/processed/ and tableau/data/
python tests/test_core.py     # 8 correctness tests (or: python -m pytest tests -q)
```
Or press **F5** in VS Code and pick *Streamlit: app.py* (uses `.vscode/launch.json`).
The first visit to **Price Prediction** trains the models (~20 s); results are cached afterwards.

## 3. Project structure
| File | Purpose |
|---|---|
| `config.py` | Cities, commodity metadata, basket quantities, split ratio, alpha - every assumption in one place |
| `data_processing.py` | Cleaning, unit standardisation, outlier flags, WFP loader + honest compatibility check |
| `analysis.py` | Descriptive stats, city comparison, ANOVA, t-tests, Pearson, plain-language interpretation |
| `models.py` | Feature engineering, time split, time-series CV, 3 regressors, baselines, forecasting |
| `affordability.py` | Basket cost, income benchmarks, affordability ratios |
| `visualizations.py` | All Plotly / Matplotlib / Seaborn charts |
| `report.py` | Builds the downloadable report from real results |
| `app.py` | Streamlit UI (9 pages) - no analysis logic inside |
| `run_pipeline.py` | Runs everything without the UI and writes output files |
| `notebooks/food_price_analysis.ipynb` | Executed analysis notebook (proposal deliverable) |
| `tableau/` | Tableau-ready CSVs + step-by-step build guide |
| `tests/` | Unit tests + headless test of every app page |
| `docs/VIVA_GUIDE.md` | Module-by-module explanation and viva Q&A |
| `data/raw` `data/reference` `data/processed` | PBS file, income benchmarks, generated outputs |

## 4. Data and honest status of requirements
* **PBS (provided):** 91,035 rows, 17 cities, 52 items, 35 weekly snapshots, 23 Oct 2025 - 2 Jul 2026.
* **WFP (NOT provided):** no WFP file was supplied and the build environment cannot reach data.humdata.org. Download the Pakistan food-price CSV
  from HDX, save it as `data/raw/wfp_pakistan_food_prices.csv` (or upload it on the *Data & Quality* page). The code then reports date/city/commodity/unit
  overlap and merges only genuinely matching city-commodity-month records. **The WFP parser was tested only on a synthetic format fixture, not on the real file** -
  check the *Data & Quality* page after adding it and adjust `WFP_TO_PBS_RULES` if commodity names differ. WFP data usually ends before PBS's Oct 2025 start; if so
  there is no overlap and the app says the sources are kept separate.
* **Income benchmark:** federal minimum wage Rs 37,000 (FY2025-26) and Rs 40,700 (FY2026-27, announced in the 12 June 2026 budget speech, per press reports).
  Verify against the official notification and edit `data/reference/income_benchmarks.csv` before citing. Provincial wages may differ.
* **Tableau:** a `.twbx` cannot be generated outside Tableau. `tableau/TABLEAU_GUIDE.md` explains how to build it from the supplied CSVs.

## 5. Five cities
Karachi (Sindh), Lahore (Punjab), Islamabad (ICT), Peshawar (KP), Quetta (Balochistan): one major city per region, all with 100% complete data
for the basket. (Lahore lacks IRRI rice, so the basket uses Basmati broken rice.)

## 6. Key findings (from the delivered run - re-run to confirm)
* 26 of 29 commodities differ significantly between the five cities (one-way ANOVA, Holm-corrected, alpha 0.05).
* Lahore has the cheapest basket, Islamabad the dearest; the basket costs about 55-68% of the minimum wage on average depending on city.
* **No ML model beat the naive "same as last week" baseline on the held-out weeks** (best RMSE 15.9 vs naive 15.8; Random Forest MAE 5.22 vs naive 4.75).
  About 70% of weekly prices never change, history is only ~8 months, and tomato prices spiked in the final test week. This is reported, not hidden.
* Pooled R2 is about 0.999 for all methods because the table mixes cheap and expensive commodities; use MAE/RMSE/MAPE and `R2_change`.
