"""report.py -- builds the downloadable Markdown report from REAL computed results."""
from __future__ import annotations

import pandas as pd

import config


def build_report(quality: dict, city_rank: pd.DataFrame, anova_tbl: pd.DataFrame, exp, basket_summary: pd.DataFrame,
                 date_range: tuple, cities: list[str], wfp_status: str) -> str:
    m = exp.metrics
    best_ml = m[m["type"] == "ML model"].sort_values("RMSE").iloc[0]
    naive = m[m["model"] == "Naive (last week)"].iloc[0]
    beats = best_ml["RMSE"] < naive["RMSE"]
    L = []
    L.append("# Food Price Prediction and Affordability Analysis in Pakistan - Auto-generated Report\n")
    L.append(f"*Data: PBS Weekly SPI, {date_range[0]:%d %b %Y} to {date_range[1]:%d %b %Y}. "
             f"Cities compared: {', '.join(cities)}.*\n")
    L.append("## 1. Data and cleaning\n")
    L.append(f"- Raw rows: {quality['raw_rows']:,}; cleaned city-item-week rows: {quality['clean_rows']:,}.")
    L.append(f"- {quality['n_cities']} cities, {quality['n_items']} items, {quality['n_weeks']} weekly snapshots.")
    for s in quality["steps"]:
        L.append(f"- {s['step']}: {s['rows_affected']:,} rows affected.")
    L.append(f"- WFP integration status: {wfp_status}\n")
    L.append("## 2. Five-city price comparison\n")
    L.append(city_rank.head(15).to_markdown(index=False))
    L.append("\n## 3. ANOVA (city differences, Holm-corrected)\n")
    L.append(f"{int(anova_tbl['significant_after_holm'].sum())} of {len(anova_tbl)} commodities show a statistically "
             f"significant city difference at alpha = {config.ALPHA}.\n")
    L.append(anova_tbl.head(10).to_markdown(index=False))
    L.append("\n## 4. Machine-learning results (held-out last 20% of weeks)\n")
    L.append(f"Target formulation: `{exp.target_mode}`.\n")
    L.append(m.to_markdown(index=False))
    L.append(f"\nBest ML model by RMSE: **{best_ml['model']}** (RMSE {best_ml['RMSE']:.2f}, MAE {best_ml['MAE']:.2f}). "
             f"Naive baseline RMSE: {naive['RMSE']:.2f}. "
             + ("The best ML model beat the naive baseline." if beats else
                "**The best ML model did NOT beat the naive 'last week' baseline** - see limitations."))
    L.append("\n## 5. Food-basket affordability\n")
    L.append(basket_summary.to_markdown(index=False))
    L.append("\n## 6. Limitations\n")
    L += ["- Only ~8 months of weekly data: seasonality cannot be learned.",
          "- About 70% of weekly prices are unchanged from the previous week, which makes the naive baseline hard to beat.",
          "- Pooled R2 is inflated by differences between commodities; use MAE/RMSE/MAPE and per-commodity errors.",
          "- Basket quantities are assumptions; income benchmark is the minimum wage, not average income.",
          "- Cities are not a random sample of Pakistan; results do not represent rural areas."]
    return "\n".join(L)
