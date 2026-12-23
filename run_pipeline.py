"""
run_pipeline.py -- runs the whole project WITHOUT the web interface:
    python run_pipeline.py
Produces cleaned datasets (data/processed/), result tables and the Tableau-ready
files (tableau/data/). Useful for the notebook, for GitHub, and for the viva.
"""
import pandas as pd

import affordability as af
import analysis as an
import config
import data_processing as dp
import models as ml


def main():
    clean, quality = dp.clean_pbs(dp.load_pbs_raw())
    dp.save_processed(clean)
    food = dp.food_subset(clean, config.CITIES)
    out = config.TABLEAU_DIR / "data"; out.mkdir(parents=True, exist_ok=True)
    proc = config.PROCESSED_DIR

    print("Cleaning log"); print(pd.DataFrame(quality["steps"])[["step", "rows_affected"]].to_string(index=False))

    # ---- EDA / city comparison
    avg = an.average_price_table(food, config.CITIES)
    an.city_ranking(avg).to_csv(proc / "city_ranking.csv", index=False)
    an.anova_all_items(food, config.CITIES).to_csv(proc / "anova_all_commodities.csv", index=False)

    # ---- models (both target formulations, reported side by side)
    frame = ml.build_model_frame(food)
    for mode in ("change", "level"):
        res = ml.run_experiment(frame, mode)
        res.metrics.to_csv(proc / f"model_metrics_{mode}.csv", index=False)
        res.cv_table.to_csv(proc / f"cv_results_{mode}.csv", index=False)
        print(f"\nTest metrics ({mode} target)"); print(res.metrics.to_string(index=False))
        if mode == "change":
            res_change = res
            res.predictions.to_csv(proc / "test_predictions.csv", index=False)
            final = ml.refit_on_all(frame, res)
            fcs = [ml.forecast_series(food, final, res, c, i, 4, "Random Forest").assign(city=c, item=i)
                   for c in config.CITIES for i in sorted(frame["item"].unique())
                   if len(food[(food.city == c) & (food["item"] == i)].dropna(subset=["price_std"])) >= 3]
            fc = pd.concat(fcs); fc.to_csv(proc / "forecasts_next_4_weeks.csv", index=False)
            fc_t = fc.rename(columns={"forecast": "price_std"}).assign(kind="Forecast")
            tab_fc = fc_t[["date", "city", "item", "price_std", "low_80", "high_80", "kind"]]

    # ---- affordability
    basket = af.default_basket_frame(food); bench = af.load_income_benchmarks()
    costs = af.basket_costs(food, basket, config.CITIES)
    totals = af.basket_totals(costs, len(basket))
    aff = af.affordability_table(totals, bench)
    costs.to_csv(proc / "basket_costs_long.csv", index=False)

    # ---- Tableau-ready tables (long format, one row per observation)
    cols = ["date", "city", "item", "category", "std_unit", "price_std", "weekly_change", "is_large_jump"]
    food[cols].assign(region=food["city"].map(config.CITY_REGION), kind="Observed").to_csv(out / "tableau_prices.csv", index=False)
    pd.concat([res_change.predictions.assign(kind="Test prediction (Random Forest)")
               .rename(columns={"Random Forest": "predicted", "target": "actual"})[["date", "city", "item", "actual", "predicted", "kind"]],
               ]).to_csv(out / "tableau_test_predictions.csv", index=False)
    tab_fc.to_csv(out / "tableau_forecasts.csv", index=False)
    costs.to_csv(out / "tableau_basket_costs.csv", index=False)
    (totals.stack().rename("basket_cost_pkr").reset_index()
        .merge(aff.stack().rename("pct_of_min_wage").reset_index(), on=["date", "city"])
        .to_csv(out / "tableau_affordability.csv", index=False))
    an.city_ranking(avg).to_csv(out / "tableau_city_ranking.csv", index=False)
    print("\nDone. Files written to data/processed/ and tableau/data/")


if __name__ == "__main__":
    main()
