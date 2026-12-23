"""
affordability.py -- Stage 9: essential food-basket cost and affordability ratios.

ASSUMPTIONS (state these in the viva)
  1. The basket is a hypothetical monthly basket for a household of 6; quantities
     in config.DEFAULT_BASKET are assumptions, NOT measured consumption.
  2. Prices are PBS weekly average prices per standard unit; a month is
     approximated as one week's price x monthly quantity.
  3. Income benchmark = official minimum wage (data/reference/income_benchmarks.csv),
     chosen by the date of each weekly price. It is a floor-income benchmark,
     not the average household income, and is the same for every city.
  4. The basket is a cost-of-food indicator, not a nutritional (calorie-based)
     cost-of-diet and excludes rent, fuel, health, education.
"""
from __future__ import annotations

import pandas as pd

import config


def default_basket_frame(food: pd.DataFrame) -> pd.DataFrame:
    """Basket as an editable table: item, standard unit, monthly quantity."""
    units = food.drop_duplicates("item_number").set_index("item_number")[["item", "std_unit"]]
    rows = [{"item_number": n, "item": units.loc[n, "item"], "unit": units.loc[n, "std_unit"],
             "monthly_qty": q} for n, q in config.DEFAULT_BASKET.items() if n in units.index]
    return pd.DataFrame(rows)


def load_income_benchmarks(path=config.INCOME_FILE) -> pd.DataFrame:
    b = pd.read_csv(path, parse_dates=["effective_from", "effective_to"])
    return b


def benchmark_for_dates(dates: pd.Series, bench: pd.DataFrame) -> pd.Series:
    """Look up the monthly income benchmark in force on each date."""
    def one(d):
        m = bench[(bench["effective_from"] <= d) & (bench["effective_to"] >= d)]
        return float(m["monthly_pkr"].iloc[0]) if len(m) else float("nan")
    return dates.map(one)


def basket_costs(food: pd.DataFrame, basket: pd.DataFrame, cities: list[str]) -> pd.DataFrame:
    """Long table: date, city, item, qty, price_std, cost (qty x price)."""
    b = basket[basket["monthly_qty"] > 0]
    d = food[food["city"].isin(cities) & food["item_number"].isin(b["item_number"])]
    d = d.merge(b[["item_number", "monthly_qty"]], on="item_number")
    d["cost"] = d["monthly_qty"] * d["price_std"]
    return d[["date", "city", "item", "std_unit", "monthly_qty", "price_std", "cost"]]


def basket_totals(costs: pd.DataFrame, n_items: int) -> pd.DataFrame:
    """Total basket cost per (date, city); incomplete baskets become NaN, not under-counts."""
    g = costs.groupby(["date", "city"]).agg(total=("cost", "sum"), n=("cost", "count")).reset_index()
    g.loc[g["n"] < n_items, "total"] = float("nan")
    return g.pivot(index="date", columns="city", values="total")


def affordability_table(totals: pd.DataFrame, bench: pd.DataFrame,
                        override_income: float | None = None) -> pd.DataFrame:
    """Basket cost as % of monthly income benchmark, per date x city."""
    inc = (pd.Series(override_income, index=totals.index) if override_income
           else benchmark_for_dates(pd.Series(totals.index, index=totals.index), bench))
    return totals.div(inc, axis=0).mul(100).round(2)


def city_summary(totals: pd.DataFrame, income: pd.Series) -> pd.DataFrame:
    """Latest + average basket cost, gap vs cheapest city, ratio to income."""
    latest = totals.dropna(how="all").iloc[-1]
    first = totals.dropna(how="all").iloc[0]
    out = pd.DataFrame({"avg_cost": totals.mean(), "latest_cost": latest, "first_cost": first})
    out["change_pct"] = (out["latest_cost"] / out["first_cost"] - 1) * 100
    out["vs_cheapest_pct"] = (out["avg_cost"] / out["avg_cost"].min() - 1) * 100
    out["avg_pct_of_income"] = out["avg_cost"] / income.mean() * 100
    out["latest_pct_of_income"] = out["latest_cost"] / income.iloc[-1] * 100
    return out.round(2).reset_index().rename(columns={"index": "city"})


def contribution_table(costs: pd.DataFrame, city: str | None = None) -> pd.DataFrame:
    """Average monthly cost and % share of each commodity (optionally one city)."""
    c = costs if city is None else costs[costs["city"] == city]
    t = c.groupby("item")["cost"].mean().sort_values(ascending=False).rename("avg_monthly_cost")
    out = t.to_frame()
    out["share_pct"] = out["avg_monthly_cost"] / out["avg_monthly_cost"].sum() * 100
    return out.round(2).reset_index()


def contribution_by_city(costs: pd.DataFrame) -> pd.DataFrame:
    return costs.groupby(["city", "item"])["cost"].mean().reset_index()
