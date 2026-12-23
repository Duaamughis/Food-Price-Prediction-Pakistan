"""
analysis.py -- Stage 4-5: descriptive statistics, city comparison, hypothesis tests.

Every function takes the CLEANED food table and returns plain DataFrames or
dictionaries (no plotting here), so results can be shown in the app, exported,
and tested independently.

Statistical vocabulary used (useful for the viva)
  H0 / H1    null / alternative hypothesis
  p-value    probability of data this extreme if H0 were true; p < alpha => reject H0
  eta^2      ANOVA effect size: share of price variance explained by the city
  Cohen's d  t-test effect size: size of a difference in standard deviations
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats

import config

PRICE = "price_std"       # price per STANDARD unit (kg / litre / dozen / piece)


# ======================================================= descriptive tables ==
def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Per-commodity descriptive statistics over all selected cities/weeks."""
    g = df.groupby(["category", "item", "std_unit"])[PRICE]
    out = g.agg(observations="count", mean="mean", median="median", std="std",
                minimum="min", maximum="max").reset_index()
    out["cv_percent"] = out["std"] / out["mean"] * 100       # coefficient of variation
    return out.round(2)


def average_price_table(df: pd.DataFrame, cities: list[str]) -> pd.DataFrame:
    """Rows = commodity, columns = city, values = mean price per standard unit."""
    t = df.pivot_table(index="item", columns="city", values=PRICE, aggfunc="mean")
    return t.reindex(columns=[c for c in cities if c in t.columns])


def city_ranking(avg_table: pd.DataFrame) -> pd.DataFrame:
    """Cheapest / most expensive city per commodity and the gap between them."""
    t = avg_table.dropna(how="all")
    out = pd.DataFrame({
        "cheapest_city": t.idxmin(axis=1), "cheapest_price": t.min(axis=1),
        "dearest_city": t.idxmax(axis=1), "dearest_price": t.max(axis=1),
    })
    out["gap_pkr"] = out["dearest_price"] - out["cheapest_price"]
    out["gap_percent"] = out["gap_pkr"] / out["cheapest_price"] * 100
    return out.round(2).reset_index()


def percent_difference_table(avg_table: pd.DataFrame, reference: str = "mean") -> pd.DataFrame:
    """
    % difference of every city's average price from a reference.
      reference = "mean"      -> five-city average
      reference = "cheapest"  -> the cheapest city for that commodity
      reference = <city name> -> that city
    """
    if reference == "mean":
        base = avg_table.mean(axis=1)
    elif reference == "cheapest":
        base = avg_table.min(axis=1)
    else:
        base = avg_table[reference]
    return avg_table.sub(base, axis=0).div(base, axis=0).mul(100).round(2)


def city_price_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Relative price level of each city (100 = five-city average), per week.
    Method: for each (week, commodity) divide a city's price by the mean of the
    cities, then average over commodities. Removes the problem that wheat flour
    (PKR 120/kg) and mutton (PKR 2000+/kg) have very different scales.
    """
    d = df.dropna(subset=[PRICE]).copy()
    d["rel"] = d[PRICE] / d.groupby(["date", "item"])[PRICE].transform("mean") * 100
    return d.groupby(["date", "city"])["rel"].mean().unstack("city").round(2)


def weekly_wide(df: pd.DataFrame, item: str) -> pd.DataFrame:
    """Date x city matrix of prices for one commodity."""
    return (df[df["item"] == item].pivot_table(index="date", columns="city", values=PRICE)
              .sort_index())


def price_change_summary(df: pd.DataFrame) -> pd.DataFrame:
    """First-week vs last-week price per commodity (averaged over cities)."""
    first, last = df["date"].min(), df["date"].max()
    a = df[df["date"] == first].groupby("item")[PRICE].mean().rename("first_week")
    b = df[df["date"] == last].groupby("item")[PRICE].mean().rename("last_week")
    out = pd.concat([a, b], axis=1).dropna()
    out["change_percent"] = (out["last_week"] / out["first_week"] - 1) * 100
    return out.round(2).sort_values("change_percent", ascending=False).reset_index()


# =========================================================== hypothesis tests =
def holm_adjust(pvals: list[float]) -> list[float]:
    """Holm step-down correction for running many tests at once."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def anova_cities(df: pd.DataFrame, item: str, cities: list[str]) -> dict:
    """
    One-way ANOVA: do the cities have the same mean weekly price for `item`?
      H0: all city means are equal.   H1: at least one city mean differs.
    Also returns Kruskal-Wallis (non-parametric check), eta^2 and Tukey HSD
    pairwise comparisons (which cities differ).
    """
    wide = weekly_wide(df, item)
    groups = {c: wide[c].dropna().values for c in cities if c in wide and wide[c].notna().sum() > 1}
    if len(groups) < 2:
        raise ValueError("Need at least two cities with data for ANOVA.")
    arrays = list(groups.values())
    f, p = stats.f_oneway(*arrays)
    h, p_kw = stats.kruskal(*arrays)
    allv = np.concatenate(arrays)
    grand = allv.mean()
    ss_between = sum(len(a) * (a.mean() - grand) ** 2 for a in arrays)
    ss_total = ((allv - grand) ** 2).sum()
    eta2 = ss_between / ss_total if ss_total > 0 else np.nan

    tukey = None
    try:
        res = stats.tukey_hsd(*arrays)
        names = list(groups)
        rows = []
        for i, j in itertools.combinations(range(len(names)), 2):
            rows.append({"city_1": names[i], "city_2": names[j],
                         "mean_diff_pkr": arrays[i].mean() - arrays[j].mean(),
                         "p_value": res.pvalue[i, j],
                         "significant": res.pvalue[i, j] < config.ALPHA})
        tukey = pd.DataFrame(rows).round(4)
    except Exception:           # very old SciPy: tukey_hsd missing
        tukey = None
    return {"item": item, "F": float(f), "p_value": float(p), "kruskal_H": float(h),
            "kruskal_p": float(p_kw), "eta_squared": float(eta2),
            "n_per_city": {c: len(a) for c, a in groups.items()},
            "means": {c: float(a.mean()) for c, a in groups.items()}, "tukey": tukey}


def anova_all_items(df: pd.DataFrame, cities: list[str]) -> pd.DataFrame:
    """Run ANOVA for every commodity and apply Holm correction (multiple testing)."""
    rows = []
    for item in sorted(df["item"].unique()):
        try:
            r = anova_cities(df, item, cities)
        except ValueError:
            continue
        rows.append({"item": item, "F": r["F"], "p_value": r["p_value"],
                     "eta_squared": r["eta_squared"], "kruskal_p": r["kruskal_p"]})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm_adjust(out["p_value"].tolist())
    out["significant_after_holm"] = out["p_holm"] < config.ALPHA
    return out.sort_values("eta_squared", ascending=False).round(5).reset_index(drop=True)


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else np.nan


def ttest_two_cities(df: pd.DataFrame, item: str, city_a: str, city_b: str) -> dict:
    """
    Independent (Welch) t-test between two cities for one commodity, plus the
    PAIRED t-test. The same weeks are measured in both cities, so the paired test
    is the more appropriate one; the independent test is included because the
    proposal asks for it and to show the contrast.
    """
    wide = weekly_wide(df, item)
    a, b = wide[city_a].dropna(), wide[city_b].dropna()
    t_ind, p_ind = stats.ttest_ind(a, b, equal_var=False)
    both = wide[[city_a, city_b]].dropna()
    t_rel, p_rel = stats.ttest_rel(both[city_a], both[city_b])
    return {"item": item, "city_a": city_a, "city_b": city_b,
            "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "mean_diff": float(a.mean() - b.mean()),
            "t_independent": float(t_ind), "p_independent": float(p_ind),
            "t_paired": float(t_rel), "p_paired": float(p_rel),
            "cohens_d": cohens_d(a.values, b.values), "n_a": len(a), "n_b": len(b)}


def ttest_two_periods(df: pd.DataFrame, item: str, cities: list[str]) -> dict:
    """Welch t-test: first half of the weeks vs second half (all selected cities)."""
    d = df[(df["item"] == item) & (df["city"].isin(cities))].dropna(subset=[PRICE])
    mid = d["date"].sort_values().unique()[len(d["date"].unique()) // 2]
    early, late = d[d["date"] < mid][PRICE].values, d[d["date"] >= mid][PRICE].values
    t, p = stats.ttest_ind(early, late, equal_var=False)
    return {"item": item, "split_date": pd.Timestamp(mid), "mean_early": float(early.mean()),
            "mean_late": float(late.mean()), "t": float(t), "p_value": float(p),
            "cohens_d": cohens_d(late, early), "n_early": len(early), "n_late": len(late)}


def pearson_pair(x: pd.Series, y: pd.Series) -> dict:
    d = pd.concat([x, y], axis=1).dropna()
    r, p = stats.pearsonr(d.iloc[:, 0], d.iloc[:, 1])
    return {"r": float(r), "p_value": float(p), "n": len(d)}


def correlation_matrix(df: pd.DataFrame, items: list[str], use_changes: bool = False
                       ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Pearson correlation between commodity price series (five-city weekly mean).
    use_changes=True correlates weekly % CHANGES instead of price LEVELS. Levels
    that both trend upward correlate spuriously; changes are the safer view.
    Returns (r matrix, p-value matrix).
    """
    w = (df[df["item"].isin(items)].pivot_table(index="date", columns="item", values=PRICE,
                                                  aggfunc="mean").sort_index())
    if use_changes:
        w = w.pct_change(fill_method=None).dropna(how="all")
    r = pd.DataFrame(index=w.columns, columns=w.columns, dtype=float)
    p = r.copy()
    for a, b in itertools.product(w.columns, w.columns):
        if a == b:
            r.loc[a, b], p.loc[a, b] = 1.0, 0.0
            continue
        res = pearson_pair(w[a], w[b])
        r.loc[a, b], p.loc[a, b] = res["r"], res["p_value"]
    return r.round(3), p.round(4)


def city_correlation(df: pd.DataFrame, item: str, cities: list[str]) -> pd.DataFrame:
    """Do two cities' prices for the same commodity move together?"""
    return weekly_wide(df, item)[cities].corr(method="pearson").round(3)


def lag_autocorrelation(df: pd.DataFrame, item: str) -> dict:
    """Pearson r between this week's price and last week's (justifies lag features)."""
    d = df[df["item"] == item].sort_values("date").copy()
    d["lag1"] = d.groupby("city")[PRICE].shift(1)
    return pearson_pair(d[PRICE], d["lag1"])


# ============================================== plain-language interpretation
def _strength(r: float) -> str:
    a = abs(r)
    return ("very weak" if a < .2 else "weak" if a < .4 else "moderate" if a < .6
            else "strong" if a < .8 else "very strong")


def _eta_label(e: float) -> str:
    return "small" if e < .06 else "medium" if e < .14 else "large"


def interpret_anova(r: dict) -> str:
    sig = r["p_value"] < config.ALPHA
    means = r["means"]
    hi, lo = max(means, key=means.get), min(means, key=means.get)
    txt = (f"For **{r['item']}**, the one-way ANOVA gives F = {r['F']:.2f} and p = {r['p_value']:.4g}. ")
    if not np.isfinite(r["F"]):
        txt += ("(F is infinite because prices never change within each city, so within-city variance is zero; "
                "the cities simply sit at fixed, different price levels.) ")
    if sig:
        txt += (f"Because p < {config.ALPHA}, we **reject** the null hypothesis: the cities do not all "
                f"have the same average price. {hi} is highest ({means[hi]:,.1f} PKR) and {lo} lowest "
                f"({means[lo]:,.1f} PKR). Eta-squared = {r['eta_squared']:.2f} -> a "
                f"**{_eta_label(r['eta_squared'])}** effect: city explains {r['eta_squared']:.0%} of the price variation.")
    else:
        txt += (f"Because p >= {config.ALPHA}, we **fail to reject** the null hypothesis: the data give no "
                f"convincing evidence that the average price differs between these cities.")
    txt += (" The Kruskal-Wallis check (does not assume normal data) "
            + ("agrees." if (r["kruskal_p"] < config.ALPHA) == sig else "disagrees, so treat the result with caution."))
    return txt


def interpret_ttest(r: dict) -> str:
    sig_i, sig_p = r["p_independent"] < config.ALPHA, r["p_paired"] < config.ALPHA
    hi = r["city_a"] if r["mean_diff"] > 0 else r["city_b"]
    txt = (f"Average **{r['item']}** price: {r['city_a']} = {r['mean_a']:,.2f}, {r['city_b']} = "
           f"{r['mean_b']:,.2f} PKR (difference {abs(r['mean_diff']):,.2f}, {hi} higher). ")
    txt += (f"Independent Welch t-test: t = {r['t_independent']:.2f}, p = {r['p_independent']:.4g} -> "
            f"{'significant' if sig_i else 'not significant'}. "
            f"Paired t-test (same weeks in both cities - the more appropriate test): t = {r['t_paired']:.2f}, "
            f"p = {r['p_paired']:.4g} -> {'significant' if sig_p else 'not significant'}. "
            f"Cohen's d = {r['cohens_d']:.2f} (|d| < 0.2 negligible, ~0.5 medium, > 0.8 large).")
    return txt


def interpret_period_test(r: dict) -> str:
    sig = r["p_value"] < config.ALPHA
    direction = "rose" if r["mean_late"] > r["mean_early"] else "fell"
    return (f"Splitting the weeks at {r['split_date']:%d %b %Y}, the average {r['item']} price {direction} from "
            f"{r['mean_early']:,.2f} to {r['mean_late']:,.2f} PKR (t = {r['t']:.2f}, p = {r['p_value']:.4g}). "
            + ("This change is statistically significant." if sig else
               "This change is not statistically significant: the difference is within normal week-to-week noise."))


def interpret_pearson(a: str, b: str, res: dict, basis: str = "price levels") -> str:
    sig = res["p_value"] < config.ALPHA
    sign = "move in the same direction" if res["r"] > 0 else "move in opposite directions"
    return (f"The correlation between **{a}** and **{b}** ({basis}) is r = {res['r']:.2f} "
            f"({_strength(res['r'])}, p = {res['p_value']:.4g}, n = {res['n']}). They tend to {sign}"
            f"{' and the relationship is statistically significant.' if sig else ', but it is not statistically significant.'} "
            "Correlation does not prove one price causes the other.")
