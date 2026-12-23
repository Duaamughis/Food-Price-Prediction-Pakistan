"""
data_processing.py -- Stage 1-3 of the proposal (collection, cleaning, integration).

Main entry points
-----------------
load_pbs_raw()        read the PBS weekly SPI CSV exactly as downloaded
clean_pbs(raw)        full cleaning pipeline -> (clean_df, quality_report)
load_wfp_raw()        read a WFP/HDX CSV if the student has downloaded one
check_compatibility() honest PBS-vs-WFP compatibility report
integrate_sources()   merge ONLY the compatible part of the two sources

Design rule: every cleaning step records what it did in a `report` dictionary,
so the dashboard (and your viva answers) can quote real counts, never guesses.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

import config


# =============================================================== loading ====
def load_pbs_raw(path: Path | str = config.PBS_FILE) -> pd.DataFrame:
    """Read the PBS file without any modification."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"PBS dataset not found at {path}. Place 'weekly_spi_city_item_prices.csv' "
            "inside the data/raw/ folder."
        )
    return pd.read_csv(path)


# ======================================================= unit standardising ==
_UNIT_QTY = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(kg|ltr|litre|liter|dozen|mtr)\b", re.I)
_PACK_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*(kg|gm|g|litre|ltr|l)\b", re.I)


def standardise_unit(unit: str, description: str) -> tuple[str, float]:
    """
    Convert a PBS (unit, description) pair into (standard unit, divisor).

    standard price = reported price / divisor

    Examples
      "20 Kg"  (wheat flour bag)           -> ("kg", 20)
      "Each" + "... 5 Litre Tin"           -> ("litre", 5)
      "Each" + "NIDO 390 gm Polybag"        -> ("kg", 0.39)
      "1 Dozen"                            -> ("dozen", 1)
      "Per Plate"                          -> ("plate", 1)   (kept as is)
    """
    unit = (unit or "").strip()
    desc = (description or "").strip()

    m = _UNIT_QTY.match(unit)                       # e.g. "20 Kg", "1 Ltr"
    if m:
        qty, u = float(m.group(1)), m.group(2).lower()
        std = {"kg": "kg", "ltr": "litre", "litre": "litre", "liter": "litre",
               "dozen": "dozen", "mtr": "metre"}[u]
        return std, qty

    if unit.lower() == "each":                       # packaged goods: read pack size
        m = _PACK_SIZE.search(desc)
        if m:
            qty, u = float(m.group(1)), m.group(2).lower()
            if u in ("gm", "g"):
                return "kg", qty / 1000.0
            if u == "kg":
                return "kg", qty
            return "litre", qty                      # litre / ltr / l
        return "piece", 1.0

    simple = {"per litre": "litre", "per plate": "plate", "per cup": "cup",
              "per unit": "unit", "per minute": "minute", "pair": "pair",
              "mmbtu": "mmbtu", "1 mtr": "metre"}
    return simple.get(unit.lower(), unit.lower() or "unit"), 1.0


# ============================================================ main cleaning ==
def clean_pbs(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Clean the PBS long-format file and return a tidy analysis table.

    Output columns
      date, city, city_code, item_number, item, item_full, category, is_food,
      unit, std_unit, price_min, price_avg, price_max, price_std,
      was_imputed, is_stale, is_large_jump, is_level_outlier, source
    """
    report: dict = {"steps": []}
    log = report["steps"].append
    df = raw.copy()
    report["raw_rows"] = len(df)
    report["raw_columns"] = list(df.columns)

    # 1 ---- text hygiene + date formatting -------------------------------
    for col in ("item_description", "unit", "city", "price_type", "availability_status"):
        df[col] = df[col].astype(str).str.strip()
    df["price_type"] = df["price_type"].str.lower()
    df["date"] = pd.to_datetime(df["week_end_date"], errors="coerce")
    bad_dates = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])
    log({"step": "Date formatting", "detail": "week_end_date parsed to datetime64",
         "rows_affected": bad_dates})

    # 2 ---- duplicates ----------------------------------------------------
    n_exact = int(df.duplicated().sum())
    df = df.drop_duplicates()
    key = ["date", "item_number", "city_code", "price_type"]
    n_key = int(df.duplicated(key).sum())
    df = df.drop_duplicates(key, keep="last")
    log({"step": "Duplicate removal",
         "detail": "exact duplicates, then duplicate (date,item,city,price_type) keys",
         "rows_affected": n_exact + n_key})

    # 3 ---- canonical item names (the gas item is renamed once in Feb-2026) -
    canon = (df.groupby("item_number")["item_description"]
               .agg(lambda s: s.value_counts().idxmax()))
    renamed = int((df["item_description"] != df["item_number"].map(canon)).sum())
    df["item_full"] = df["item_number"].map(canon)
    log({"step": "Item-name harmonisation",
         "detail": "one item number must have one name (e.g. 'Gas Charges upto 3.3719 MMBTU' -> 'Gas Charges for Q1')",
         "rows_affected": renamed})

    # 4 ---- zero / missing prices ----------------------------------------
    zero_mask = (df["availability_status"] == "reported_zero") | (df["price_pkr"] <= 0)
    n_zero = int(zero_mask.sum())
    df.loc[zero_mask, "price_pkr"] = np.nan
    log({"step": "Zero prices -> missing",
         "detail": "PBS prints 0 / 'reported_zero' when an item was not priced; a price of 0 PKR is not real",
         "rows_affected": n_zero})

    # 5 ---- reshape: one row per (date, city, item) with min/avg/max -------
    idx = ["date", "city_code", "city", "item_number", "item_full", "unit"]
    wide = (df.set_index(idx + ["price_type"])["price_pkr"]
              .unstack("price_type")
              .rename(columns={"min": "price_min", "avg": "price_avg", "max": "price_max"})
              .reset_index())
    wide.columns.name = None
    for c in ("price_min", "price_avg", "price_max"):
        if c not in wide:
            wide[c] = np.nan
    wide = wide.sort_values(["city", "item_number", "date"]).reset_index(drop=True)

    # 6 ---- structurally-missing series ----------------------------------
    grp = wide.groupby(["city", "item_number"])["price_avg"]
    all_missing = grp.transform(lambda s: s.isna().all())
    dropped = (wide.loc[all_missing, ["city", "item_full"]].drop_duplicates()
                   .assign(reason="never reported in any week"))
    report["dropped_series"] = dropped.reset_index(drop=True)
    wide = wide.loc[~all_missing].copy()
    log({"step": "Drop fully-missing series",
         "detail": "series that are empty for every week cannot be imputed honestly",
         "rows_affected": int(all_missing.sum())})

    # 7 ---- impute only SHORT gaps inside a series -----------------------
    miss_before = wide["price_avg"].isna()
    for col in ("price_min", "price_avg", "price_max"):
        wide[col] = (wide.groupby(["city", "item_number"])[col]
                         .transform(lambda s: s.interpolate(
                             method="linear", limit=config.MAX_INTERP_GAP_WEEKS,
                             limit_area="inside")))
    wide["was_imputed"] = miss_before & wide["price_avg"].notna()
    report["remaining_missing_avg"] = int(wide["price_avg"].isna().sum())
    log({"step": "Interpolate short gaps",
         "detail": f"linear interpolation, max {config.MAX_INTERP_GAP_WEEKS} consecutive weeks, inside the series only",
         "rows_affected": int(wide["was_imputed"].sum())})

    # 8 ---- consistency check min <= avg <= max --------------------------
    bad = int(((wide.price_min > wide.price_avg + 0.01) |
               (wide.price_avg > wide.price_max + 0.01)).sum())
    log({"step": "Consistency check (min <= avg <= max)", "detail": "violations are reported, not altered",
         "rows_affected": bad})

    # 9 ---- unit standardisation -----------------------------------------
    std = wide.apply(lambda r: standardise_unit(r["unit"], r["item_full"]), axis=1,
                     result_type="expand")
    wide["std_unit"], wide["_div"] = std[0], std[1]
    wide["price_std"] = wide["price_avg"] / wide["_div"]
    wide = wide.drop(columns="_div")
    log({"step": "Unit standardisation",
         "detail": "20 Kg bag -> PKR/kg, 5 L tin -> PKR/litre, 390 gm pack -> PKR/kg, etc.",
         "rows_affected": int((wide["unit"].str.lower() != wide["std_unit"]).sum())})

    # 10 --- labels --------------------------------------------------------
    wide["item"] = wide["item_number"].map(lambda n: config.ITEM_META.get(n, (None,))[0])
    wide["item"] = wide["item"].fillna(wide["item_full"])
    wide["category"] = wide["item_number"].map(
        lambda n: config.ITEM_META.get(n, (None, "Non-food (clothing, fuel, utilities...)"))[1])
    wide["is_food"] = wide["item_number"].isin(config.FOOD_ITEM_NUMBERS)

    # 11 --- outlier / quality inspection (FLAG, never silently delete) ----
    g = wide.groupby(["city", "item_number"])["price_avg"]
    wide["weekly_change"] = g.pct_change(fill_method=None)
    wide["is_large_jump"] = wide["weekly_change"].abs() > config.LARGE_JUMP_THRESHOLD
    wide["is_stale"] = (wide["weekly_change"] == 0)

    logp = np.log(wide["price_avg"])
    q1 = logp.groupby([wide["city"], wide["item_number"]]).transform(lambda s: s.quantile(.25))
    q3 = logp.groupby([wide["city"], wide["item_number"]]).transform(lambda s: s.quantile(.75))
    iqr = q3 - q1
    wide["is_level_outlier"] = (logp < q1 - config.LEVEL_IQR_K * iqr) | (logp > q3 + config.LEVEL_IQR_K * iqr)
    wide.loc[iqr == 0, "is_level_outlier"] = False     # IQR undefined for flat series
    wide["source"] = "PBS"

    food = wide[wide["is_food"] & wide["price_avg"].notna()]
    report["outlier_summary"] = {
        "large_jump_rows_food": int(food["is_large_jump"].sum()),
        "level_outlier_rows_food": int(food["is_level_outlier"].sum()),
        "unchanged_week_share_food": float(food["is_stale"].mean()),
    }
    log({"step": "Outlier inspection",
         "detail": f"flag |weekly change| > {config.LARGE_JUMP_THRESHOLD:.0%} and Tukey IQR on log-price. "
                   "Flagged rows are KEPT: they are genuine market moves (e.g. tomatoes, July 2026), not typing errors.",
         "rows_affected": int(food["is_large_jump"].sum() + food["is_level_outlier"].sum())})

    cols = ["date", "city", "city_code", "item_number", "item", "item_full", "category",
            "is_food", "unit", "std_unit", "price_min", "price_avg", "price_max", "price_std",
            "weekly_change", "was_imputed", "is_stale", "is_large_jump", "is_level_outlier", "source"]
    clean = wide[cols].reset_index(drop=True)

    report.update({
        "clean_rows": len(clean),
        "n_cities": clean["city"].nunique(),
        "n_items": clean["item_number"].nunique(),
        "n_weeks": clean["date"].nunique(),
        "date_min": clean["date"].min(), "date_max": clean["date"].max(),
        "week_gaps": pd.Series(sorted(clean["date"].unique())).diff().dt.days.value_counts().to_dict(),
    })
    return clean, report


def food_subset(clean: pd.DataFrame, cities=None) -> pd.DataFrame:
    """Retail food items, optionally restricted to a list of cities."""
    out = clean[clean["is_food"]]
    if cities is not None:
        out = out[out["city"].isin(cities)]
    return out.copy()


def missing_value_table(clean: pd.DataFrame, cities=None) -> pd.DataFrame:
    """Count missing food prices per (city, item) after cleaning -- shown in the UI."""
    food = food_subset(clean, cities)
    t = (food.groupby(["city", "item"])["price_avg"].apply(lambda s: int(s.isna().sum()))
             .rename("missing_weeks").reset_index())
    return t[t["missing_weeks"] > 0]


def coverage_check(clean: pd.DataFrame, cities: list[str]) -> pd.DataFrame:
    """For each food item: in how many of the selected cities is data complete?"""
    food = food_subset(clean, cities)
    n_weeks = clean["date"].nunique()
    comp = (food.groupby(["item", "city"])["price_avg"].count().unstack("city")
                .reindex(columns=cities)) / n_weeks
    comp["cities_complete"] = (comp[cities] >= 0.999).sum(axis=1)
    return comp.reset_index()


# ========================================================== WFP integration ==
# Keyword rules mapping WFP commodity names to PBS item numbers. These are
# deliberately conservative: WFP and PBS name items differently.
WFP_TO_PBS_RULES = [
    (r"wheat flour", 1), (r"rice.*basmati|basmati", 2), (r"rice.*(irri|coarse)", 3),
    (r"^milk", 8), (r"eggs", 11), (r"sugar", 24), (r"lentils?.*masoor|masoor", 17),
    (r"lentils?.*moong|moong", 18), (r"lentils?.*mash|mash", 19), (r"chickpea|gram", 20),
    (r"potato", 21), (r"onion", 22), (r"tomato", 23), (r"oil.*cook|cooking oil", 13),
    (r"meat.*chicken|chicken", 7), (r"meat.*beef|beef", 5), (r"meat.*mutton|mutton", 6),
]
WFP_UNIT_TO_STD = {"kg": ("kg", 1.0), "l": ("litre", 1.0), "litre": ("litre", 1.0),
                   "dozen": ("dozen", 1.0), "12 pcs": ("dozen", 1.0), "unit": ("piece", 1.0),
                   "pcs": ("piece", 1.0), "100 kg": ("kg", 100.0), "50 kg": ("kg", 50.0)}


def load_wfp_raw(path: Path | str = config.WFP_FILE) -> pd.DataFrame | None:
    """
    Read a WFP / HDX food-price CSV. Returns None when the file is absent so the
    rest of the project keeps working with PBS only (and says so honestly).
    HDX files carry a second 'HXL tag' row (#date, #adm1+name ...) which is skipped.
    """
    path = Path(path)
    if not path.exists():
        return None
    df = pd.read_csv(path, low_memory=False)
    if len(df) and str(df.iloc[0, 0]).startswith("#"):
        df = df.iloc[1:].reset_index(drop=True)
    return df


def clean_wfp(raw: pd.DataFrame) -> pd.DataFrame:
    """Standardise a WFP table to the same vocabulary as the cleaned PBS table."""
    df = raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    need = {"date", "commodity", "unit", "price"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"WFP file is missing expected columns: {sorted(missing)}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["date", "price"]).drop_duplicates()
    df = df[df["price"] > 0]
    # WFP "market" is usually a city name; fall back to admin2 / admin1
    for c in ("market", "admin2", "admin1"):
        if c in df.columns:
            df["city"] = df[c].astype(str).str.strip()
            break
    else:
        df["city"] = "Unknown"
    df["item_number"] = df["commodity"].astype(str).str.lower().map(
        lambda s: next((n for pat, n in WFP_TO_PBS_RULES if re.search(pat, s)), np.nan))
    std = df["unit"].astype(str).str.lower().str.strip().map(
        lambda u: WFP_UNIT_TO_STD.get(u, (None, np.nan)))
    df["std_unit"] = std.map(lambda t: t[0])
    df["price_std"] = df["price"] / std.map(lambda t: t[1])
    df["source"] = "WFP"
    return df[["date", "city", "commodity", "item_number", "unit", "std_unit", "price_std", "source"]]


def check_compatibility(pbs: pd.DataFrame, wfp: pd.DataFrame | None) -> dict:
    """
    Decide -- with evidence -- whether the two sources can be merged.
    Returns a dictionary shown on the 'Data & Quality' page.
    """
    if wfp is None:
        return {"available": False,
                "message": "No WFP file found at data/raw/wfp_pakistan_food_prices.csv. "
                           "Download the Pakistan food-price CSV from data.humdata.org and place it there "
                           "(or upload it on the Data & Quality page). PBS-only analysis is shown until then."}
    w = clean_wfp(wfp)
    p = pbs[pbs["is_food"]]
    common_cities = sorted(set(p["city"]) & set(w["city"]))
    mapped = w.dropna(subset=["item_number"])
    common_items = sorted(set(p["item_number"]) & set(mapped["item_number"].astype(int)))
    overlap_start = max(p["date"].min(), w["date"].min())
    overlap_end = min(p["date"].max(), w["date"].max())
    return {
        "available": True,
        "wfp_rows": len(w), "wfp_date_range": (w["date"].min(), w["date"].max()),
        "pbs_date_range": (p["date"].min(), p["date"].max()),
        "date_overlap": (overlap_start, overlap_end) if overlap_start <= overlap_end else None,
        "common_cities": common_cities,
        "common_items": [config.ITEM_META[i][0] for i in common_items],
        "unmapped_wfp_commodities": sorted(w[w["item_number"].isna()]["commodity"].unique()),
        "wfp_unit_values": sorted(w["unit"].astype(str).unique()),
    }


def integrate_sources(pbs: pd.DataFrame, wfp_raw: pd.DataFrame | None) -> tuple[pd.DataFrame | None, str]:
    """
    Build a MONTHLY PBS-vs-WFP comparison table for the part that is genuinely
    compatible: same city, same mapped commodity, same standard unit, same month.
    If no such overlap exists the function says so and returns None -- we never
    pretend the sources were merged.
    """
    if wfp_raw is None:
        return None, "WFP file not provided: no integration performed."
    w = clean_wfp(wfp_raw).dropna(subset=["item_number", "std_unit"])
    w["item_number"] = w["item_number"].astype(int)
    p = pbs[pbs["is_food"] & pbs["price_std"].notna()]
    key = ["city", "item_number", "std_unit", "month"]
    pm = (p.assign(month=p["date"].dt.to_period("M")).groupby(key)["price_std"].mean()
            .rename("pbs_price").reset_index())
    wm = (w.assign(month=w["date"].dt.to_period("M")).groupby(key)["price_std"].mean()
            .rename("wfp_price").reset_index())
    merged = pm.merge(wm, on=key, how="inner")
    if merged.empty:
        return None, ("The PBS and WFP files share no city + commodity + unit + month combination "
                      "(typically because the WFP series ends before the PBS series begins). "
                      "They are therefore kept as separate sources, not merged.")
    merged["pbs_vs_wfp_pct"] = (merged["pbs_price"] / merged["wfp_price"] - 1) * 100
    merged["item"] = merged["item_number"].map(lambda n: config.ITEM_META[n][0])
    merged["month"] = merged["month"].astype(str)
    return merged, f"{len(merged)} matching city-commodity-month records were integrated."


# ================================================================== helpers ==
def save_processed(clean: pd.DataFrame, out_dir: Path = config.PROCESSED_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "pbs_cleaned_all_items.csv"
    clean.to_csv(path, index=False)
    food_subset(clean, config.CITIES).to_csv(out_dir / "pbs_cleaned_food_five_cities.csv", index=False)
    return path


if __name__ == "__main__":                 # quick manual test: python data_processing.py
    raw = load_pbs_raw()
    clean, rep = clean_pbs(raw)
    print(pd.DataFrame(rep["steps"]).to_string(index=False))
    print(save_processed(clean))
