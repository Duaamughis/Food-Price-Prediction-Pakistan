"""Core correctness tests. Run:  python -m pytest tests -q   (or: python tests/test_core.py)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import affordability as af, analysis as an, config, data_processing as dp, models as ml

clean, rep = dp.clean_pbs(dp.load_pbs_raw())
food = dp.food_subset(clean, config.CITIES)

def test_unit_standardisation():
    assert dp.standardise_unit("20 Kg", "Wheat Flour Bag") == ("kg", 20)
    assert dp.standardise_unit("Each", "Cooking Oil ... 5 Litre Tin") == ("litre", 5)
    s, d = dp.standardise_unit("Each", "Powdered Milk NIDO 390 gm Polybag"); assert s == "kg" and abs(d - .39) < 1e-9
    assert dp.standardise_unit("1 Dozen", "Eggs")[0] == "dozen"

def test_cleaning_invariants():
    assert not clean.duplicated(["date", "city", "item_number"]).any()
    assert (clean["price_avg"].dropna() > 0).all()
    assert clean.groupby("item_number")["item_full"].nunique().max() == 1      # gas rename fixed
    assert "Rice IRRI-6/9" not in set(food[food.city == "Lahore"]["item"])   # structurally missing dropped

def test_five_cities_complete_for_basket():
    b = af.default_basket_frame(food)
    c = af.basket_costs(food, b, config.CITIES)
    t = af.basket_totals(c, len(b))
    assert t.notna().all().all()

def test_no_time_leakage():
    fr = ml.build_model_frame(food); tr, te = ml.time_split(fr)
    assert tr["date"].max() < te["date"].min()
    assert abs(te["date"].nunique() / fr["date"].nunique() - 0.2) < 0.06

def test_features_use_only_past():
    fr = ml.build_model_frame(food); r = fr.iloc[1234]
    s = food[(food.city == r.city) & (food["item"] == r["item"])].sort_values("date")
    pos = list(s["date"]).index(r.date)
    h = s["price_std"].iloc[pos - 3:pos].tolist()
    f = ml.make_feature_row(h, r.date, r.city, r["item"])
    assert all(np.isclose(f[k], r[k]) for k in ml.NUM_FEATURES)
    assert np.isclose(r["lag_1"], s["price_std"].iloc[pos - 1])

def test_cv_folds_are_chronological():
    fr = ml.build_model_frame(food); tr, _ = ml.time_split(fr)
    for a, b in ml.cv_splits(tr.sort_values("date").reset_index(drop=True)):
        d = tr.sort_values("date").reset_index(drop=True)["date"]
        assert d[a].max() < d[b].min()

def test_holm_and_stats():
    assert an.holm_adjust([0.01, 0.04, 0.03])[0] == 0.03
    r = an.anova_cities(food, "Wheat Flour", config.CITIES); assert r["p_value"] < 0.05

def test_wfp_parser_with_synthetic_fixture():
    # SYNTHETIC format fixture used ONLY to test the parser (never shown in the app / reports)
    raw = pd.DataFrame({"date": ["#date", "2019-01-15", "2019-01-15"], "market": ["#adm", "Karachi", "Lahore"],
                        "commodity": ["#item", "Wheat flour", "Sugar"], "unit": ["#unit", "KG", "KG"],
                        "price": ["#value", "50", "60"]})
    path = config.RAW_DIR / "_tmp_wfp_fixture.csv"; raw.to_csv(path, index=False)
    try:
        w = dp.load_wfp_raw(path); c = dp.check_compatibility(clean, w)
        assert c["available"] and c["date_overlap"] is None           # no overlap -> must NOT merge
        merged, msg = dp.integrate_sources(clean, w); assert merged is None and "not merged" in msg
    finally:
        path.unlink()

if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"): v(); print("PASS", k)
