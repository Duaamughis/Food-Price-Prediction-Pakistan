"""
app.py -- Streamlit interface.   Run with:   streamlit run app.py

The app contains NO analysis logic of its own: it calls data_processing, analysis,
models, affordability and visualizations, and only arranges the results.
"""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

import affordability as af
import analysis as an
import config
import data_processing as dp
import models as ml
import report
import visualizations as viz

st.set_page_config(
    page_title="Pakistan Price Atlas",
    page_icon="🇵🇰",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

:root {
    --forest: #173C35;
    --forest-light: #315C50;
    --ivory: #F7F5EF;
    --gold: #B99A5B;
    --sage: #82978A;
    --ink: #252D29;
    --muted: #747C75;
    --line: #E5E2D9;
}
.stApp { background: var(--ivory); color: var(--ink); }
.block-container { padding-top: 1.65rem; padding-bottom: 3rem; max-width: 1500px; }
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { color: var(--forest) !important; letter-spacing: -0.025em; }
h1 { font-family: 'Playfair Display', Georgia, serif !important; font-size: 2.35rem !important; }
h2 { font-size: 1.45rem !important; margin-top: 1.3rem !important; }
h3 { font-size: 1.08rem !important; }
p, label, .stCaption { color: var(--ink); }
[data-testid="stSidebar"] { background: var(--forest); }
[data-testid="stSidebar"] * { color: #F7F5EF !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #D8E0DA !important; }
[data-testid="stSidebar"] hr { border-color: rgba(247,245,239,.2); }
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="input"] > div { background: #F7F5EF; }
[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] input { color: #252D29 !important; }
[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid var(--line);
    padding: 15px 17px; border-radius: 8px; box-shadow: 0 2px 8px rgba(23,60,53,.035);
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: .78rem; }
[data-testid="stMetricValue"] { color: var(--forest) !important; font-weight: 700; }
[data-testid="stMetricDelta"] { font-size: .78rem; }
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
    background: var(--forest); color: white; border: 1px solid var(--forest);
    border-radius: 5px; font-weight: 600; padding: .48rem 1rem;
}
.stButton > button:hover, .stDownloadButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    background: var(--forest-light); color: white; border-color: var(--forest-light);
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid var(--line); border-radius: 7px; overflow: hidden;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    color: var(--forest); border-bottom-color: var(--gold);
}
hr { border-color: var(--line); }
.atlas-masthead {
    display:flex; align-items:center; justify-content:space-between; gap:18px;
    background:var(--forest); color:#F7F5EF; padding:17px 22px;
    border-radius:8px; margin:0 0 25px 0; border-left:4px solid var(--gold);
}
.atlas-brand { font-family:'Playfair Display', Georgia, serif; font-size:1.25rem;
    font-weight:700; letter-spacing:.01em; color:#F7F5EF; }
.atlas-tagline { color:#D8E0DA; font-size:.78rem; margin-top:3px; letter-spacing:.035em; }
.atlas-edition { color:#D8C49A; font-size:.68rem; text-transform:uppercase;
    letter-spacing:.15em; white-space:nowrap; }
.section-kicker { color:var(--gold); text-transform:uppercase; letter-spacing:.16em;
    font-size:.68rem; font-weight:700; margin-bottom:.3rem; }
@media (max-width: 700px) {
    .block-container { padding-left:1rem; padding-right:1rem; }
    .atlas-masthead { align-items:flex-start; flex-direction:column; }
    h1 { font-size:1.8rem !important; }
}
</style>
""", unsafe_allow_html=True)


# ============================================================ cached loaders ==
@st.cache_data(show_spinner="Cleaning PBS data ...")
def load_clean():
    raw = dp.load_pbs_raw()
    return dp.clean_pbs(raw) + (raw,)


@st.cache_data(show_spinner=False)
def load_wfp():
    return dp.load_wfp_raw()


@st.cache_resource(show_spinner="Training Linear Regression, Random Forest and KNN with time-series CV (about 20 s) ...")
def run_models(target_mode: str):
    clean, _, _ = load_clean()
    food = dp.food_subset(clean, config.CITIES)
    frame = ml.build_model_frame(food)
    res = ml.run_experiment(frame, target_mode)
    return frame, res, ml.refit_on_all(frame, res), ml.pca_diagnostics(frame)


def csv_button(df, label, name):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=name, mime="text/csv")


# ================================================================== loading ===
try:
    clean, quality, raw = load_clean()
except FileNotFoundError as e:
    st.error(str(e)); st.stop()
except Exception as e:                                           # noqa: BLE001
    st.error(f"Could not process the dataset: {e}"); st.stop()

food_all = dp.food_subset(clean)                      # all 17 cities, food only
food5 = dp.food_subset(clean, config.CITIES)
UNIT = food5.drop_duplicates("item").set_index("item")["std_unit"].to_dict()

# ================================================================ sidebar =====
st.sidebar.markdown(
    "<div style='padding:8px 0 15px 0'>"
    "<div style='font-family:Georgia,serif;font-size:1.42rem;font-weight:700;line-height:1.2'>"
    "Pakistan<br>Price Atlas</div>"
    "<div style='font-size:.68rem;letter-spacing:.08em;margin-top:8px;color:#D8C49A !important'>"
    "FOOD SYSTEMS INTELLIGENCE</div></div>",
    unsafe_allow_html=True,
)
PAGES = ["Overview", "Data & Quality", "City Comparison", "Historical Trends", "Statistical Analysis",
         "Price Prediction", "Affordability", "Downloads", "About & Methodology"]
page = st.sidebar.radio("Navigate", PAGES)
st.sidebar.markdown("---")
st.sidebar.subheader("Global filters")
cities = st.sidebar.multiselect("Cities", config.CITIES, default=config.CITIES,
                                help="Five cities from the PBS dataset with complete basket data.")
categories = sorted(food5["category"].unique())
cat = st.sidebar.selectbox("Food category", ["All"] + categories)
pool = food5 if cat == "All" else food5[food5["category"] == cat]
items = sorted(pool["item"].unique())
item = st.sidebar.selectbox("Commodity", items, index=items.index("Wheat Flour") if "Wheat Flour" in items else 0)
dmin, dmax = food5["date"].min().date(), food5["date"].max().date()
d0, d1 = st.sidebar.slider("Date range", dmin, dmax, (dmin, dmax), format="DD MMM YYYY")
st.sidebar.caption("Source: Pakistan Bureau of Statistics, Weekly SPI. Filters apply to every page except where noted.")

if len(cities) < 2:
    st.warning("Select at least two cities in the sidebar to compare."); st.stop()
fdf = food5[food5["city"].isin(cities) & (food5["date"].dt.date >= d0) & (food5["date"].dt.date <= d1)]
if fdf.empty or fdf["date"].nunique() < 2:
    st.warning("The chosen date range contains fewer than two weeks of data."); st.stop()
unit = UNIT.get(item, "unit")
itd = fdf[fdf["item"] == item]

st.markdown(
    f"""
    <div class="atlas-masthead">
      <div>
        <div class="atlas-brand">{config.PROJECT_NAME}</div>
        <div class="atlas-tagline">{config.PROJECT_TAGLINE}</div>
      </div>
      <div class="atlas-edition">Pakistan · Weekly price intelligence</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ================================================================ OVERVIEW ====
if page == "Overview":
    st.title("Understanding the cost of food in Pakistan")
    st.caption("BS (CS) Introduction to Data Science Lab (CSL-487) | Data: PBS weekly Sensitive Price Indicator")
    c = st.columns(5)
    c[0].metric("Cities compared", len(cities))
    c[1].metric("Food commodities", fdf["item"].nunique())
    c[2].metric("Weekly snapshots", fdf["date"].nunique())
    c[3].metric("Price observations", f"{fdf['price_std'].notna().sum():,}")
    c[4].metric("Period", f"{fdf['date'].min():%b %Y} - {fdf['date'].max():%b %Y}")

    st.subheader(f"Snapshot: {item}")
    last = itd[itd["date"] == itd["date"].max()].set_index("city")["price_std"]
    first = itd[itd["date"] == itd["date"].min()].set_index("city")["price_std"]
    cols = st.columns(len(last))
    for col, cty in zip(cols, last.index):
        delta = (last[cty] / first[cty] - 1) * 100 if first.get(cty) else None
        col.metric(cty, f"{last[cty]:,.1f}", f"{delta:+.1f}% since start" if delta is not None else None,
                   delta_color="inverse")
    st.caption(f"Latest week-ending price in PKR per {unit}.")
    st.plotly_chart(viz.trend_lines(fdf, item, unit, cities), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Biggest price changes (selected period)")
        chg = an.price_change_summary(fdf)
        st.dataframe(pd.concat([chg.head(5), chg.tail(5)]), hide_index=True, width="stretch")
    with right:
        st.subheader("Overall price level by city")
        st.plotly_chart(viz.city_index_lines(an.city_price_index(fdf)), width="stretch")
    st.subheader("Summary statistics (selected commodities and period)")
    st.dataframe(an.summary_statistics(fdf), hide_index=True, width="stretch")

# ============================================================== DATA PAGE =====
elif page == "Data & Quality":
    st.title("Data & quality")
    st.subheader("1. Source inventory")
    inv = pd.DataFrame([
        {"source": "PBS Weekly SPI (city x item x week)", "status": "Loaded", "rows": f"{quality['raw_rows']:,}",
         "coverage": f"{quality['n_cities']} cities, {quality['n_items']} items, {quality['date_min']:%d %b %Y} - {quality['date_max']:%d %b %Y}"},
        {"source": "WFP / HDX Pakistan food prices", "status": "Loaded" if load_wfp() is not None else "Not provided",
         "rows": f"{len(load_wfp()):,}" if load_wfp() is not None else "-", "coverage": "-"},
        {"source": "Income benchmark (minimum wage)", "status": "Loaded", "rows": "2", "coverage": "FY2025-26, FY2026-27"}])
    st.dataframe(inv, hide_index=True, width="stretch")

    st.subheader("2. Cleaning log (every number is computed from the file)")
    st.dataframe(pd.DataFrame(quality["steps"]), hide_index=True, width="stretch")
    a, b, c = st.columns(3)
    a.metric("Rows before / after", f"{quality['raw_rows']:,} / {quality['clean_rows']:,}",
             help="Raw rows have 3 rows (min, avg, max) per city-item-week; cleaned data has one.")
    b.metric("Series dropped (never reported)", len(quality["dropped_series"]))
    c.metric("Share of unchanged weekly prices", f"{quality['outlier_summary']['unchanged_week_share_food']:.0%}")
    st.markdown("**Series removed:** Rice IRRI-6/9 is reported as zero in every week for these cities, so it is "
                "treated as *not collected* (never imputed).")
    st.dataframe(quality["dropped_series"], hide_index=True)
    st.markdown(f"**Weekly spacing (days between snapshots):** {quality['week_gaps']} - the series is *approximately* weekly.")

    st.subheader("3. Five-city completeness check")
    cov = dp.coverage_check(clean, config.CITIES)
    st.dataframe(cov.style.format({c: "{:.0%}" for c in config.CITIES}), hide_index=True, width="stretch")
    st.info("Lahore has no IRRI rice data, so the affordability basket uses Basmati (broken) rice, which exists "
            "for all five cities.")

    st.subheader("4. Unit standardisation")
    units = (clean[clean["is_food"]].drop_duplicates("item_number")[["item", "unit", "std_unit"]]
             .merge(clean[clean["is_food"]].drop_duplicates("item_number")[["item", "price_avg", "price_std"]], on="item"))
    units["conversion_factor"] = (units["price_avg"] / units["price_std"]).round(3)
    st.dataframe(units.drop(columns=["price_avg", "price_std"]).rename(columns={"unit": "PBS unit", "std_unit": "standard unit",
                 "conversion_factor": "divide price by"}), hide_index=True, width="stretch")

    st.subheader("5. Outlier inspection")
    o = quality["outlier_summary"]
    st.write(f"Food rows with a weekly jump > {config.LARGE_JUMP_THRESHOLD:.0%}: **{o['large_jump_rows_food']}**; "
             f"level outliers (IQR rule on log-price): **{o['level_outlier_rows_food']}**. They are flagged, not deleted.")
    flagged = (food5[food5["is_large_jump"]].groupby("item").size().sort_values(ascending=False).rename("large_jumps").reset_index())
    st.dataframe(flagged, hide_index=True, width="stretch")
    st.plotly_chart(viz.trend_with_jumps(food5, item, unit, cities[0]), width="stretch")

    st.subheader("6. PBS + WFP integration")
    wfp = load_wfp()
    up = st.file_uploader("Upload the WFP Pakistan food-price CSV downloaded from data.humdata.org", type="csv")
    if up is not None:
        try:
            pd.read_csv(io.BytesIO(up.getvalue()), nrows=3)
            config.RAW_DIR.mkdir(parents=True, exist_ok=True)
            config.WFP_FILE.write_bytes(up.getvalue())
            load_wfp.clear(); wfp = load_wfp(); st.success("WFP file saved to data/raw/. Compatibility report below.")
        except Exception as e:                                   # noqa: BLE001
            st.error(f"That file could not be read as CSV: {e}")
    try:
        comp = dp.check_compatibility(clean, wfp)
        if not comp["available"]:
            st.warning(comp["message"])
        else:
            st.write(comp)
            merged, msg = dp.integrate_sources(clean, wfp)
            (st.success if merged is not None else st.warning)(msg)
            if merged is not None:
                st.dataframe(merged, hide_index=True, width="stretch")
                csv_button(merged, "Download integrated PBS-WFP table", "pbs_wfp_integrated_monthly.csv")
    except Exception as e:                                       # noqa: BLE001
        st.error(f"WFP file is not in the expected HDX format: {e}")

# ========================================================== CITY COMPARISON ===
elif page == "City Comparison":
    st.title("Comparing food prices across cities")
    avg = an.average_price_table(fdf, cities)
    rank = an.city_ranking(avg)
    row = rank[rank["item"] == item].iloc[0]
    c = st.columns(4)
    c[0].metric("Cheapest city", row["cheapest_city"], f"{row['cheapest_price']:,.1f} PKR/{unit}", delta_color="off")
    c[1].metric("Most expensive city", row["dearest_city"], f"{row['dearest_price']:,.1f} PKR/{unit}", delta_color="off")
    c[2].metric("Gap", f"{row['gap_pkr']:,.1f} PKR")
    c[3].metric("Gap %", f"{row['gap_percent']:.1f}%")
    l, r = st.columns(2)
    l.plotly_chart(viz.city_bar(avg.loc[item], item, unit), width="stretch")
    r.plotly_chart(viz.box_by_city(fdf, item, unit, cities), width="stretch")
    st.plotly_chart(viz.trend_lines(fdf, item, unit, cities), width="stretch")

    st.subheader("Commodity-wise percentage differences")
    ref = st.selectbox("Compare against", ["Five-city average", "Cheapest city"] + cities)
    refkey = {"Five-city average": "mean", "Cheapest city": "cheapest"}.get(ref, ref)
    pct = an.percent_difference_table(avg, refkey)
    show_all = st.checkbox("Show every commodity (otherwise only the selected category)", value=(cat == "All"))
    pct_show = pct if show_all else pct.loc[pct.index.isin(pool["item"].unique())]
    st.plotly_chart(viz.pct_diff_heatmap(pct_show, ref), width="stretch")
    st.plotly_chart(viz.category_bar(fdf), width="stretch")

    st.subheader("Cheapest and most expensive city for every commodity")
    st.dataframe(rank, hide_index=True, width="stretch")
    st.subheader("Average price table (PKR per standard unit)")
    st.dataframe(avg.round(2), width="stretch")
    csv_button(rank, "Download city ranking", "city_ranking.csv")

# =========================================================== HISTORICAL TRENDS =
elif page == "Historical Trends":
    st.title("How prices have changed over time")
    st.plotly_chart(viz.trend_lines(fdf, item, unit, cities), width="stretch")
    st.plotly_chart(viz.weekly_change_bars(fdf, item, cities), width="stretch")
    st.subheader("Compare several commodities (index, first week = 100)")
    multi = st.multiselect("Commodities", sorted(fdf["item"].unique()),
                           default=[i for i in ["Wheat Flour", "Sugar", "Tomatoes", "Eggs (Farm)"] if i in fdf["item"].unique()])
    if multi:
        st.plotly_chart(viz.national_index(fdf, multi, cities), width="stretch")
    else:
        st.info("Pick at least one commodity.")
    st.subheader("First-week vs last-week change")
    st.dataframe(an.price_change_summary(fdf), hide_index=True, width="stretch")
    st.subheader("Weekly data for the selected commodity")
    wide = an.weekly_wide(fdf, item)
    st.dataframe(wide.round(2), width="stretch")

# ============================================================ STATISTICS ======
elif page == "Statistical Analysis":
    st.title("Statistical analysis")
    t1, t2, t3, t4 = st.tabs(["ANOVA - cities", "t-tests", "Pearson correlation", "All commodities"])
    with t1:
        st.markdown("**H0:** every city has the same mean weekly price. **H1:** at least one differs.")
        try:
            res = an.anova_cities(fdf, item, cities)
            st.markdown(an.interpret_anova(res))
            a, b = st.columns(2)
            a.plotly_chart(viz.anova_means_chart(res["means"], item, unit), width="stretch")
            if res["tukey"] is not None:
                b.markdown("**Tukey HSD - which pairs differ?**"); b.dataframe(res["tukey"], hide_index=True)
            st.caption("Caveat: weekly prices of one city are autocorrelated, so p-values are optimistic; "
                       "Kruskal-Wallis and effect sizes are reported for robustness.")
        except ValueError as e:
            st.warning(str(e))
    with t2:
        c1, c2 = st.columns(2)
        ca = c1.selectbox("City A", cities, index=0); cb = c2.selectbox("City B", cities, index=min(1, len(cities) - 1))
        if ca == cb:
            st.warning("Choose two different cities.")
        else:
            st.markdown(an.interpret_ttest(an.ttest_two_cities(fdf, item, ca, cb)))
        st.markdown("---\n**Period comparison** - first half vs second half of the selected weeks")
        st.markdown(an.interpret_period_test(an.ttest_two_periods(fdf, item, cities)))
    with t3:
        basis = st.radio("Correlate", ["Weekly % changes (recommended)", "Price levels"], horizontal=True)
        chosen = st.multiselect("Commodities", sorted(fdf["item"].unique()),
                                default=[i for i in ["Wheat Flour", "Sugar", "Milk", "Fresh Milk", "Eggs (Farm)", "Tomatoes", "Onions"] if i in fdf["item"].unique()])
        if len(chosen) >= 2:
            R, P = an.correlation_matrix(fdf, chosen, use_changes=basis.startswith("Weekly"))
            st.pyplot(viz.corr_heatmap(R))
            a, b = st.columns(2)
            x = a.selectbox("Variable X", chosen, index=0); y = b.selectbox("Variable Y", chosen, index=1)
            if x != y:
                w = (fdf[fdf["item"].isin([x, y])].pivot_table(index="date", columns="item", values="price_std").sort_index())
                if basis.startswith("Weekly"):
                    w = w.pct_change(fill_method=None)
                st.markdown(an.interpret_pearson(x, y, an.pearson_pair(w[x], w[y]), basis.split(" (")[0].lower()))
            with st.expander("p-value matrix"):
                st.dataframe(P)
        else:
            st.info("Select at least two commodities.")
        st.markdown("**City-to-city correlation for the selected commodity**")
        st.dataframe(an.city_correlation(fdf, item, cities))
    with t4:
        st.caption("ANOVA for every commodity; Holm correction controls false positives from running many tests.")
        tbl = an.anova_all_items(fdf, cities)
        st.dataframe(tbl, hide_index=True, width="stretch")
        csv_button(tbl, "Download ANOVA table", "anova_all_commodities.csv")

# ============================================================ PREDICTION ======
elif page == "Price Prediction":
    st.title("Price prediction & model evaluation")
    mode_label = st.radio("What does the model predict?", ["Week-on-week price ratio (recommended)", "Price level directly"],
                          horizontal=True,
                          help="Ratio mode lets Random Forest / KNN handle prices that move beyond the range seen in training.")
    mode = "change" if mode_label.startswith("Week") else "level"
    frame, res, final_models, pca_df = run_models(mode)
    tr, te = res.train, res.test
    c = st.columns(4)
    c[0].metric("Training rows", f"{len(tr):,}", f"{tr['date'].min():%d %b %y} - {tr['date'].max():%d %b %y}", delta_color="off")
    c[1].metric("Test rows", f"{len(te):,}", f"{te['date'].min():%d %b %y} - {te['date'].max():%d %b %y}", delta_color="off")
    c[2].metric("Features", len(ml.NUM_FEATURES) + len(ml.CAT_FEATURES))
    c[3].metric("CV folds", config.CV_SPLITS)

    tabs = st.tabs(["Model comparison", "Predictions on unseen weeks", "Forecast & what-if", "Model internals"])
    with tabs[0]:
        m = res.metrics
        st.dataframe(m.style.format({k: "{:.3f}" for k in ["MAE", "RMSE", "R2", "MAPE_%", "R2_change"]}),
                     hide_index=True, width="stretch")
        a, b = st.columns(2)
        a.plotly_chart(viz.metric_bars(m, "MAE"), width="stretch")
        b.plotly_chart(viz.metric_bars(m, "RMSE"), width="stretch")
        best = m[m["type"] == "ML model"].sort_values("RMSE").iloc[0]
        naive = m[m["model"] == "Naive (last week)"].iloc[0]
        if best["RMSE"] < naive["RMSE"]:
            st.success(f"{best['model']} beats the naive baseline (RMSE {best['RMSE']:.2f} vs {naive['RMSE']:.2f}).")
        else:
            st.warning(f"Honest result: the best ML model ({best['model']}, RMSE {best['RMSE']:.2f}) does **not** beat the naive "
                       f"'same as last week' baseline (RMSE {naive['RMSE']:.2f}) on the unseen weeks. About 70% of weekly "
                       "prices never change and the history is only ~8 months, so there is little pattern to learn.")
        st.info("**Reading the metrics.** R2 is ~0.999 for every method because the table pools cheap (salt) and expensive "
                "(mutton) items; most of that variance is simply *which commodity it is*. `R2_change` scores only the week-on-week "
                "movement: 0 = no better than 'price stays the same', negative = worse.")
        st.markdown("**Train vs test (overfitting check)**")
        st.dataframe(pd.concat([res.train_metrics.assign(set="train"), res.metrics[res.metrics["type"] == "ML model"].assign(set="test")]),
                     hide_index=True, width="stretch")
        st.markdown("**Cross-validation search (training weeks only)**")
        st.dataframe(res.cv_table, hide_index=True, width="stretch")
        st.write("Selected hyper-parameters:", res.best_params)
    with tabs[1]:
        a, b = st.columns(2)
        ccity = a.selectbox("City", config.CITIES, key="pc"); citem = b.selectbox("Commodity", sorted(frame["item"].unique()),
                            index=sorted(frame["item"].unique()).index(item) if item in set(frame["item"]) else 0, key="pi")
        st.plotly_chart(viz.actual_vs_predicted(res.predictions, citem, ccity,
                        ml.MODEL_NAMES + ["Naive (last week)"]), width="stretch")
        mdl = st.selectbox("Residual diagnostics for", ml.MODEL_NAMES)
        st.pyplot(viz.residual_plot(res.predictions, mdl))
        st.markdown("**Error by commodity (test weeks)**")
        pi = res.per_item
        st.dataframe(pi.pivot(index="item", columns="model", values="MAPE_%").round(2).sort_values("Naive (last week)", ascending=False),
                     width="stretch")
        csv_button(res.predictions, "Download test predictions", "test_predictions.csv")
    with tabs[2]:
        st.markdown("### Forecast from the latest data")
        a, b, c3, d = st.columns(4)
        fcity = a.selectbox("City", config.CITIES, key="fc"); fitem = b.selectbox("Commodity", sorted(frame["item"].unique()),
                            index=sorted(frame["item"].unique()).index(item) if item in set(frame["item"]) else 0, key="fi")
        fmodel = c3.selectbox("Model", ml.MODEL_NAMES, index=1); hor = d.slider("Weeks ahead", 1, 4, 4)
        try:
            fc = ml.forecast_series(food5, final_models, res, fcity, fitem, hor, fmodel)
            hist = food5[(food5["city"] == fcity) & (food5["item"] == fitem)].sort_values("date")
            st.plotly_chart(viz.forecast_chart(hist, fc, fitem, fcity, UNIT.get(fitem, "unit")), width="stretch")
            st.dataframe(fc.round(2), hide_index=True, width="stretch")
            csv_button(fc, "Download forecast", "forecast.csv")
        except ValueError as e:
            st.warning(str(e))
        st.caption("Multi-week forecasts feed each prediction into the next, so uncertainty grows with the horizon. The band is "
                   "the 10th-90th percentile of relative errors seen on the test weeks, not a guarantee. Estimates, not certainties.")
        st.markdown("### What-if prediction from your own prices")
        with st.form("manual"):
            a, b, c3 = st.columns(3)
            wcity = a.selectbox("City", config.CITIES, key="wc"); witem = b.selectbox("Commodity", sorted(frame["item"].unique()), key="wi")
            wmodel = c3.selectbox("Model", ml.MODEL_NAMES, index=1, key="wm")
            ref = food5[(food5["city"] == wcity) & (food5["item"] == witem)].sort_values("date")["price_std"]
            default = float(ref.iloc[-1]) if len(ref) else 100.0
            x1, x2, x3, x4 = st.columns(4)
            p3 = x1.number_input("Price 3 weeks ago", min_value=0.01, value=default, step=1.0)
            p2 = x2.number_input("Price 2 weeks ago", min_value=0.01, value=default, step=1.0)
            p1 = x3.number_input("Price last week", min_value=0.01, value=default, step=1.0)
            wdate = x4.date_input("Week to predict", value=(food5["date"].max() + pd.Timedelta(days=7)).date())
            go = st.form_submit_button("Predict")
        if go:
            try:
                out = ml.predict_manual(final_models, res, wmodel, wcity, witem, p1, p2, p3, pd.Timestamp(wdate))
                st.metric(f"Predicted {witem} price in {wcity} (PKR per {UNIT.get(witem, 'unit')})", f"{out['prediction']:,.2f}",
                          f"80% band {out['low_80']:,.2f} - {out['high_80']:,.2f}", delta_color="off")
            except ValueError as e:
                st.error(str(e))
    with tabs[3]:
        a, b = st.columns(2)
        a.plotly_chart(viz.importance_bar(res.importance), width="stretch")
        b.plotly_chart(viz.pca_chart(pca_df), width="stretch")
        st.caption("PCA shows the 10 numeric features need ~5 components for 90% of the variance, so they are not highly redundant; "
                   "PCA was therefore examined but NOT applied before modelling.")
        lin = res.fitted["Linear Regression"]
        names = lin.named_steps["prep"].get_feature_names_out()
        coef = pd.DataFrame({"feature": names, "coefficient": lin.named_steps["model"].coef_})
        st.markdown("**Linear Regression coefficients - numeric features** (standardised)")
        st.dataframe(coef[coef["feature"].str.startswith("num__")].round(5), hide_index=True)
        st.markdown("**Feature engineering:** " + ", ".join(ml.NUM_FEATURES) + " + city and commodity (one-hot).")

# ============================================================ AFFORDABILITY ===
elif page == "Affordability":
    st.title("What does a food basket cost?")
    st.markdown("A **monthly essential basket for a reference household of 6**. Quantities are editable *assumptions*, "
                "not measured consumption.")
    base = af.default_basket_frame(food5)
    edited = st.data_editor(base, hide_index=True, disabled=["item_number", "item", "unit"], width="stretch",
                            column_config={"monthly_qty": st.column_config.NumberColumn("Monthly quantity", min_value=0.0, step=0.5)})
    bench = af.load_income_benchmarks()
    use_custom = st.checkbox("Use my own monthly income instead of the minimum wage")
    custom = st.number_input("Monthly household income (PKR)", min_value=1000, value=40000, step=1000) if use_custom else None
    costs = af.basket_costs(fdf, edited, cities)
    n_items = int((edited["monthly_qty"] > 0).sum())
    if n_items == 0:
        st.warning("All basket quantities are zero. Enter at least one."); st.stop()
    totals = af.basket_totals(costs, n_items)
    income = (pd.Series(custom, index=totals.index) if custom else af.benchmark_for_dates(pd.Series(totals.index, index=totals.index), bench))
    aff = af.affordability_table(totals, bench, custom)
    summ = af.city_summary(totals, income)
    c = st.columns(len(cities))
    for col, (_, r) in zip(c, summ.iterrows()):
        col.metric(r["city"], f"PKR {r['latest_cost']:,.0f}", f"{r['latest_pct_of_income']:.0f}% of income", delta_color="off")
    st.caption("Latest week. Cost per month; percentage = basket / income benchmark in force that week.")
    a, b = st.columns(2)
    a.plotly_chart(viz.basket_line(totals), width="stretch")
    b.plotly_chart(viz.affordability_lines(aff), width="stretch")
    if not custom and (totals.index.max() >= pd.Timestamp("2026-07-01")):
        st.info("The ratio falls in the final week partly because the minimum-wage benchmark rises from Rs 37,000 to Rs 40,700 on 1 July 2026, "
                "not only because prices changed.")
    st.plotly_chart(viz.contribution_stack(af.contribution_by_city(costs)), width="stretch")
    st.subheader("City comparison")
    st.dataframe(summ.rename(columns={"vs_cheapest_pct": "% above cheapest city (avg)"}), hide_index=True, width="stretch")
    sel = st.selectbox("Commodity contribution for", ["All selected cities"] + cities)
    st.dataframe(af.contribution_table(costs, None if sel.startswith("All") else sel), hide_index=True, width="stretch")
    st.subheader("Income benchmarks used")
    st.dataframe(bench, hide_index=True, width="stretch")
    with st.expander("Assumptions and limitations"):
        st.markdown("""
- Basket quantities are assumptions (household of 6), not survey data. Edit them above.
- Income = **federal minimum wage** (a *floor*, not average income); provincial wages and informal incomes differ.
- One benchmark is applied to every city; local wages and cost of living (rent, transport) are not modelled.
- The basket measures cost of food only; it is not a nutrient-adequate Cost-of-Diet.
- PBS prices are market averages from sampled shops, not what every household pays.""")
    csv_button(totals.reset_index(), "Download basket totals", "basket_totals.csv")

# ============================================================== DOWNLOADS =====
elif page == "Downloads":
    st.title("Research data & downloads")
    st.subheader("Processed datasets")
    csv_button(clean, "Cleaned dataset - all items, 17 cities", "pbs_cleaned_all_items.csv")
    csv_button(food5, "Cleaned dataset - food, five cities", "pbs_cleaned_food_five_cities.csv")
    csv_button(fdf, "Currently filtered data (sidebar filters)", "pbs_filtered_view.csv")
    st.subheader("Analysis workbook and report")
    with st.spinner("Preparing ..."):
        frame, res, _, _ = run_models("change")
        avg = an.average_price_table(fdf, cities); rank = an.city_ranking(avg)
        an_all = an.anova_all_items(fdf, cities)
        co = af.basket_costs(fdf, af.default_basket_frame(food5), cities)
        bench = af.load_income_benchmarks()
        tot = af.basket_totals(co, co["item"].nunique())
        summ = af.city_summary(tot, af.benchmark_for_dates(pd.Series(tot.index, index=tot.index), bench))
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            an.summary_statistics(fdf).to_excel(xw, sheet_name="Summary stats", index=False)
            rank.to_excel(xw, sheet_name="City ranking", index=False)
            avg.round(2).to_excel(xw, sheet_name="Avg price by city")
            an_all.to_excel(xw, sheet_name="ANOVA", index=False)
            res.metrics.to_excel(xw, sheet_name="Model metrics", index=False)
            res.predictions.to_excel(xw, sheet_name="Test predictions", index=False)
            tot.reset_index().to_excel(xw, sheet_name="Basket totals", index=False)
            summ.to_excel(xw, sheet_name="Affordability", index=False)
            pd.DataFrame(quality["steps"]).to_excel(xw, sheet_name="Cleaning log", index=False)
        md = report.build_report(quality, rank, an_all, res, summ, (fdf["date"].min(), fdf["date"].max()), cities,
                                 dp.integrate_sources(clean, load_wfp())[1])
    st.download_button("Excel workbook (all results)", buf.getvalue(), "food_price_analysis.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.download_button("Markdown report", md.encode("utf-8"), "food_price_report.md", "text/markdown")
    with st.expander("Preview report"):
        st.markdown(md)

# =============================================================== ABOUT ========
else:
    st.title("About the research")
    st.markdown(f"""
**Project:** Food Price Prediction and Affordability Analysis in Pakistan Using Machine Learning and Data Analytics
(CSL-487, Fall 2026).  **Pipeline:** collection -> cleaning -> integration -> EDA -> statistics -> features -> models -> evaluation -> affordability -> dashboard.

**Why these five cities?** {', '.join(f'{c} ({config.CITY_REGION[c]})' for c in config.CITIES)} - one major city per region,
with complete data for all basket commodities. The PBS file contains 17 cities in total.

**Evaluation plan from the proposal:** time-ordered 80/20 split, 5-fold expanding-window time-series CV, MAE / RMSE / R2, naive
previous-week baseline, alpha = 0.05, train-vs-test comparison for overfitting.

**Known limitations**
- Only the PBS dataset was available; the WFP file must be added by the team (see Data & Quality).
- ~8 months of weekly data, so seasonal patterns cannot be learned and ML models struggle to beat the naive baseline.
- Predictions are estimates, not guarantees (proposal scope).
- The Tableau dashboard is a separate deliverable (see `tableau/` folder).
""")
