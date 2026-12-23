# Viva guide - understand every part

## 1. The story in one minute
We took PBS weekly prices (17 cities, 52 items, 35 weeks), cleaned them, compared five cities, tested differences statistically,
trained three regression models against a naive baseline, and measured how much of a minimum wage an essential food basket consumes.
The honest headline: cities genuinely differ in price, food takes a large share of a minimum wage, and **short, flat weekly data
makes prices very hard to beat a "same as last week" forecast**.

## 2. Module by module
**config.py** - single source of truth (cities, basket, alpha, split). *Why:* no magic numbers; any assumption can be pointed to.

**data_processing.py** - Stage 1-3.
* Reads PBS long format (3 rows per city-item-week: min/avg/max) and reshapes to 1 row with `unstack`.
* Zero prices -> missing (PBS prints 0 when an item wasn't priced). Rice IRRI-6/9 is zero for ALL weeks in Lahore/Gujranwala/Sialkot, so it is dropped, not imputed.
* Interpolation only for gaps <= 2 weeks inside a series (0 rows needed here; the code is real, the data simply had none).
* Unit standardisation: `20 Kg` bag -> PKR/kg; `5 Litre Tin` -> PKR/litre; `390 gm` -> PKR/kg (regex on unit and description).
* Outliers: flagged (>40% weekly jump, Tukey IQR on log price) but **kept** - tomato prices really did jump in July 2026 across all cities. Deleting them would hide real market behaviour.
* WFP: loader + compatibility report + integration of only matching city/commodity/unit/month. Not run on real WFP data (file not supplied).

**analysis.py** - Stage 4-5. ANOVA (cities), Tukey (which pairs), Kruskal-Wallis (non-parametric check), Welch and paired t-tests, Pearson, Holm correction,
price index (100 = five-city average), plain-language interpretation functions.

**models.py** - Stage 6-8.
* One *pooled* model per algorithm (5 cities x 29 items; city/item one-hot). 35 weeks per series is too short for 145 separate models.
* Features: lag 1-3, rolling mean/std of the last 3 weeks, two % changes, deviation from the rolling mean, month, week of year. All use only past data.
* Split: first 80% of weeks train, last 20% test (chronological). CV: 5 expanding windows inside the training weeks. Hyper-parameters: RF depth/leaf, KNN k/weights.
* Baselines: naive last-week and 3-week moving average.
* Two target formulations: price level, or price ratio vs last week (default). Chosen beforehand for a methodological reason (trees/KNN cannot predict outside the training price range), not by peeking at test scores; both are reported.

**affordability.py** - basket (household of 6, assumptions!) x price per standard unit, divided by minimum wage in force that week.

**visualizations.py / app.py / report.py** - presentation only. `app.py` calls the other modules; the notebook calls the same modules, so numbers agree everywhere.

## 3. Likely viva questions
**Why does R2 = 0.999 not mean the model is excellent?** Pooling mutton (PKR 2000+) with salt (PKR 95) makes most variance "which commodity is it". Even "repeat last week" scores 0.9996. We therefore also report MAE/RMSE/MAPE, `R2_change` and per-commodity errors.

**Did your models beat the baseline?** No. Best ML RMSE 15.89 (KNN) vs naive 15.75; RF MAE 5.22 vs naive 4.75. ~70% of weekly prices are unchanged, history is 8 months, and the final test week contains a 100-200% tomato jump no model could foresee. Proposal risk #5 (volatile prices) anticipated this.

**Why is a time-based split necessary?** Random splitting would let the model see the future (a Tuesday's neighbours in both sets), inflating scores. Lag features + chronological split = no leakage; verified in `tests/test_core.py`.

**Why was Linear Regression worse in "ratio" mode?** The ratio target is almost always ~1; a linear fit to noisy lag differences can produce extreme ratios for volatile items. Tree and KNN average neighbours, so they stay near 1.

**Why ANOVA and also Kruskal-Wallis? What is the caveat?** ANOVA assumes independent, roughly normal groups. Weekly prices are autocorrelated, so p-values are optimistic; Kruskal-Wallis, effect size (eta^2) and Holm correction add robustness. We also show a paired t-test because the same weeks are observed in both cities.

**Independent vs paired t-test?** Same weeks in both cities -> paired is more appropriate; independent is shown because the proposal requires it and to show how conclusions can differ (Karachi vs Lahore tomatoes: independent p=0.26, paired p=0.002).

**Why not PCA?** We computed it: 5 components are needed for 90% variance, so features aren't very redundant; not applied (PCA would also reduce interpretability).

**Why one basket rice = Basmati?** IRRI rice is missing for Lahore; Basmati (broken) exists for all five.

**What are the limitations of affordability?** Quantities are assumptions; minimum wage is a floor not an average; same wage for all cities; food-only, not nutritional adequacy. Last-week ratio drops partly because the wage benchmark rises on 1 July 2026.

**Where is WFP?** Not supplied; code ready; must be downloaded from HDX. Be upfront about this.

## 4. Demo script (5 minutes)
Overview -> Data & Quality (cleaning log, Rice IRRI drop, WFP status) -> City Comparison (select Tomatoes, show heatmap) -> Statistical Analysis (ANOVA tab, read interpretation) ->
Price Prediction (metrics table, baseline warning, what-if form) -> Affordability (edit a quantity, switch to custom income) -> Downloads.
