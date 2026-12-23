# Building the Tableau dashboard (proposal deliverable)
The `.twbx` file itself must be created in Tableau (Public or Desktop). Everything it needs is in `tableau/data/`
(regenerate with `python run_pipeline.py`).

| File | Use |
|---|---|
| `tableau_prices.csv` | Observed weekly prices: date, city, region, item, category, price_std, weekly_change |
| `tableau_forecasts.csv` | 4-week Random Forest forecasts with 80% band |
| `tableau_test_predictions.csv` | Actual vs predicted for the held-out weeks |
| `tableau_basket_costs.csv` | Basket cost by commodity/city/week |
| `tableau_affordability.csv` | Basket cost and % of minimum wage by city/week |
| `tableau_city_ranking.csv` | Cheapest/dearest city per commodity |

## Steps
1. Connect > Text file > `tableau_prices.csv`; add the other CSVs as separate data sources (relate on `city` + `item` + `date`).
2. Set `date` to Date type. Create parameters/filters: **Item** (single value dropdown), **City** (multi), **Date range**.
3. **Sheet 1 - Trends:** Columns `date` (week), Rows `AVG(price_std)`, Color `city`, filter Item.
4. **Sheet 2 - City map:** Region/city filled map (Tableau recognises Pakistani city names; use a bar chart if a city is not geocoded), colour = average price.
5. **Sheet 3 - Predictions:** `date` vs `actual` and `predicted` (dual line) from `tableau_test_predictions.csv`, plus `forecast` with `low_80`/`high_80` as a band.
6. **Sheet 4 - Affordability:** `pct_of_min_wage` by city over time; stacked bars of `cost` by item from `tableau_basket_costs.csv`.
7. Combine into one dashboard; set filters to *Apply to worksheets > All using related data sources*. Add a text box stating assumptions
   (basket = household of 6, minimum-wage benchmark, source PBS) and the finding that ML models did not beat the naive baseline.
8. Save as `.twbx` (Packaged workbook) and place it in this folder.
