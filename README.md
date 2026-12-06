# Weekly SKU Demand Forecasting & Inventory Impact (Walmart M5)

**How much will each of ~3,000 SKUs sell in each of the next 4 weeks, and how much inventory does a better forecast save?**

This project builds a production-style weekly forecast for one Walmart store (CA_1) using real sales data from the M5 competition. It goes past model accuracy: it measures the result against strong baselines with a rolling-origin backtest and translates the accuracy gain into inventory at a target service level.

![Accuracy](figures/02_accuracy.png)

## Results (hold-out: the last 4 forecast origins, touched once)

| Method | WAPE | Bias |
|---|---|---|
| **LightGBM (global, Tweedie, direct 1–4 weeks)** | **35.5%** | **−1.4%** |
| Moving average 4 weeks (best baseline) | 38.3% | −2.5% |
| Ridge (log-linear) | 38.7% | −20.6% |
| Moving average 13 weeks | 39.9% | −5.4% |
| Naive (last week) | 43.2% | −2.5% |
| Seasonal naive (same week last year) | 59.2% | −2.7% |

* **2.8 pp lower WAPE** than the best baseline on the hold-out (36.7% ± 0.5% across validation blocks).
* The gain is **consistent**: the model wins in 4/4 backtest blocks, 4/4 horizons, all ABC classes and all categories.
* **~4% less inventory at a 95% fill rate** in a weekly stocking simulation.

![Inventory trade-off](figures/04_inventory_tradeoff.png)

## Approach

1. **Problem framing.** Forecast at the end of each week for the next 1–4 weeks, SKU × store grain. Only sales up to the forecast origin are used. Price plan and calendar (events, SNAP days) of the target week are treated as known in advance.
2. **Data audit.** Daily sales aggregated to complete Walmart weeks; listing status taken from price availability; leakage review of every feature.
3. **Validation that mimics production.** Rolling-origin backtest: 16 weekly origins in 4 blocks, model retrained at the start of each block. Blocks 1–3 for model choices, block 4 as an untouched hold-out.
4. **Baselines first.** Naive, moving averages, seasonal naive. Then a log-linear Ridge and a global LightGBM with Tweedie loss (one model for all SKUs and horizons).
5. **Error analysis.** By horizon, ABC class and category.
6. **Interpretation.** Permutation importance on the hold-out: the recent and annual sales levels dominate, which makes business sense.
7. **Business translation.** Per-SKU safety stock from out-of-sample errors; fill rate vs. average stock curve for model and baseline.

## Repository

```
├── notebooks/demand_forecast_m5.ipynb   # full analysis, runs top to bottom
├── notebooks/demand_forecast_m5.py      # same notebook as a plain Python script
├── figures/                             # charts used in this README
├── get_data.py                          # downloads the M5 data into ./data
└── requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
python get_data.py
cd notebooks && jupyter notebook demand_forecast_m5.ipynb
```

Runs in about 10 minutes on a laptop (2 cores). Change `STORE` in the config cell to forecast another store.

## Limitations and next steps

* Sales are not demand: stockouts censor history (true for every method compared here).
* Single store; the inventory simulation is stylized (no lead time beyond the review period, no carry-over).
* Next: intermittent-demand methods for the long tail, quantile forecasts to set safety stock directly, daily grain for fresh categories, and all 10 stores with hierarchical reconciliation.

## About

Built by **Rodrigo Vallejo Pereira**: ~20 years in demand planning and S&OP (Natura, Shopee), PhD in Chemical Engineering (University of São Paulo). Available for freelance demand forecasting, inventory optimization and S&OP analytics projects.

Data: [M5 Forecasting – Accuracy](https://www.kaggle.com/c/m5-forecasting-accuracy) (Walmart, via Kaggle).
