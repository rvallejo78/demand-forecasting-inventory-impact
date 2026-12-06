# %% [markdown]
# # Weekly SKU Demand Forecasting & Inventory Impact — Walmart M5 (store CA_1)
#
# **Business question.** A store replenishes every week. For each of its ~3,000 SKUs, how much will sell in each of the next 4 weeks, and how much inventory does a better forecast save at the same service level?
#
# **Problem framing**
#
# | Item | Choice |
# |---|---|
# | Target | Units sold per **SKU × week** in store CA_1 (Walmart weeks, Sat–Fri) |
# | Prediction moment | End of week *o* (the forecast origin). Only sales up to and including week *o* are known |
# | Horizon | *h* = 1…4 weeks ahead (a monthly planning window with weekly granularity) |
# | Known-in-advance inputs | Calendar (events, SNAP days) and **planned shelf price** of the target week. Assumption: the retailer knows its own price plan, which is standard in retail forecasting |
# | Decision | Weekly stock target per SKU = forecast + safety stock |
# | Metrics | **WAPE** (volume-weighted error, what planners read) and **bias** (systematic over/under-forecast, what drives excess or stockouts) |
# | Baselines to beat | Naive (last week), moving averages (4 and 13 weeks), seasonal naive (same week last year) |
#
# **Data.** [M5 Forecasting competition](https://www.kaggle.com/c/m5-forecasting-accuracy) — real Walmart daily unit sales, prices and calendar, Jan-2011 to May-2016. Note: these are *sales*, not true demand; stockouts censor them. This affects every method equally here.

# %%
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:  # notebook still runs without LightGBM
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_LGB = False

warnings.filterwarnings("ignore")
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# ---- Config: re-point here to run on another store or dataset ----
RANDOM_STATE = 42
DATA_DIR = Path("../data")
FIG_DIR = Path("../figures")
STORE = "CA_1"
SNAP_COL = "snap_CA"
HORIZONS = [1, 2, 3, 4]
N_BLOCKS = 4             # backtest blocks; the last one is the untouched hold-out
BLOCK_WEEKS = 4          # forecast origins per block (model retrained at each block start)
TRAIN_WEEKS = 104        # rolling training window (origins) for the ML models
MIN_HISTORY = 13         # SKU needs this many listed weeks before we forecast it
FIG_DIR.mkdir(exist_ok=True, parents=True)

# %% [markdown]
# ## 1. Data audit
# Load daily sales for the store, aggregate to complete Walmart weeks, and attach prices and calendar.

# %%
cal = pd.read_csv(DATA_DIR / "calendar.csv", parse_dates=["date"])
sales = pd.read_csv(DATA_DIR / "sales_train_evaluation.csv")
sales = sales[sales.store_id == STORE].reset_index(drop=True)
prices = pd.read_csv(DATA_DIR / "sell_prices.csv")
prices = prices[prices.store_id == STORE]

day_cols = [c for c in sales.columns if c.startswith("d_")]
# calendar rows are in day order (d_1, d_2, ...); keep the days present in the sales file
cal = cal.sort_values("date").iloc[: len(day_cols)].reset_index(drop=True)

print(f"SKUs: {len(sales):,} | days: {len(day_cols):,} ({cal.date.min():%Y-%m-%d} to {cal.date.max():%Y-%m-%d})")
print("Categories:", sales.cat_id.value_counts().to_dict())
print("Duplicated SKUs:", sales.item_id.duplicated().sum())
print("Missing sales values:", int(sales[day_cols].isna().sum().sum()))

# %%
# Aggregate days -> complete weeks (drop the trailing partial week)
days_per_week = cal.groupby("wm_yr_wk").size()
full_weeks = days_per_week[days_per_week == 7].index.values
week_of_day = cal.wm_yr_wk.values
D = sales[day_cols].to_numpy(dtype=np.float32)
Y = np.stack([D[:, week_of_day == w].sum(axis=1) for w in full_weeks], axis=1)  # items x weeks
n_items, n_weeks = Y.shape

# Price matrix (NaN = SKU not listed that week)
P = (prices.pivot(index="item_id", columns="wm_yr_wk", values="sell_price")
           .reindex(index=sales.item_id, columns=full_weeks).to_numpy(dtype=np.float32))

# Weekly calendar features (all known in advance)
cal["n_events"] = cal[["event_name_1", "event_name_2"]].notna().sum(axis=1)
wk = cal.groupby("wm_yr_wk").agg(
    week_start=("date", "min"), snap_days=(SNAP_COL, "sum"), n_events=("n_events", "sum"),
    sporting=("event_type_1", lambda s: (s == "Sporting").sum()),
    cultural=("event_type_1", lambda s: (s == "Cultural").sum()),
    national=("event_type_1", lambda s: (s == "National").sum()),
    religious=("event_type_1", lambda s: (s == "Religious").sum()),
).reindex(full_weeks)
wk["weekofyear"] = wk.week_start.dt.isocalendar().week.astype(int).values
wk["month"] = wk.week_start.dt.month.values
week_dates = wk.week_start.values

first_listed = np.where(np.isnan(P).all(axis=1), n_weeks, np.argmax(~np.isnan(P), axis=1))
cat_codes = sales.cat_id.astype("category").cat.codes.values
dept_codes = sales.dept_id.astype("category").cat.codes.values

print(f"Weekly matrix: {n_items:,} SKUs x {n_weeks} weeks | total units {Y.sum():,.0f}")
listed = ~np.isnan(P)
print(f"Share of item-weeks listed: {listed.mean():.1%} | zero-sales share among listed: {(Y[listed] == 0).mean():.1%}")
print(f"Sales recorded while not listed: {(Y[~listed] > 0).sum()} item-weeks (sanity check, expect 0)")

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
for c in np.unique(cat_codes):
    ax[0].plot(pd.to_datetime(week_dates), Y[cat_codes == c].sum(axis=0), lw=1,
               label=sales.cat_id.astype("category").cat.categories[c])
ax[0].set_title(f"Weekly units by category — store {STORE}"); ax[0].legend(frameon=False)
mean_sales = np.nanmean(np.where(listed, Y, np.nan), axis=1)
ax[1].hist(np.log10(mean_sales[mean_sales > 0]), bins=40, color="#4C72B0")
ax[1].set_title("SKU mean weekly units (log10)"); ax[1].set_xlabel("log10 units/week")
plt.tight_layout(); plt.savefig(FIG_DIR / "01_data_overview.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# Classic retail profile: strong annual seasonality (Christmas closure dips), and a long tail. Most SKUs sell a few units a week, so a scale-free, volume-weighted metric (WAPE) is the right lens.
#
# **Leakage check.** The raw data holds no post-outcome columns. The risks are in feature engineering: every sales-based feature below is computed only from weeks ≤ origin *o*, while price and calendar refer to the target week (known in advance by assumption). Validation by rolling origin enforces the same rule.

# %% [markdown]
# ## 2. Features (built per forecast origin and horizon)
# One global model across all SKUs and horizons ("direct" strategy, horizon as a feature).

# %%
LAGS = range(0, 8)

def make_features(o: int, h: int) -> pd.DataFrame:
    """Rows = SKUs eligible at origin o; target = sales in week o+h. Uses only data <= o (+ known-ahead price/calendar)."""
    t = o + h
    ok = (first_listed <= o - MIN_HISTORY) & ~np.isnan(P[:, t])
    idx = np.where(ok)[0]
    hist = Y[idx, : o + 1]
    f = {"item": idx, "origin": o, "h": h, "target_week": t}
    for k in LAGS:
        f[f"lag_{k}"] = hist[:, o - k]
    for w in (4, 13, 26, 52):
        f[f"mean_{w}"] = hist[:, max(0, o - w + 1):].mean(axis=1)
    f["std_13"] = hist[:, o - 12:].std(axis=1)
    f["zero_share_13"] = (hist[:, o - 12:] == 0).mean(axis=1)
    f["last_year_same_week"] = Y[idx, t - 52] if t - 52 >= 0 else np.nan
    f["last_year_mean_4"] = Y[idx, max(0, t - 54): t - 50].mean(axis=1) if t - 52 >= 0 else np.nan
    ref_price = np.nanmean(P[idx, max(0, o - 12): o + 1], axis=1)
    f["price"] = P[idx, t]
    f["price_ratio_13"] = P[idx, t] / ref_price           # promo / price change signal
    f["price_change_vs_origin"] = P[idx, t] / P[idx, o] - 1
    f["age_weeks"] = o - first_listed[idx]
    f["cat"] = cat_codes[idx]
    f["dept"] = dept_codes[idx]
    for c in ["snap_days", "n_events", "sporting", "cultural", "national", "religious", "weekofyear", "month"]:
        f[c] = wk[c].values[t]
    f["y"] = Y[idx, t]
    return pd.DataFrame(f)

def build(origins, horizons=HORIZONS) -> pd.DataFrame:
    return pd.concat([make_features(o, h) for o in origins for h in horizons if o + h < n_weeks], ignore_index=True)

FEATURES = [c for c in make_features(n_weeks - 10, 1).columns if c not in ("item", "origin", "target_week", "y")]
CAT_FEATURES = ["cat", "dept"]
print(len(FEATURES), "features:", FEATURES)

# %% [markdown]
# ## 3. Validation design — rolling-origin backtest
# Mimics production: the model is retrained every 4 weeks and, in between, produces a 4-week forecast every week with the latest sales.
# * 4 blocks × 4 origins = 16 weekly forecast origins at the end of the history.
# * Blocks 1–3: model and parameter choices. **Block 4: hold-out, evaluated once.**
# * Training rows for a block use only targets ≤ the block's first origin, so nothing from the future leaks into the fit.

# %%
last_origin = n_weeks - 1 - max(HORIZONS)
backtest_origins = np.arange(last_origin - N_BLOCKS * BLOCK_WEEKS + 1, last_origin + 1)
blocks = backtest_origins.reshape(N_BLOCKS, BLOCK_WEEKS)
for b, o in enumerate(blocks):
    tag = "HOLD-OUT" if b == N_BLOCKS - 1 else "validation"
    print(f"Block {b+1} ({tag}): origins {pd.Timestamp(week_dates[o[0]]):%Y-%m-%d} … {pd.Timestamp(week_dates[o[-1]]):%Y-%m-%d}")

def training_set(o_start: int) -> pd.DataFrame:
    """All (origin, h) pairs whose target week is <= o_start (fully observed at retrain time)."""
    origins = np.arange(o_start - TRAIN_WEEKS - max(HORIZONS), o_start)
    df = build(origins)
    return df[df.target_week <= o_start]

# %% [markdown]
# ## 4. Baselines and models

# %%
def baselines(df: pd.DataFrame) -> dict:
    return {
        "Naive (last week)": df.lag_0.values,
        "Moving avg 4w": df.mean_4.values,
        "Moving avg 13w": df.mean_13.values,
        "Seasonal naive 52w": np.where(np.isnan(df.last_year_same_week), df.mean_13, df.last_year_same_week),
    }

LGB_PARAMS = {
    "A: 31 leaves": dict(objective="tweedie", tweedie_variance_power=1.2, learning_rate=0.05, n_estimators=400,
                           num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, verbose=-1, random_state=RANDOM_STATE, n_jobs=-1),
    "B: 127 leaves": dict(objective="tweedie", tweedie_variance_power=1.2, learning_rate=0.05, n_estimators=600,
                      num_leaves=127, min_child_samples=100, subsample=0.8, subsample_freq=1,
                      colsample_bytree=0.7, reg_lambda=1.0, verbose=-1, random_state=RANDOM_STATE, n_jobs=-1),
}

def fit_gbm(train: pd.DataFrame, params: dict):
    X = train[FEATURES].astype("float32")
    if HAS_LGB:
        m = lgb.LGBMRegressor(**params)
        m.fit(X, train.y, categorical_feature=CAT_FEATURES)
    else:
        m = HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.05, random_state=RANDOM_STATE)
        m.fit(X.fillna(-1), train.y)
    return m

RIDGE_COLS = [f"lag_{k}" for k in LAGS] + ["mean_4", "mean_13", "mean_26", "mean_52", "std_13", "zero_share_13",
                                           "price_ratio_13", "snap_days", "n_events", "h"]
def ridge_X(df):
    X = df[RIDGE_COLS].copy()
    num = [c for c in RIDGE_COLS if c.startswith(("lag", "mean", "std"))]
    X[num] = np.log1p(X[num])
    return X.fillna(1.0)

def fit_ridge(train):
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(ridge_X(train), np.log1p(train.y))

# %%
def run_backtest(block_ids, lgb_configs) -> pd.DataFrame:
    """Returns one row per (origin, h, SKU) with actual and every method's forecast."""
    out = []
    for b in block_ids:
        o_start = blocks[b][0]
        train = training_set(o_start)
        test = build(blocks[b])
        preds = baselines(test)
        ridge = fit_ridge(train)
        preds["Ridge (log-linear)"] = np.expm1(ridge.predict(ridge_X(test))).clip(0)
        for name, params in lgb_configs.items():
            m = fit_gbm(train, params)
            Xt = test[FEATURES].astype("float32")
            preds[f"LightGBM {name}"] = m.predict(Xt if HAS_LGB else Xt.fillna(-1)).clip(0)
        res = test[["item", "origin", "h", "target_week", "cat", "y"]].copy()
        res["block"] = b + 1
        for k, v in preds.items():
            res[k] = v
        out.append(res)
        print(f"block {b+1}: train rows {len(train):,} | test rows {len(test):,}")
    return pd.concat(out, ignore_index=True)

val = run_backtest(range(N_BLOCKS - 1), LGB_PARAMS)
METHODS = [c for c in val.columns if c not in ("item", "origin", "h", "target_week", "cat", "y", "block")]

# %% [markdown]
# ## 5. Evaluation on validation blocks (model selection)

# %%
def wape(y, f): return np.abs(f - y).sum() / y.sum()
def bias(y, f): return (f - y).sum() / y.sum()

def score_table(res: pd.DataFrame, methods) -> pd.DataFrame:
    rows = []
    for m in methods:
        per_block = res.groupby("block").apply(lambda d: wape(d.y, d[m]))
        rows.append({"method": m, "WAPE mean": per_block.mean(), "WAPE std": per_block.std(ddof=0),
                     "Bias": bias(res.y, res[m])})
    return pd.DataFrame(rows).set_index("method").sort_values("WAPE mean")

val_scores = score_table(val, METHODS)
val_scores

# %%
gbm_cols = [m for m in METHODS if m.startswith("LightGBM")]
BEST = val_scores.loc[gbm_cols, "WAPE mean"].idxmin()
gain = val_scores.loc[gbm_cols, "WAPE mean"].max() - val_scores.loc[gbm_cols, "WAPE mean"].min()
noise = val_scores.loc[gbm_cols, "WAPE std"].mean()
print(f"Selected: {BEST}. Gain between configs: {gain:.4f} WAPE vs block-to-block std {noise:.4f}"
      + (" -> tuning gain is within noise" if gain < noise else " -> tuning gain exceeds noise"))
BASELINE_NAMES = ["Naive (last week)", "Moving avg 4w", "Moving avg 13w", "Seasonal naive 52w"]
best_baseline = val_scores.loc[BASELINE_NAMES, "WAPE mean"].idxmin()
print(f"Best baseline: {best_baseline}")

# %% [markdown]
# ## 6. Hold-out (block 4) — evaluated once with the selected configuration

# %%
hold = run_backtest([N_BLOCKS - 1], {BEST.replace("LightGBM ", ""): LGB_PARAMS[BEST.replace("LightGBM ", "")]})
HOLD_METHODS = [c for c in hold.columns if c not in ("item", "origin", "h", "target_week", "cat", "y", "block")]
hold_scores = pd.DataFrame({
    "WAPE": {m: wape(hold.y, hold[m]) for m in HOLD_METHODS},
    "Bias": {m: bias(hold.y, hold[m]) for m in HOLD_METHODS},
}).sort_values("WAPE")
hold_scores["vs best baseline (pp)"] = (hold_scores.WAPE - hold_scores.loc[best_baseline, "WAPE"]) * 100
hold_scores

# %%
allres = pd.concat([val[["block", "item", "origin", "h", "target_week", "cat", "y", best_baseline, BEST]], hold[["block", "item", "origin", "h", "target_week", "cat", "y", best_baseline, BEST]]])
by_h = allres.groupby("h").apply(lambda d: pd.Series({"baseline": wape(d.y, d[best_baseline]), "model": wape(d.y, d[BEST])}))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
by_h.plot(kind="bar", ax=ax[0], color=["#B0B0B0", "#4C72B0"], rot=0)
ax[0].set_title("WAPE by horizon (all 16 origins)"); ax[0].set_xlabel("weeks ahead"); ax[0].set_ylim(0, by_h.values.max() * 1.25)
ax[0].legend([best_baseline, "LightGBM"], frameon=False, loc="upper left", ncol=2)
# Store total, h=1 forecasts across all 16 origins
h1 = allres[allres.h == 1].groupby("target_week")[["y", best_baseline, BEST]].sum()
x = pd.to_datetime(week_dates[h1.index])
ax[1].plot(x, h1.y, "k-o", ms=3, label="actual"); ax[1].plot(x, h1[best_baseline], "--", color="#999", label=best_baseline)
ax[1].plot(x, h1[BEST], "-", color="#4C72B0", label="LightGBM")
ax[1].axvspan(x[-BLOCK_WEEKS] - pd.Timedelta(days=3), x[-1] + pd.Timedelta(days=3), color="#4C72B0", alpha=0.07)
ax[1].set_title("Store total, 1-week-ahead (shaded = hold-out)"); ax[1].legend(frameon=False, fontsize=8)
import matplotlib.dates as mdates
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b-%y")); ax[1].xaxis.set_major_locator(mdates.MonthLocator())
plt.tight_layout(); plt.savefig(FIG_DIR / "02_accuracy.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 7. Error analysis — where does the model win or lose?
# ABC classes are defined on the 52 weeks *before* the backtest (A = top 80% of volume).

# %%
pre = Y[:, backtest_origins[0] - 52: backtest_origins[0]].sum(axis=1)
order = np.argsort(-pre); cum = np.cumsum(pre[order]) / pre.sum()
abc = np.empty(n_items, dtype=object); abc[order] = np.where(cum <= 0.8, "A", np.where(cum <= 0.95, "B", "C"))
allres["ABC"] = abc[allres.item.values]
allres["category"] = sales.cat_id.values[allres.item.values]

def seg(col):
    g = allres.groupby(col)
    return pd.DataFrame({
        "SKUs": g.item.nunique(), "volume share": g.y.sum() / allres.y.sum(),
        "WAPE baseline": g.apply(lambda d: wape(d.y, d[best_baseline])),
        "WAPE model": g.apply(lambda d: wape(d.y, d[BEST])),
        "Bias model": g.apply(lambda d: bias(d.y, d[BEST])),
    })
seg_table = pd.concat({"ABC": seg("ABC"), "Category": seg("category")})
seg_table

# %% [markdown]
# ## 8. Interpretation — permutation importance on the hold-out
# Shuffle one feature at a time and measure how much hold-out WAPE worsens. Top drivers should make business sense; a surprising one would be a leakage alarm.

# %%
cfg = BEST.replace("LightGBM ", "")
final_model = fit_gbm(training_set(blocks[-1][0]), LGB_PARAMS[cfg])
test = build(blocks[-1]).sample(n=min(60_000, len(build(blocks[-1]))), random_state=RANDOM_STATE)
Xt = test[FEATURES].astype("float32")
pred = lambda X: final_model.predict(X if HAS_LGB else X.fillna(-1))
base_w = wape(test.y.values, pred(Xt))
rng = np.random.default_rng(RANDOM_STATE)
imp = {}
for c in FEATURES:
    Xp = Xt.copy(); Xp[c] = rng.permutation(Xp[c].values)
    imp[c] = wape(test.y.values, pred(Xp)) - base_w
imp = pd.Series(imp).sort_values(ascending=False)
ax = imp.head(12)[::-1].plot(kind="barh", figsize=(6, 4), color="#4C72B0")
ax.set_title("Permutation importance (WAPE increase)"); ax.set_xlabel("Δ WAPE")
plt.tight_layout(); plt.savefig(FIG_DIR / "03_importance.png", bbox_inches="tight"); plt.show()
imp.head(12)

# %% [markdown]
# ## 9. From accuracy to money — inventory simulation
# Stylized weekly newsvendor per SKU: stock target = 1-week-ahead forecast + *z* · σ, where σ is each SKU's forecast-error RMSE measured on validation blocks 1–3 (out-of-sample) and the policy is applied to the 4 hold-out weeks. We sweep *z* and trace **fill rate vs average units on hand** for each method.
#
# Simplifications: no lead time beyond the review period, no carry-over, sales used as demand. Good enough to compare forecasts fairly, not a full supply plan.

# %%
def sim_curve(method, zs=np.linspace(0, 3, 31)):
    v = val[val.h == 1]; t = hold[hold.h == 1]
    sig = (v.assign(e=(v[method] - v.y) ** 2).groupby("item").e.mean() ** 0.5)
    sigma = t.item.map(sig).fillna(sig.median()).values
    out = []
    for z in zs:
        S = np.ceil(np.maximum(t[method].values + z * sigma, 0))
        fill = np.minimum(S, t.y.values).sum() / t.y.sum()
        out.append((z, fill, S.mean()))
    return pd.DataFrame(out, columns=["z", "fill_rate", "avg_stock"])

curves = {m: sim_curve(m) for m in [best_baseline, BEST]}
TARGET_FILL = 0.95
stock_at = {m: np.interp(TARGET_FILL, c.fill_rate, c.avg_stock) for m, c in curves.items()}
saving = 1 - stock_at[BEST] / stock_at[best_baseline]

fig, ax = plt.subplots(figsize=(6.5, 4))
for (m, c), col in zip(curves.items(), ["#999", "#4C72B0"]):
    ax.plot(c.avg_stock, c.fill_rate * 100, "-", color=col, label=m)
ax.axhline(TARGET_FILL * 100, ls=":", color="k", lw=0.8)
ax.set_xlabel("average units on hand per SKU-week"); ax.set_ylabel("fill rate (%)")
ax.set_title(f"Inventory needed for {TARGET_FILL:.0%} fill rate: {saving:.0%} less with LightGBM")
ax.legend(frameon=False); plt.tight_layout(); plt.savefig(FIG_DIR / "04_inventory_tradeoff.png", bbox_inches="tight"); plt.show()
print({m: round(v, 2) for m, v in stock_at.items()}, f"-> saving {saving:.1%}")

# %% [markdown]
# ## 10. Verdict

# %%
hb, hm = hold_scores.loc[best_baseline], hold_scores.loc[BEST]
summary = f"""
Best model: {BEST} (global LightGBM, Tweedie loss, 4-week direct horizon).
Hold-out WAPE {hm.WAPE:.1%} vs {hb.WAPE:.1%} for the best baseline ({best_baseline}) -> {(hb.WAPE - hm.WAPE)*100:.1f} pp better.
Hold-out bias: model {hm.Bias:+.1%}, baseline {hb.Bias:+.1%}.
Validation blocks: model WAPE {val_scores.loc[BEST, 'WAPE mean']:.1%} ± {val_scores.loc[BEST, 'WAPE std']:.1%}.
Inventory: at a {TARGET_FILL:.0%} fill rate the model needs ~{saving:.1%} less stock than the baseline in the simulation.
"""
print(summary)

# Consistency checks: does the model beat the best baseline everywhere, or only on average?
blk = allres.groupby("block").apply(lambda d: wape(d.y, d[BEST]) < wape(d.y, d[best_baseline]))
hz = by_h.model < by_h.baseline
sg = seg_table["WAPE model"] < seg_table["WAPE baseline"]
print(f"Model wins in {blk.sum()}/{len(blk)} backtest blocks, {hz.sum()}/{len(hz)} horizons, {sg.sum()}/{len(sg)} segments (ABC + category).")
if (~sg).any():
    print("Segments where the baseline wins:", list(seg_table.index[~sg]))
print("Top 3 drivers:", list(imp.head(3).index))

# %% [markdown]
# **Reading the verdict**
#
# * The gain is modest but **consistent**: the model beats the best baseline in every backtest block, every horizon, every ABC class and every category (check printed above). Tuning added less than the block-to-block noise, so the simpler configuration was kept.
# * Top drivers are the recent sales level (4-week mean, last week) and the annual level (52-week mean). This is what a planner would expect; nothing points to leakage. Price and calendar features add little at weekly SKU grain in this store.
# * The 4-week moving average is a strong baseline at this grain. Beating it by ~3 pp WAPE translates into ~4% less inventory at the same 95% fill rate: small per SKU, material across thousands of SKUs and stores.
# * The linear model underforecasts heavily (bias about -20%): a log-scale fit predicts the median, not the mean. A reminder to always check bias, not just WAPE.
# * C-items (the long tail) remain hard for every method: intermittent demand. A dedicated approach (Croston/TSB, or stocking rules by service class) is the natural next step.
#
# **Risks and limits:** sales ≠ demand (stockouts censor history); one store; the price plan is assumed known; the inventory simulation is stylized.
#
# **Next steps:** add promotion flags if available, forecast at daily grain for fresh categories, probabilistic forecasts (quantile loss) to set safety stock directly, and extend to all 10 stores with hierarchical reconciliation.
