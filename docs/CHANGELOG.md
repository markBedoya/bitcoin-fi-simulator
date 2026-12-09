# Changelog
## 1.0
Replace legacy fair-value simulator with single-page cycle analytics. Retain Coin Metrics pipeline and add labeled fallback. Exact daily boundaries supersede earlier PNG duration estimates. Add model and UI contracts and offline regression tests.

## 1.1
Fix Plotly log-axis annotation coordinates. Fill missing API/cache dates from the bundled uploaded history without overriding overlapping API observations. Keep latest-date links dynamic and reset the default date on manual refresh. No changes to cycle formulas or tables.

## 1.2
Use uploaded daily reference series on available dates from 2025 onward, including overlaps with API, while retaining historical API anchors and newer API observations. Explicitly disclose source precedence. Add projected bottom date and price to legend. Reset calendar on refresh and follow latest date when selected. No changes to regression or cycle formulas.

## 1.3
Start the power-law chart and daily price trace on January 1, 2014, or the earliest available observation if later. Set the initial visible x-axis range through the projected bottom. Preserve the genesis-based regression time origin and all v1.2 corrections.

## 1.4
Fix the provisional 2026 anchor to November 20, 2026 at $58,287.09, without modifying daily observations. Apply only once that date is present in the selected history. Future lows do not replace the fixed anchor automatically.

## 1.5
Remove fixed 2026 anchor; restore dynamic minimum detection. Add sequential two-anchor backtest and worst historical undershoot stress scenario.

## 1.6
Default to dynamic lowest projected next-bottom model across all available combinations. Preserve explicit manual choices and shareable Auto links. No changes to data sources, regression, backtest or cycle forecast formulas.

## v1.7
- Add dynamic power-decay error adjustment and piecewise overlay on existing power-law graph; preserve original cycle forecasts.

## v1.8
- Remove manual refresh, routine source captions, model dropdown and redundant selection caption. Always select the lowest projected bottom; ignore legacy model URL parameters. Preserve date control, retrieval warnings, cache policy and all calculations.

## v1.9
- Promote power-decay-adjusted next bottom and average-cycle target date to the top overview; remove ratio and duplicate projection tile.
- Label existing unadjusted annualized return explicitly. No model changes.

## v1.10
Overview uses four metrics in one row: Bitcoin price, Modeled bottom, adjusted Projected next bottom, and Average cycle length. Remove above-bottom percentage, ATH drawdown, annualized return to unadjusted bottom, and routine overview disclaimer. No model or cycle table changes.

## v1.11
Extend the existing power-law chart to three future cycle bottoms using the same rounded mean observed cycle interval. Recursively fit the latest two observed or projected adjusted anchors for each next baseline; apply the original observed-error power decay at successive cycle indices, without treating forecasts as observed errors. Mark and label all adjusted projections. Preserve the first forecast, overview, and cycle comparison calculations.
