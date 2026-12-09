# UI contract
Single page: date control, overview metrics, bottom power law (daily price, selected curve, all anchors and comparison bars/table), bottom cycles, halving cycles, methodology. Log price axes; solid observations, dashed projections. Historical bottom-cycle lines start at 1×. Both cycle tables have identical columns. Date encoded in URL; legacy model parameters ignored. Preserve section order and calculations unless explicitly requested. Plotly hover, zoom and modebar PNG export; CSV downloads for cycle tables. Wide tables scroll horizontally on small screens.

Power-law chart initial display begins January 1, 2014, or the earliest available observation if later, and extends through the projected bottom (or analysis date if later). This is a display-only restriction; regression inputs and time origin are unchanged.

Add historical bottom forecast accuracy table and downside-adjusted scenario between overview and power-law chart. Existing chart model selection and tables unchanged.

Model selection is always automatic: lowest projected next bottom across available combinations. No model dropdown or manual refresh button. Routine source and selection captions are hidden; retrieval failure warnings remain. Browser reload uses the existing automatic cache policy.

v1.7: Show power-decay error and adjusted target in the historical accuracy section. Overlay solid historical and dashed projected amber segments on the existing power-law chart, with target date, price and adjustment in the legend.

## v1.9
Top overview replaces Price / bottom with the adjusted projected next bottom and date; removes duplicate unadjusted projection tile. Date uses rounded mean observed bottom-to-bottom intervals. If adjusted model is unavailable, show N/A. Existing annualized return remains unadjusted and is labeled accordingly.

## v1.10
Overview uses four metrics in one row: Bitcoin price, Modeled bottom, adjusted Projected next bottom, and Average cycle length. Remove above-bottom percentage, ATH drawdown, annualized return to unadjusted bottom, and routine overview disclaimer. No model or cycle table changes.

## v1.11
Extend the existing power-law chart to three future cycle bottoms using the same rounded mean observed cycle interval. Recursively fit the latest two observed or projected adjusted anchors for each next baseline; apply the original observed-error power decay at successive cycle indices, without treating forecasts as observed errors. Mark and label all adjusted projections. Preserve the first forecast, overview, and cycle comparison calculations.
