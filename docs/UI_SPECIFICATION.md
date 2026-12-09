# UI contract
Single page: date and model controls, overview metrics, bottom power law (daily price, selected curve, all anchors and comparison bars/table), bottom cycles, halving cycles, methodology. Log price axes; solid observations, dashed projections. Historical bottom-cycle lines start at 1×. Both cycle tables have identical columns. Date and model encoded in URL. Preserve section order and calculations unless explicitly requested. Plotly hover, zoom and modebar PNG export; CSV downloads for cycle tables. Wide tables scroll horizontally on small screens.

Power-law chart initial display begins January 1, 2014, or the earliest available observation if later, and extends through the projected bottom (or analysis date if later). This is a display-only restriction; regression inputs and time origin are unchanged.

Add historical bottom forecast accuracy table and downside-adjusted scenario between overview and power-law chart. Existing chart model selection and tables unchanged.

Default model mode is Auto — Most conservative, recomputed for the selected date and refreshed data. Explicit manual choices remain pinned while available; unavailable choices fall back to Auto. URL model=auto preserves automatic behavior; explicit anchor links remain manual.

v1.7: Show power-decay error and adjusted target in the historical accuracy section. Overlay solid historical and dashed projected amber segments on the existing power-law chart, with target date, price and adjustment in the legend.
