import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="USD/JPY International Finance Dashboard",
    page_icon="💱",
    layout="wide",
)

st.title("USD/JPY — International Finance Dashboard")
st.caption("JPY per 1 USD | FRED data | Monthly frequency | US vs Japan")

# Japan CPI series below is an index series (not an inflation-rate series).
# FRED currently reports CPALTT01JPM661S only through Apr 2022; the app
# displays the actual common data coverage and warns about this limitation.
SERIES = {
    "spot": ["DEXJPUS"],
    "cpi_us": ["CPIAUCSL"],
    "cpi_jp": ["CPALTT01JPM661S", "JPNCPIALLMINMEI"],
    "rate_us": ["IR3TIB01USM156N", "TB3MS"],
    "rate_jp": ["IR3TIB01JPM156N", "IRSTCI01JPM156N"],
}

LABELS = {
    "spot": "USD/JPY spot (JPY per USD)",
    "cpi_us": "US CPI (index)",
    "cpi_jp": "Japan CPI (index)",
    "rate_us": "US 3-month interest rate (%)",
    "rate_jp": "Japan 3-month interest rate (%)",
}

def fetch_fred(series_id: str) -> pd.Series:
    """Download one FRED series and return a clean numeric time series."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    raw = pd.read_csv(url)
    if raw.empty or len(raw.columns) < 2:
        raise ValueError(f"FRED returned no usable data for {series_id}")

    date_col = raw.columns[0]
    value_col = raw.columns[1]
    dates = pd.to_datetime(raw[date_col], errors="coerce")
    values = pd.to_numeric(raw[value_col], errors="coerce")
    series = pd.Series(values.to_numpy(), index=dates, name=series_id)
    series = series[~series.index.isna()].dropna().sort_index()
    if series.empty:
        raise ValueError(f"No numeric observations found for {series_id}")
    return series


@st.cache_data(ttl=86400, show_spinner="Downloading FRED data...")
def load_fred_data():
    monthly = {}
    selected_ids = {}
    failures = {}

    for key, candidates in SERIES.items():
        for series_id in candidates:
            try:
                s = fetch_fred(series_id)
                # Convert daily/weekly observations to month-start averages;
                # monthly CPI and interest-rate observations remain monthly.
                s = s.resample("MS").mean()
                if s.dropna().empty:
                    raise ValueError("No usable monthly observations")
                monthly[key] = s.rename(key)
                selected_ids[key] = series_id
                break
            except Exception as exc:
                failures[series_id] = str(exc)

        if key not in monthly:
            raise RuntimeError(
                f"Could not load {key}. Tried {candidates}. Errors: {failures}"
            )

    # Keep the common dates so every comparison uses the same observations.
    data = pd.concat(monthly.values(), axis=1, join="inner").dropna()
    data.index.name = "date"
    if data.empty:
        raise RuntimeError("The selected FRED series have no common observations.")
    return data, selected_ids


with st.sidebar:
    st.header("Dashboard controls")
    st.write("Pair: **USD/JPY**")
    st.write("Quote: **JPY per 1 USD**")
    st.caption("A rising USD/JPY means the US dollar strengthens and the yen weakens.")
    if st.button("Refresh FRED data"):
        load_fred_data.clear()
        st.rerun()

try:
    raw_df, used_ids = load_fred_data()
except Exception as exc:
    st.error("The app could not retrieve a complete dataset from FRED.")
    st.write("Check the Streamlit Cloud logs and confirm that the app has internet access.")
    st.exception(exc)
    st.stop()

# Keep the latest ten years of common observations.
latest_common = raw_df.index.max()
df = raw_df.loc[raw_df.index >= latest_common - pd.DateOffset(years=10)].copy()

# Derived variables.
df["infl_us"] = df["cpi_us"].pct_change(12) * 100
df["infl_jp"] = df["cpi_jp"].pct_change(12) * 100
df["infl_diff_jp_us"] = df["infl_jp"] - df["infl_us"]
df["rate_diff_jp_us"] = df["rate_jp"] - df["rate_us"]  # Japan minus US, percentage points
df["spot_change_1m"] = df["spot"].pct_change() * 100
df["spot_change_12m"] = df["spot"].pct_change(12) * 100
df["spot_change_next_12m"] = (df["spot"].shift(-12) / df["spot"] - 1) * 100

st.caption(
    f"Common data coverage: {df.index.min():%b %Y} – {df.index.max():%b %Y} "
    f"| {len(df):,} monthly observations"
)

# Warn when the Japan CPI source is materially older than the FX data.
cpi_jp_last = fetch_fred(used_ids["cpi_jp"]).index.max()
spot_last = fetch_fred(used_ids["spot"]).index.max()
if (spot_last - cpi_jp_last).days > 180:
    st.warning(
        f"Data limitation: the selected Japan CPI series ({used_ids['cpi_jp']}) "
        f"currently ends at {cpi_jp_last:%b %Y}, while the USD/JPY series has "
        f"observations through {spot_last:%b %Y}. The dashboard therefore uses "
        "the latest common month for all five variables. Do not describe the "
        "charts as current through the latest FX observation."
    )

# Export both the downloaded source variables and calculated analysis variables.
export_cols = [
    "spot", "cpi_us", "cpi_jp", "rate_us", "rate_jp",
    "infl_us", "infl_jp", "infl_diff_jp_us", "rate_diff_jp_us",
    "spot_change_1m", "spot_change_12m", "spot_change_next_12m",
]
export_df = df[export_cols].rename(columns=LABELS)
st.download_button(
    "Download compiled dataset (CSV)",
    data=export_df.to_csv(index=True).encode("utf-8"),
    file_name="usd_jpy_fred_dataset.csv",
    mime="text/csv",
)
st.caption(
    "CSV includes the five FRED input series and the derived variables used in the analysis."
)

tab1, tab2, tab3 = st.tabs([
    "PPP & Currency Misalignment",
    "Interest Parity & Carry",
    "International Fisher Effect",
])

# ---------------------------------------------------------------------
# TAB 1 — RELATIVE PURCHASING POWER PARITY
# ---------------------------------------------------------------------
with tab1:
    st.subheader("Actual spot rate vs relative-PPP implied spot rate")
    date_labels = df.index.strftime("%Y-%m").tolist()
    left, right = st.columns(2)
    base_month = left.selectbox(
        "PPP base month (assumed equilibrium)",
        date_labels,
        index=0,
        key="base_month",
    )
    tolerance = right.slider(
        "Fair-value tolerance (%)", 1, 20, 5, key="ppp_tol"
    )

    base_row = df.loc[df.index.strftime("%Y-%m") == base_month].iloc[0]
    df["ppp_spot"] = (
        base_row["spot"]
        * (df["cpi_jp"] / base_row["cpi_jp"])
        / (df["cpi_us"] / base_row["cpi_us"])
    )
    df["misalignment_pct"] = (df["spot"] / df["ppp_spot"] - 1) * 100

    last = df.iloc[-1]
    mis = float(last["misalignment_pct"])

    if mis > tolerance:
        status = "JPY undervalued"
        msg = (
            f"JPY is estimated to be undervalued by {mis:.2f}% relative to "
            "the selected relative-PPP base period."
        )
        st.error(msg)
    elif mis < -tolerance:
        status = "JPY overvalued"
        msg = (
            f"JPY is estimated to be overvalued by {abs(mis):.2f}% relative "
            "to the selected relative-PPP base period."
        )
        st.warning(msg)
    else:
        status = "Within tolerance"
        msg = (
            f"JPY is within the ±{tolerance}% PPP tolerance band "
            f"({mis:+.2f}% misalignment)."
        )
        st.success(msg)

    st.metric("Latest PPP status", status, delta=f"{mis:+.2f}% misalignment")

    ppp_fig = go.Figure()
    ppp_fig.add_trace(go.Scatter(
        x=df.index, y=df["spot"], name="Actual spot", line=dict(width=2)
    ))
    ppp_fig.add_trace(go.Scatter(
        x=df.index, y=df["ppp_spot"], name="PPP-implied spot",
        line=dict(dash="dash", width=2)
    ))
    ppp_fig.update_layout(
        yaxis_title="JPY per USD", xaxis_title="Date",
        height=430, hovermode="x unified"
    )
    st.plotly_chart(ppp_fig, use_container_width=True)

    mis_fig = go.Figure(go.Bar(
        x=df.index, y=df["misalignment_pct"], name="PPP misalignment"
    ))
    mis_fig.add_hline(
        y=tolerance, line_dash="dash", annotation_text="Upper tolerance"
    )
    mis_fig.add_hline(
        y=-tolerance, line_dash="dash", annotation_text="Lower tolerance"
    )
    mis_fig.update_layout(yaxis_title="Misalignment (%)", height=300)
    st.plotly_chart(mis_fig, use_container_width=True)

    st.caption(
        "For a JPY-per-USD quote, positive misalignment (actual spot above "
        "PPP-implied spot) indicates yen undervaluation; negative misalignment "
        "indicates yen overvaluation. The result depends on the selected base month."
    )

# ---------------------------------------------------------------------
# TAB 2 — INTEREST RATE PARITY AND CARRY TRADE
# ---------------------------------------------------------------------
with tab2:
    st.subheader("Interest-rate differentials, exchange-rate movement and carry")
    st.caption(
        "Carry convention: borrow JPY, invest in USD, unhedged. Monthly returns "
        "are approximated using the annualised short-term yield differential "
        "divided by 12 plus the monthly percentage change in USD/JPY."
    )

    # Approximate monthly unhedged return in percent.
    # Positive USD/JPY change means USD appreciation against JPY.
    df["carry_return_1m"] = (
        (df["rate_us"] - df["rate_jp"]) / 12
        + df["spot_change_1m"]
    )

    carry_data = df.dropna(subset=["carry_return_1m"]).copy()

    if len(carry_data) < 3:
        st.warning("Not enough observations to calculate carry metrics.")
    else:
        avg_monthly = carry_data["carry_return_1m"].mean()
        positive_months = (carry_data["carry_return_1m"] > 0).mean() * 100
        monthly_vol = carry_data["carry_return_1m"].std()
        mean_vol = (
            avg_monthly / monthly_vol
            if monthly_vol and np.isfinite(monthly_vol)
            else np.nan
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Average monthly carry return", f"{avg_monthly:.3f}%")
        m2.metric("Positive-return months", f"{positive_months:.1f}%")
        m3.metric(
            "Monthly mean / standard deviation",
            f"{mean_vol:.2f}" if np.isfinite(mean_vol) else "N/A"
        )

        # Plot interest-rate differential against annual FX change.
        chart_data = df.dropna(
            subset=["rate_diff_jp_us", "spot_change_12m"]
        ).copy()
        parity_fig = make_subplots(specs=[[{"secondary_y": True}]])
        parity_fig.add_trace(
            go.Scatter(
                x=chart_data.index,
                y=chart_data["rate_diff_jp_us"],
                name="Rate differential (Japan − US, pp)",
                mode="lines",
            ),
            secondary_y=False,
        )
        parity_fig.add_trace(
            go.Bar(
                x=chart_data.index,
                y=chart_data["spot_change_12m"],
                name="Annual USD/JPY change (%)",
                opacity=0.4,
            ),
            secondary_y=True,
        )
        parity_fig.update_layout(height=430, hovermode="x unified")
        parity_fig.update_yaxes(
            title_text="Interest-rate differential (percentage points)",
            secondary_y=False,
        )
        parity_fig.update_yaxes(
            title_text="12-month USD/JPY change (%)",
            secondary_y=True,
        )
        st.plotly_chart(parity_fig, use_container_width=True)

        # Non-overlapping monthly compounding: no overlapping 12-month returns.
        carry_data["carry_index"] = (
            (1 + carry_data["carry_return_1m"] / 100).cumprod() * 100
        )
        carry_fig = go.Figure(go.Scatter(
            x=carry_data.index,
            y=carry_data["carry_index"],
            mode="lines",
            name="Uncovered carry profitability index",
        ))
        carry_fig.update_layout(
            yaxis_title="Index (initial = 100)", height=330,
            xaxis_title="Date"
        )
        st.plotly_chart(carry_fig, use_container_width=True)

        # UIP sign convention:
        # S = JPY per USD; JPY is the domestic currency in this quotation.
        # UIP implies ΔS/S ≈ i_JP - i_US, so the benchmark slope is +1.
        uip_data = df.dropna(
            subset=["rate_diff_jp_us", "spot_change_next_12m"]
        ).copy()
        if len(uip_data) >= 3 and uip_data["rate_diff_jp_us"].nunique() > 1:
            slope, intercept = np.polyfit(
                uip_data["rate_diff_jp_us"],
                uip_data["spot_change_next_12m"],
                1,
            )
            st.metric(
                "UIP regression slope",
                f"{slope:.2f}",
                help=(
                    "Regression of next-12-month USD/JPY percentage change "
                    "on Japan-minus-US interest-rate differential. For this "
                    "quotation and differential definition, the UIP benchmark "
                    "slope is approximately +1."
                ),
            )
            if abs(slope - 1) < 0.25:
                st.success(
                    "The estimated slope is near the UIP benchmark of +1. "
                    "This is suggestive evidence, not proof, of UIP."
                )
            else:
                st.warning(
                    "The estimated slope differs from the UIP benchmark of +1. "
                    "This may reflect risk premia, expectations errors, sample "
                    "limitations or other market frictions."
                )

    st.info(
        "CIP (covered interest parity) is not empirically tested here because "
        "the dataset does not contain matched-maturity forward USD/JPY quotes. "
        "The carry index is an uncovered, approximate return illustration, "
        "not a covered arbitrage return or guaranteed profit."
    )

# ---------------------------------------------------------------------
# TAB 3 — INTERNATIONAL FISHER EFFECT
# ---------------------------------------------------------------------
with tab3:
    st.subheader("Inflation differential vs nominal interest-rate differential")
    fisher_data = df.dropna(
        subset=["infl_diff_jp_us", "rate_diff_jp_us"]
    ).copy()

    if (
        len(fisher_data) < 3
        or fisher_data["infl_diff_jp_us"].nunique() < 2
    ):
        st.warning(
            "Not enough variation or observations to estimate the Fisher relationship."
        )
    else:
        slope, intercept = np.polyfit(
            fisher_data["infl_diff_jp_us"],
            fisher_data["rate_diff_jp_us"],
            1,
        )
        corr = fisher_data["infl_diff_jp_us"].corr(
            fisher_data["rate_diff_jp_us"]
        )
        x_grid = np.linspace(
            fisher_data["infl_diff_jp_us"].min(),
            fisher_data["infl_diff_jp_us"].max(),
            100,
        )

        fisher_fig = go.Figure()
        fisher_fig.add_trace(go.Scatter(
            x=fisher_data["infl_diff_jp_us"],
            y=fisher_data["rate_diff_jp_us"],
            mode="markers",
            name="Monthly observations",
            text=fisher_data.index.strftime("%Y-%m"),
            hovertemplate=(
                "Month=%{text}<br>Inflation diff=%{x:.2f} pp"
                "<br>Rate diff=%{y:.2f} pp<extra></extra>"
            ),
        ))
        fisher_fig.add_trace(go.Scatter(
            x=x_grid,
            y=intercept + slope * x_grid,
            mode="lines",
            name=f"OLS fit (slope {slope:.2f})",
        ))
        fisher_fig.add_trace(go.Scatter(
            x=x_grid,
            y=x_grid,
            mode="lines",
            name="IFE benchmark (slope 1)",
            line=dict(dash="dash"),
        ))
        fisher_fig.update_layout(
            xaxis_title="Inflation differential (Japan − US, pp)",
            yaxis_title="Nominal interest differential (Japan − US, pp)",
            height=430,
        )
        st.plotly_chart(fisher_fig, use_container_width=True)

        a, b, c = st.columns(3)
        a.metric("Regression slope (IFE benchmark = 1)", f"{slope:.2f}")
        b.metric("Intercept", f"{intercept:.2f} pp")
        c.metric("Correlation", f"{corr:.2f}")

        if abs(slope - 1) < 0.25 and corr > 0.5:
            st.success(
                "The sample relationship is broadly consistent with the IFE "
                "benchmark under the dashboard's slope/correlation rule."
            )
        else:
            st.warning(
                "The sample relationship differs from the IFE benchmark. "
                "Actual year-over-year inflation is used as a proxy for expected inflation."
            )

        dual_fig = make_subplots(specs=[[{"secondary_y": True}]])
        dual_fig.add_trace(
            go.Scatter(
                x=fisher_data.index,
                y=fisher_data["infl_diff_jp_us"],
                name="Inflation differential (Japan − US)",
                mode="lines",
            ),
            secondary_y=False,
        )
        dual_fig.add_trace(
            go.Scatter(
                x=fisher_data.index,
                y=fisher_data["rate_diff_jp_us"],
                name="Interest-rate differential (Japan − US)",
                mode="lines",
            ),
            secondary_y=True,
        )
        dual_fig.update_layout(height=350, hovermode="x unified")
        dual_fig.update_yaxes(
            title_text="Inflation differential (pp)", secondary_y=False
        )
        dual_fig.update_yaxes(
            title_text="Interest-rate differential (pp)", secondary_y=True
        )
        st.plotly_chart(dual_fig, use_container_width=True)

    st.caption(
        "Expected inflation is not directly observed. Year-over-year CPI inflation "
        "is used as a proxy, so this is a diagnostic rather than a definitive IFE test."
    )

with st.expander("FRED source mapping and IDs used by this run"):
    source_rows = []
    for key, series_id in used_ids.items():
        source_rows.append({
            "Variable": LABELS[key],
            "FRED Series ID": series_id,
            "FRED page": f"https://fred.stlouisfed.org/series/{series_id}",
        })
    st.dataframe(
        pd.DataFrame(source_rows),
        hide_index=True,
        use_container_width=True,
    )

with st.expander("Definitions and methodological cautions"):
    st.markdown("""
    - **Relative PPP:** a base-period-relative price-level comparison, not an absolute PPP estimate.
    - **PPP misalignment:** (actual spot / PPP-implied spot − 1) × 100.
    - **Carry return:** approximate monthly unhedged return = (US rate − Japan rate) / 12 + monthly USD/JPY percentage change.
    - **UIP diagnostic:** next-12-month USD/JPY percentage change is regressed on the Japan-minus-US interest-rate differential; the theoretical slope is approximately +1 under this quotation.
    - **CIP:** matched-maturity forward exchange-rate quotes are required for an empirical covered-parity test; they are not included here.
    - **IFE diagnostic:** actual year-over-year CPI inflation is used in place of expected inflation.
    - **Data coverage:** all five input series are restricted to their common observation dates. The Japan CPI FRED series may be older than the FX and interest-rate series.
    - **Carry index:** compounds sequential monthly approximate returns; it is not a risk-free or guaranteed investment return.
    """)
