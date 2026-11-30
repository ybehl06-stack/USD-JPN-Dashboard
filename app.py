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
st.caption("JPY per 1 USD | FRED data | Annual frequency | US vs Japan")

# All inflation inputs are annual World Bank CPI inflation series accessed
# through FRED. CPI index levels are reconstructed by compounding annual
# inflation rates from a common base year, so relative CPI ratios are usable
# for a relative-PPP diagnostic.
SERIES = {
    "spot": ["DEXJPUS"],
    "infl_us": ["FPCPITOTLZGUSA"],
    "infl_jp": ["FPCPITOTLZGJPN"],
    "rate_us": ["IR3TIB01USM156N", "TB3MS"],
    "rate_jp": ["IR3TIB01JPM156N", "IRSTCI01JPM156N"],
}

LABELS = {
    "spot": "USD/JPY spot (annual average, JPY per USD)",
    "cpi_us": "US CPI index (rebased)",
    "cpi_jp": "Japan CPI index (rebased)",
    "infl_us": "US CPI inflation (annual %)",
    "infl_jp": "Japan CPI inflation (annual %)",
    "rate_us": "US short-term interest rate (annual average, %)",
    "rate_jp": "Japan short-term interest rate (annual average, %)",
}

def fetch_fred(series_id: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    raw = pd.read_csv(url)
    if raw.empty or len(raw.columns) < 2:
        raise ValueError(f"FRED returned no usable observations for {series_id}")
    dates = pd.to_datetime(raw.iloc[:, 0], errors="coerce")
    values = pd.to_numeric(raw.iloc[:, 1], errors="coerce")
    s = pd.Series(values.to_numpy(), index=dates, name=series_id)
    s = s[~s.index.isna()].dropna().sort_index()
    if s.empty:
        raise ValueError(f"No numeric observations found for {series_id}")
    return s

def annual_average(series: pd.Series) -> pd.Series:
    """Convert daily/monthly series into calendar-year arithmetic averages."""
    return series.resample("YS").mean()

@st.cache_data(ttl=86400, show_spinner="Downloading annual FRED data...")
def load_data():
    selected = {}
    failures = {}
    series = {}

    for key, candidates in SERIES.items():
        for sid in candidates:
            try:
                s = fetch_fred(sid)
                if key in ("spot", "rate_us", "rate_jp"):
                    s = annual_average(s)
                else:
                    # World Bank inflation series is already annual.
                    s.index = pd.to_datetime(s.index).to_period("Y").to_timestamp()
                s.name = key
                series[key] = s
                selected[key] = sid
                break
            except Exception as exc:
                failures[sid] = str(exc)
        if key not in series:
            raise RuntimeError(
                f"Unable to load {key}. Tried {candidates}. Errors: {failures}"
            )

    raw = pd.concat(series.values(), axis=1, join="inner").dropna()
    raw.index.name = "year"
    if raw.empty:
        raise RuntimeError("The FRED series have no common annual observations.")

    # Reconstruct comparable CPI index levels from annual CPI inflation rates.
    # Set 2015 = 100 where available; otherwise use the first common year.
    inflation = raw[["infl_us", "infl_jp"]].copy()
    base_year = 2015 if 2015 in inflation.index.year else inflation.index.year.min()
    base_date = pd.Timestamp(year=int(base_year), month=1, day=1)

    # Reconstruct CPI level recursively from percentage inflation.
    cpi_us = pd.Series(index=inflation.index, dtype=float)
    cpi_jp = pd.Series(index=inflation.index, dtype=float)
    cpi_us.loc[base_date] = 100.0
    cpi_jp.loc[base_date] = 100.0

    dates = list(inflation.index)
    base_pos = dates.index(base_date)

    for i in range(base_pos + 1, len(dates)):
        prev, cur = dates[i - 1], dates[i]
        cpi_us.loc[cur] = cpi_us.loc[prev] * (1 + inflation.loc[cur, "infl_us"] / 100)
        cpi_jp.loc[cur] = cpi_jp.loc[prev] * (1 + inflation.loc[cur, "infl_jp"] / 100)

    for i in range(base_pos - 1, -1, -1):
        cur, nxt = dates[i], dates[i + 1]
        cpi_us.loc[cur] = cpi_us.loc[nxt] / (1 + inflation.loc[nxt, "infl_us"] / 100)
        cpi_jp.loc[cur] = cpi_jp.loc[nxt] / (1 + inflation.loc[nxt, "infl_jp"] / 100)

    raw["cpi_us"] = cpi_us
    raw["cpi_jp"] = cpi_jp
    raw = raw.dropna()
    return raw, selected, base_year

with st.sidebar:
    st.header("Dashboard controls")
    st.write("Pair: **USD/JPY**")
    st.write("Quote: **JPY per 1 USD**")
    st.caption("A rising USD/JPY means the US dollar strengthens and the yen weakens.")
    if st.button("Refresh FRED data"):
        load_data.clear()
        st.rerun()

try:
    data, used_ids, cpi_base_year = load_data()
except Exception as exc:
    st.error("The dashboard could not retrieve a complete annual dataset from FRED.")
    st.exception(exc)
    st.stop()

# The common annual sample is determined by all five FRED inputs.
df = data.copy()
df["infl_diff_jp_us"] = df["infl_jp"] - df["infl_us"]
df["rate_diff_jp_us"] = df["rate_jp"] - df["rate_us"]
df["spot_change_1y"] = df["spot"].pct_change() * 100
df["spot_change_next_1y"] = (df["spot"].shift(-1) / df["spot"] - 1) * 100

latest_year = int(df.index.year.max())
first_year = int(df.index.year.min())

st.caption(
    f"Common annual data coverage: {first_year}–{latest_year} "
    f"| {len(df):,} annual observations"
)
st.info(
    "Frequency: annual. Daily USD/JPY and monthly interest-rate observations are "
    "converted to calendar-year averages. US and Japan CPI inflation inputs are "
    "annual FRED series sourced from the World Bank. Their inflation rates are "
    "compounded to reconstruct rebased CPI index levels for relative PPP. "
    "The latest common year is determined by the availability of every input series."
)

# Download all source inputs and calculated variables.
export_cols = [
    "spot", "infl_us", "infl_jp", "rate_us", "rate_jp",
    "cpi_us", "cpi_jp", "infl_diff_jp_us", "rate_diff_jp_us",
    "spot_change_1y", "spot_change_next_1y",
]
export = df[export_cols].rename(columns=LABELS)
st.download_button(
    "Download compiled annual dataset (CSV)",
    data=export.to_csv(index=True).encode("utf-8"),
    file_name="usd_jpy_fred_annual_dataset.csv",
    mime="text/csv",
)
st.caption("The CSV includes FRED inputs, reconstructed CPI indices and derived analysis variables.")

tab1, tab2, tab3 = st.tabs([
    "PPP & Currency Misalignment",
    "Interest Rate Parity & Carry",
    "International Fisher Effect",
])

# TAB 1 — RELATIVE PPP
with tab1:
    st.subheader("Actual annual-average spot rate vs relative-PPP implied spot rate")
    year_labels = df.index.year.astype(str).tolist()
    left, right = st.columns(2)
    base_year_label = left.selectbox(
        "PPP base year (assumed equilibrium)",
        year_labels,
        index=year_labels.index("2015") if "2015" in year_labels else 0,
    )
    tolerance = right.slider("Fair-value tolerance (%)", 1, 20, 5)

    base_date = pd.Timestamp(f"{base_year_label}-01-01")
    base = df.loc[base_date]
    df["ppp_spot"] = (
        base["spot"]
        * (df["cpi_jp"] / base["cpi_jp"])
        / (df["cpi_us"] / base["cpi_us"])
    )
    df["misalignment_pct"] = (df["spot"] / df["ppp_spot"] - 1) * 100
    latest = df.iloc[-1]
    mis = float(latest["misalignment_pct"])

    if mis > tolerance:
        status = "JPY undervalued"
        st.error(
            f"JPY is estimated to be undervalued by {mis:.2f}% relative to "
            f"the {base_year_label} relative-PPP base year."
        )
    elif mis < -tolerance:
        status = "JPY overvalued"
        st.warning(
            f"JPY is estimated to be overvalued by {abs(mis):.2f}% relative "
            f"to the {base_year_label} relative-PPP base year."
        )
    else:
        status = "Within tolerance"
        st.success(
            f"JPY is within the ±{tolerance}% PPP tolerance band "
            f"({mis:+.2f}% misalignment)."
        )

    st.metric(
        f"Latest PPP status ({latest_year})",
        status,
        delta=f"{mis:+.2f}% misalignment",
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df["spot"], name="Actual annual-average spot",
        mode="lines+markers",
    ))
    fig.add_trace(go.Scatter(
        x=df.index, y=df["ppp_spot"], name="PPP-implied spot",
        line=dict(dash="dash"), mode="lines",
    ))
    fig.update_layout(
        xaxis_title="Year", yaxis_title="JPY per USD",
        height=430, hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    mis_fig = go.Figure(go.Bar(
        x=df.index, y=df["misalignment_pct"], name="PPP misalignment"
    ))
    mis_fig.add_hline(y=tolerance, line_dash="dash", annotation_text="Upper tolerance")
    mis_fig.add_hline(y=-tolerance, line_dash="dash", annotation_text="Lower tolerance")
    mis_fig.update_layout(xaxis_title="Year", yaxis_title="Misalignment (%)", height=300)
    st.plotly_chart(mis_fig, use_container_width=True)

    st.caption(
        "For a JPY-per-USD quotation, actual spot above PPP-implied spot indicates "
        "yen undervaluation; actual spot below PPP-implied spot indicates yen overvaluation. "
        "PPP is relative to the selected base year, not an absolute fair-value estimate."
    )

# TAB 2 — INTEREST PARITY & CARRY
with tab2:
    st.subheader("Annual interest-rate differentials, exchange-rate movement and carry")
    st.caption(
        "Carry convention: borrow JPY and invest in USD, unhedged. Approximate "
        "annual return = US short-term rate − Japan short-term rate + annual "
        "percentage change in JPY per USD."
    )

    df["carry_return_1y"] = (
        df["rate_us"] - df["rate_jp"] + df["spot_change_1y"]
    )
    carry = df.dropna(subset=["carry_return_1y"]).copy()

    if len(carry) < 3:
        st.warning("Not enough annual observations to calculate carry metrics.")
    else:
        avg = carry["carry_return_1y"].mean()
        positive = (carry["carry_return_1y"] > 0).mean() * 100
        vol = carry["carry_return_1y"].std()
        mean_vol = avg / vol if vol and np.isfinite(vol) else np.nan

        c1, c2, c3 = st.columns(3)
        c1.metric("Average annual carry return", f"{avg:.2f}%")
        c2.metric("Positive-return years", f"{positive:.1f}%")
        c3.metric(
            "Mean / standard deviation",
            f"{mean_vol:.2f}" if np.isfinite(mean_vol) else "N/A",
        )

        plot_data = df.dropna(subset=["rate_diff_jp_us", "spot_change_1y"])
        fig2 = make_subplots(specs=[[{"secondary_y": True}]])
        fig2.add_trace(
            go.Scatter(
                x=plot_data.index, y=plot_data["rate_diff_jp_us"],
                name="Interest differential (Japan − US, pp)",
                mode="lines+markers",
            ),
            secondary_y=False,
        )
        fig2.add_trace(
            go.Bar(
                x=plot_data.index, y=plot_data["spot_change_1y"],
                name="Annual USD/JPY change (%)", opacity=0.4,
            ),
            secondary_y=True,
        )
        fig2.update_layout(height=430, hovermode="x unified")
        fig2.update_yaxes(
            title_text="Interest differential (percentage points)", secondary_y=False
        )
        fig2.update_yaxes(
            title_text="Annual USD/JPY change (%)", secondary_y=True
        )
        st.plotly_chart(fig2, use_container_width=True)

        carry["carry_index"] = (
            (1 + carry["carry_return_1y"] / 100).cumprod() * 100
        )
        carry_fig = go.Figure(go.Scatter(
            x=carry.index, y=carry["carry_index"],
            name="Uncovered carry profitability index", mode="lines+markers",
        ))
        carry_fig.update_layout(
            xaxis_title="Year", yaxis_title="Index (initial = 100)", height=330
        )
        st.plotly_chart(carry_fig, use_container_width=True)

        # UIP convention: S = JPY per USD. Under UIP, ΔS/S ≈ i_JP − i_US.
        uip = df.dropna(subset=["rate_diff_jp_us", "spot_change_next_1y"])
        if len(uip) >= 3 and uip["rate_diff_jp_us"].nunique() > 1:
            slope, intercept = np.polyfit(
                uip["rate_diff_jp_us"], uip["spot_change_next_1y"], 1
            )
            st.metric(
                "UIP regression slope",
                f"{slope:.2f}",
                help="Regresses next-year USD/JPY change on Japan-minus-US rate differential. Approximate UIP benchmark = +1.",
            )
            if abs(slope - 1) < 0.25:
                st.success("Estimated slope is near the UIP benchmark of +1. This is suggestive, not proof, of UIP.")
            else:
                st.warning(
                    "Estimated slope differs from the UIP benchmark of +1. "
                    "Risk premia, expectations errors and sample limitations may matter."
                )

    st.info(
        "CIP is not directly tested because matched-maturity forward USD/JPY quotes "
        "are not included. The carry calculation is an approximate uncovered "
        "return illustration, not a covered arbitrage return or guaranteed profit."
    )

# TAB 3 — INTERNATIONAL FISHER EFFECT
with tab3:
    st.subheader("Annual inflation differential vs nominal interest-rate differential")
    fisher = df.dropna(subset=["infl_diff_jp_us", "rate_diff_jp_us"]).copy()

    if len(fisher) < 3 or fisher["infl_diff_jp_us"].nunique() < 2:
        st.warning("Not enough annual variation or observations to estimate the Fisher relationship.")
    else:
        slope, intercept = np.polyfit(
            fisher["infl_diff_jp_us"], fisher["rate_diff_jp_us"], 1
        )
        corr = fisher["infl_diff_jp_us"].corr(fisher["rate_diff_jp_us"])
        x = np.linspace(fisher["infl_diff_jp_us"].min(), fisher["infl_diff_jp_us"].max(), 100)

        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=fisher["infl_diff_jp_us"], y=fisher["rate_diff_jp_us"],
            mode="markers", name="Annual observations",
            text=fisher.index.year.astype(str),
            hovertemplate="Year=%{text}<br>Inflation diff=%{x:.2f} pp<br>Rate diff=%{y:.2f} pp<extra></extra>",
        ))
        fig3.add_trace(go.Scatter(
            x=x, y=intercept + slope * x, mode="lines",
            name=f"OLS fit (slope {slope:.2f})",
        ))
        fig3.add_trace(go.Scatter(
            x=x, y=x, mode="lines", name="IFE benchmark (slope 1)",
            line=dict(dash="dash"),
        ))
        fig3.update_layout(
            xaxis_title="Inflation differential (Japan − US, pp)",
            yaxis_title="Nominal interest differential (Japan − US, pp)",
            height=430,
        )
        st.plotly_chart(fig3, use_container_width=True)

        a, b, c = st.columns(3)
        a.metric("Regression slope (IFE benchmark = 1)", f"{slope:.2f}")
        b.metric("Intercept", f"{intercept:.2f} pp")
        c.metric("Correlation", f"{corr:.2f}")

        if abs(slope - 1) < 0.25 and corr > 0.5:
            st.success("The annual sample relationship is broadly consistent with the IFE benchmark under the dashboard's slope/correlation rule.")
        else:
            st.warning(
                "The annual sample relationship differs from the IFE benchmark. "
                "Actual CPI inflation is used as a proxy for expected inflation."
            )

        dual = make_subplots(specs=[[{"secondary_y": True}]])
        dual.add_trace(
            go.Scatter(
                x=fisher.index, y=fisher["infl_diff_jp_us"],
                name="Inflation differential (Japan − US)", mode="lines+markers",
            ),
            secondary_y=False,
        )
        dual.add_trace(
            go.Scatter(
                x=fisher.index, y=fisher["rate_diff_jp_us"],
                name="Interest differential (Japan − US)", mode="lines+markers",
            ),
            secondary_y=True,
        )
        dual.update_layout(height=350, hovermode="x unified")
        dual.update_yaxes(title_text="Inflation differential (pp)", secondary_y=False)
        dual.update_yaxes(title_text="Interest-rate differential (pp)", secondary_y=True)
        st.plotly_chart(dual, use_container_width=True)

    st.caption(
        "Expected inflation is not directly observed. Annual actual CPI inflation "
        "is used as a proxy, so this is a diagnostic rather than a definitive IFE test."
    )

with st.expander("FRED source mapping and IDs used by this run"):
    source_rows = []
    for key, sid in used_ids.items():
        source_rows.append({
            "Variable": key,
            "FRED Series ID": sid,
            "FRED page": f"https://fred.stlouisfed.org/series/{sid}",
        })
    st.dataframe(pd.DataFrame(source_rows), hide_index=True, use_container_width=True)

with st.expander("Definitions and methodological cautions"):
    st.markdown("""
    - **Frequency:** annual. Daily spot observations and monthly interest rates are averaged by calendar year.
    - **Relative PPP:** annual CPI inflation rates are compounded to reconstruct CPI index levels, rebased to 2015 = 100 where possible.
    - **PPP misalignment:** (actual annual-average spot / PPP-implied spot − 1) × 100.
    - **Carry return:** approximate annual unhedged return = US annual-average short-term rate − Japan annual-average short-term rate + annual USD/JPY percentage change.
    - **UIP diagnostic:** next-year USD/JPY percentage change is regressed on Japan-minus-US interest-rate differential; approximate theoretical slope = +1 for this quotation.
    - **CIP:** matched-maturity forward exchange-rate quotes are required for an empirical covered-parity test; not included.
    - **IFE diagnostic:** actual annual CPI inflation is used instead of expected inflation.
    - **CPI reconstruction:** reconstructed CPI indices preserve cumulative inflation-rate changes, but are not independently observed official CPI index levels.
    - **Carry index:** compounds annual approximate returns; it is not a risk-free or guaranteed investment return.
    """)

