import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="USD/JPY International Finance Dashboard", page_icon="💱", layout="wide")
st.title("USD/JPY — International Finance Dashboard")
st.caption("JPY per 1 USD | FRED data | Monthly frequency | US vs Japan")

SERIES = {
    "spot": ["DEXJPUS"],
    "cpi_us": ["CPIAUCSL"],
    "cpi_jp": ["JPNCPIALLMINMEI", "CPALTT01JPM661N"],
    "rate_us": ["IR3TIB01USM156N", "TB3MS"],
    "rate_jp": ["IR3TIB01JPM156N", "IRSTCI01JPM156N"],
}
LABELS = {
    "spot": "USD/JPY spot (JPY per USD)",
    "cpi_us": "US CPI",
    "cpi_jp": "Japan CPI",
    "rate_us": "US 3-month interest rate (%)",
    "rate_jp": "Japan 3-month interest rate (%)",
}

def fetch_fred(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    raw = pd.read_csv(url, index_col=0, parse_dates=True)
    if raw.empty or raw.shape[1] == 0:
        raise ValueError(f"FRED returned no observations for {series_id}")
    values = pd.to_numeric(raw.iloc[:, 0], errors="coerce")
    values.index = pd.to_datetime(values.index)
    return values.dropna()

@st.cache_data(ttl=86400, show_spinner="Downloading monthly series from FRED...")
def load_fred_data():
    monthly, selected_ids = {}, {}
    failures = {}
    for key, candidates in SERIES.items():
        for series_id in candidates:
            try:
                s = fetch_fred(series_id).resample("MS").mean()
                if s.dropna().empty:
                    raise ValueError("Series returned no usable monthly values")
                monthly[key] = s
                selected_ids[key] = series_id
                break
            except Exception as exc:
                failures[series_id] = str(exc)
        if key not in monthly:
            raise RuntimeError(f"Unable to load {key}. Tried: {candidates}. Errors: {failures}")
    data = pd.concat(monthly, axis=1).dropna()
    data.index.name = "date"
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
except Exception as e:
    st.error("The app could not retrieve a complete dataset from FRED.")
    st.markdown("Check your Streamlit Cloud app logs, network access, and the series IDs below.")
    st.exception(e)
    st.stop()

if raw_df.empty:
    st.error("FRED returned no complete overlapping observations for the selected series.")
    st.stop()

latest = raw_df.index.max()
df = raw_df.loc[raw_df.index >= latest - pd.DateOffset(years=10)].copy()

# Derived data: year-over-year inflation, rate gaps and realized 12-month FX changes.
df["infl_us"] = df["cpi_us"].pct_change(12) * 100
df["infl_jp"] = df["cpi_jp"].pct_change(12) * 100
df["infl_diff_jp_us"] = df["infl_jp"] - df["infl_us"]
df["rate_diff_jp_us"] = df["rate_jp"] - df["rate_us"]
df["spot_change_12m"] = df["spot"].pct_change(12) * 100
df["spot_change_next_12m"] = (df["spot"].shift(-12) / df["spot"] - 1) * 100
# PPP is calculated inside Tab 1 for the selected base month.

st.caption(f"Data coverage: {df.index.min():%b %Y} – {df.index.max():%b %Y} | {len(df):,} monthly observations")
raw_export = df[["spot", "cpi_us", "cpi_jp", "rate_us", "rate_jp"]].copy()
raw_export = raw_export.rename(columns=LABELS)
st.download_button(
    "Download compiled dataset (CSV)",
    data=raw_export.to_csv(index=True).encode("utf-8"),
    file_name="usd_jpy_fred_dataset.csv",
    mime="text/csv",
)
st.caption("The CSV contains the monthly raw FRED series. Derived analysis variables are also available in the app.")

tab1, tab2, tab3 = st.tabs(["PPP & Currency Misalignment", "Interest Parity & Carry", "International Fisher Effect"])

# TAB 1 — RELATIVE PPP
with tab1:
    st.subheader("Actual spot rate vs relative-PPP implied spot rate")
    date_labels = df.index.strftime("%Y-%m").tolist()
    left, right = st.columns(2)
    base_month = left.selectbox("PPP base month (assumed equilibrium)", date_labels, index=0, key="base_month")
    tolerance = right.slider("Fair-value tolerance (%)", 1, 20, 5, key="ppp_tol")
    base_row = df.loc[df.index.strftime("%Y-%m") == base_month].iloc[0]
    df["ppp_spot"] = base_row.spot * (df.cpi_jp / base_row.cpi_jp) / (df.cpi_us / base_row.cpi_us)
    df["misalignment_pct"] = (df.spot / df.ppp_spot - 1) * 100
    last = df.iloc[-1]
    mis = float(last.misalignment_pct)
    if mis > tolerance:
        status, color, msg = "JPY undervalued", "error", f"JPY is estimated to be undervalued by {mis:.2f}% relative to PPP."
    elif mis < -tolerance:
        status, color, msg = "JPY overvalued", "warning", f"JPY is estimated to be overvalued by {abs(mis):.2f}% relative to PPP."
    else:
        status, color, msg = "Within tolerance", "success", f"JPY is within the ±{tolerance}% PPP tolerance band ({mis:+.2f}% misalignment)."
    st.metric("Latest PPP status", status, delta=f"{mis:+.2f}% misalignment")
    getattr(st, color)(msg)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df.spot, name="Actual spot", line=dict(width=2)))
    fig.add_trace(go.Scatter(x=df.index, y=df.ppp_spot, name="PPP-implied spot", line=dict(dash="dash", width=2)))
    fig.update_layout(yaxis_title="JPY per USD", xaxis_title="Date", height=430, hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    misfig = go.Figure(go.Bar(x=df.index, y=df.misalignment_pct, name="PPP misalignment"))
    misfig.add_hline(y=tolerance, line_dash="dash", annotation_text="Upper tolerance")
    misfig.add_hline(y=-tolerance, line_dash="dash", annotation_text="Lower tolerance")
    misfig.update_layout(yaxis_title="Misalignment (%)", height=300)
    st.plotly_chart(misfig, use_container_width=True)
    st.caption("Convention: positive misalignment (actual spot above PPP) is interpreted as yen undervaluation; negative is yen overvaluation.")

# TAB 2 — INTEREST PARITY & CARRY
with tab2:
    st.subheader("Interest-rate differentials, exchange-rate movement and carry")
    st.caption("Carry convention: borrow JPY, invest in USD, unhedged, and measure the realized next-12-month return.")
    # Carry approximation: USD yield minus JPY yield + appreciation of USD in JPY/USD quote.
    df["carry_return_12m"] = (df.rate_us - df.rate_jp) + df.spot_change_next_12m
    carry_data = df.dropna(subset=["carry_return_12m", "rate_diff_jp_us", "spot_change_12m"]).copy()
    if carry_data.empty or len(carry_data) < 3:
        st.warning("Not enough overlapping observations to calculate the carry metrics.")
    else:
        avg_carry = carry_data.carry_return_12m.mean()
        hit_rate = (carry_data.carry_return_12m > 0).mean() * 100
        std_carry = carry_data.carry_return_12m.std()
        sharpe_like = avg_carry / std_carry if std_carry and np.isfinite(std_carry) else np.nan
        m1, m2, m3 = st.columns(3)
        m1.metric("Average estimated 12m carry return", f"{avg_carry:.2f}%")
        m2.metric("Positive-return observations", f"{hit_rate:.1f}%")
        m3.metric("Mean / standard deviation", f"{sharpe_like:.2f}" if np.isfinite(sharpe_like) else "N/A")
        f2 = make_subplots(specs=[[{"secondary_y": True}]])
        f2.add_trace(go.Scatter(x=df.index, y=df.rate_diff_jp_us, name="Rate differential (Japan − US, pp)", mode="lines"), secondary_y=False)
        f2.add_trace(go.Bar(x=df.index, y=df.spot_change_12m, name="Realized 12m spot change (%)", opacity=0.4), secondary_y=True)
        f2.update_layout(height=430, hovermode="x unified")
        f2.update_yaxes(title_text="Interest-rate differential (percentage points)", secondary_y=False)
        f2.update_yaxes(title_text="Spot change (%) — positive = USD appreciation / JPY depreciation", secondary_y=True)
        st.plotly_chart(f2, use_container_width=True)
        # Illustrative compounded index from the available realized 12-month observations.
        carry_data["carry_index"] = (1 + carry_data.carry_return_12m / 100).cumprod() * 100
        carry_fig = go.Figure(go.Scatter(x=carry_data.index, y=carry_data.carry_index, mode="lines", name="Carry index"))
        carry_fig.update_layout(yaxis_title="Index (initial = 100)", height=320)
        st.plotly_chart(carry_fig, use_container_width=True)
        if len(carry_data) >= 3 and carry_data.rate_diff_jp_us.nunique() > 1:
            slope, intercept = np.polyfit(carry_data.rate_diff_jp_us, carry_data.spot_change_next_12m, 1)
            st.metric("UIP regression slope", f"{slope:.2f}", help="Regression of realized next-12-month spot change on the Japan−US interest-rate differential; UIP benchmark is approximately 1 for this quotation.")
            if abs(slope - 1) < 0.25:
                st.info("Regression slope is near the UIP benchmark of 1; this is suggestive, not proof, of UIP.")
            elif slope < 0.75:
                st.warning("Slope is below the UIP benchmark. The data may be consistent with a carry premium, but this simple test is not proof of exploitable profit.")
            else:
                st.warning("Slope differs from the UIP benchmark; realized FX changes do not closely match the simple UIP prediction.")
    st.info("Covered Interest Parity (CIP) cannot be directly tested without market forward exchange-rate quotes. This dashboard does not claim to test CIP; the carry-return calculation is an uncovered (unhedged) illustration.")

# TAB 3 — INTERNATIONAL FISHER EFFECT
with tab3:
    st.subheader("Inflation differential vs nominal interest-rate differential")
    d = df.dropna(subset=["infl_diff_jp_us", "rate_diff_jp_us"]).copy()
    if len(d) < 3 or d.infl_diff_jp_us.nunique() < 2:
        st.warning("Not enough variation or observations to estimate the Fisher relationship.")
    else:
        slope, intercept = np.polyfit(d.infl_diff_jp_us, d.rate_diff_jp_us, 1)
        corr = d.infl_diff_jp_us.corr(d.rate_diff_jp_us)
        xgrid = np.linspace(d.infl_diff_jp_us.min(), d.infl_diff_jp_us.max(), 100)
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=d.infl_diff_jp_us, y=d.rate_diff_jp_us, mode="markers", name="Monthly observations", text=d.index.strftime("%Y-%m"), hovertemplate="Month=%{text}<br>Inflation diff=%{x:.2f}<br>Rate diff=%{y:.2f}<extra></extra>"))
        fig3.add_trace(go.Scatter(x=xgrid, y=intercept + slope*xgrid, mode="lines", name=f"OLS fit (slope {slope:.2f})"))
        fig3.add_trace(go.Scatter(x=xgrid, y=xgrid, mode="lines", name="IFE benchmark (slope 1)", line=dict(dash="dash")))
        fig3.update_layout(xaxis_title="Inflation differential (Japan − US, pp)", yaxis_title="Nominal interest differential (Japan − US, pp)", height=430)
        st.plotly_chart(fig3, use_container_width=True)
        a, b, c = st.columns(3)
        a.metric("Regression slope (IFE benchmark = 1)", f"{slope:.2f}")
        b.metric("Intercept", f"{intercept:.2f} pp")
        c.metric("Correlation", f"{corr:.2f}")
        if abs(slope - 1) < 0.25 and corr > 0.5:
            st.success("The sample relationship is broadly consistent with IFE, based on the dashboard's slope/correlation rule.")
        else:
            st.warning("The sample relationship is weak or differs from the IFE benchmark. Realized inflation is used as a proxy for expected inflation.")
        dual = make_subplots(specs=[[{"secondary_y": True}]])
        dual.add_trace(go.Scatter(x=d.index, y=d.infl_diff_jp_us, name="Inflation differential (Japan − US)", mode="lines"), secondary_y=False)
        dual.add_trace(go.Scatter(x=d.index, y=d.rate_diff_jp_us, name="Interest-rate differential (Japan − US)", mode="lines"), secondary_y=True)
        dual.update_layout(height=350, hovermode="x unified")
        dual.update_yaxes(title_text="Inflation differential (pp)", secondary_y=False)
        dual.update_yaxes(title_text="Interest-rate differential (pp)", secondary_y=True)
        st.plotly_chart(dual, use_container_width=True)
        st.caption("Expected inflation is not directly observed here. Year-over-year CPI inflation is used as a proxy, so this is a diagnostic rather than a definitive IFE test.")

with st.expander("FRED source mapping and IDs used by this run"):
    source_rows = []
    for key, sid in used_ids.items():
        source_rows.append({"Variable": LABELS[key], "FRED Series ID": sid, "FRED page": f"https://fred.stlouisfed.org/series/{sid}"})
    st.dataframe(pd.DataFrame(source_rows), hide_index=True, use_container_width=True)

with st.expander("Definitions and methodological cautions"):
    st.markdown("""
    - **Relative PPP:** a base-period-relative price-level comparison, not an absolute PPP estimate.
    - **Carry return:** approximate annual unhedged return = US rate − Japan rate + realized USD appreciation in JPY terms.
    - **UIP diagnostic:** uses realized next-12-month exchange-rate change; overlapping annual windows are not independent.
    - **CIP:** forward quotes are required for a market covered-parity test; not available in this dataset.
    - **IFE diagnostic:** actual year-over-year inflation is used in place of expected inflation.
    - **Interest-rate data:** candidate series may have different coverage/fallback definitions. Check the series IDs displayed above before interpreting results.
    """)
