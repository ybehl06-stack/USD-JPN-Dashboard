import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="FX Parity Dashboard: USD/JPY", layout="wide")
st.title("FX Parity Dashboard: USD/JPY (JPY per 1 USD)")
st.caption("Source: FRED. Base country = US, foreign = Japan.")

# Candidate FRED IDs per series (tried in order; first that downloads wins).
SERIES = {
    "spot":    ["DEXJPUS"],                                    # JPY per USD (daily)
    "cpi_us":  ["CPIAUCSL"],                                   # US CPI
    "cpi_jp":  ["JPNCPIALLMINMEI", "CPALTT01JPM661N"],         # Japan CPI
    "rate_us": ["IR3TIB01USM156N", "TB3MS"],                   # US 3m rate
    "rate_jp": ["IR3TIB01JPM156N", "IRSTCI01JPM156N"],         # Japan 3m interbank rate
}

def fetch(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    raw = pd.read_csv(url, parse_dates=[0], index_col=0)
    return pd.to_numeric(raw.iloc[:, 0], errors="coerce")

@st.cache_data(ttl=86400)
def load_data():
    monthly, used = {}, {}
    for name, ids in SERIES.items():
        err = None
        for sid in ids:
            try:
                monthly[name] = fetch(sid).resample("MS").mean(); used[name] = sid; break
            except Exception as exc:
                err = exc
        if name not in monthly:
            raise RuntimeError(f"Could not download FRED series '{name}' (tried {ids}).") from err
    data = pd.DataFrame(monthly).dropna()
    data.index.name = "date"
    return data, used

try:
    df, used_ids = load_data()
except Exception as exc:
    st.error("The dashboard could not download data from FRED. Please refresh and try again.")
    st.exception(exc)
    st.stop()

if df.empty:
    st.error("FRED returned no complete observations for the selected series.")
    st.stop()

# Keep the latest ten years of available monthly observations.
latest_date = df.index.max()
df = df.loc[df.index >= latest_date - pd.DateOffset(years=10)].copy()
st.caption(f"Data period: {df.index.min():%b %Y} to {df.index.max():%b %Y} | Monthly observations | FRED")
st.download_button("Download compiled dataset (CSV)", df.to_csv().encode(), "usd_jpy_dataset.csv", "text/csv")

# ---------- Derived variables ----------
df["infl_us"] = df.cpi_us.pct_change(12) * 100            # YoY %
df["infl_jp"] = df.cpi_jp.pct_change(12) * 100
df["infl_diff"] = df.infl_jp - df.infl_us                  # pi_JPY - pi_USD
df["rate_diff"] = df.rate_jp - df.rate_us                  # i_JPY - i_USD
df["dS12"] = df.spot.pct_change(12) * 100                  # realised % change in JPY/USD over past 12m (+ = JPY depreciation)
df["dS12_fwd"] = (df.spot.shift(-12) / df.spot - 1) * 100  # realised change over NEXT 12m

tab1, tab2, tab3 = st.tabs(["PPP & Misalignment", "Interest Parity & Carry", "International Fisher Effect"])

# ================= TAB 1: Relative PPP =================
with tab1:
    st.subheader("Relative PPP: Actual vs PPP-implied spot")
    dates = list(df.index.strftime("%Y-%m"))
    c1, c2 = st.columns(2)
    base = c1.selectbox("Base period (assumed equilibrium)", dates, index=0)
    tol = c2.slider("Tolerance band (%)", 1, 20, 5)
    b = df.loc[df.index.strftime("%Y-%m") == base].iloc[0]
    # S_ppp(t) = S_0 * (P_jp,t / P_jp,0) / (P_us,t / P_us,0)
    df["ppp"] = b.spot * (df.cpi_jp / b.cpi_jp) / (df.cpi_us / b.cpi_us)
    df["mis"] = (df.spot / df.ppp - 1) * 100
    last = df.iloc[-1]
    # Spot > PPP: JPY buys fewer USD than PPP implies -> JPY undervalued
    if last.mis > tol:
        st.error(f"JPY UNDERVALUED by {last.mis:.1f}% (spot above PPP rate)")
    elif last.mis < -tol:
        st.warning(f"JPY OVERVALUED by {abs(last.mis):.1f}% (spot below PPP rate)")
    else:
        st.success(f"JPY within ±{tol}% of PPP ({last.mis:.1f}%): fairly valued")
    f = go.Figure()
    f.add_scatter(x=df.index, y=df.spot, name="Actual spot")
    f.add_scatter(x=df.index, y=df.ppp, name="PPP-implied spot", line=dict(dash="dash"))
    f.update_layout(yaxis_title="JPY per USD", height=420)
    st.plotly_chart(f, use_container_width=True)
    st.bar_chart(df.mis.rename("Misalignment %"))

# ================= TAB 2: IRP & Carry =================
with tab2:
    st.subheader("Interest rate parity & carry trade tracker")
    # UIP: expected dS = i_jp - i_us ; CIP-implied forward premium = (i_jp - i_us)/(1+i_us)
    df["cip_prem"] = (df.rate_jp - df.rate_us) / (1 + df.rate_us / 100)
    # Carry trade: borrow JPY (low rate), invest USD (high rate), unhedged, 12m hold.
    # Return ≈ (i_us - i_jp) + dS_fwd   (dS in JPY per USD; USD appreciation adds to profit)
    df["carry"] = -df.rate_diff + df.dS12_fwd
    c = df.dropna(subset=["carry"]).copy()
    c["carry_idx"] = (1 + c.carry / 100).cumprod() * 100  # index, start = 100 (overlapping 12m windows, illustrative)
    f2 = make_subplots(specs=[[{"secondary_y": True}]])
    f2.add_scatter(x=df.index, y=df.rate_diff, name="Yield differential (JPY-USD, %)", secondary_y=False)
    f2.add_bar(x=df.index, y=df.dS12, name="12m spot change (+ = JPY depreciation, %)", opacity=.4, secondary_y=True)
    f2.update_layout(height=420)
    st.plotly_chart(f2, use_container_width=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Avg annual carry return (UIP failure)", f"{c.carry.mean():.2f}%")
    m2.metric("Hit rate (carry > 0)", f"{(c.carry > 0).mean()*100:.0f}%")
    m3.metric("Sharpe-like (mean/std)", f"{c.carry.mean()/c.carry.std():.2f}")
    # UIP test: dS_fwd = a + b*(i_diff); UIP holds if b ≈ 1, a ≈ 0
    b_uip, a_uip = np.polyfit(c.rate_diff, c.dS12_fwd, 1)
    verdict = "UIP broadly holds" if abs(b_uip - 1) < .25 else "UIP rejected (carry is exploitable)" if b_uip < .75 else "UIP overshoots"
    st.info(f"UIP regression slope = {b_uip:.2f} (UIP predicts 1.0): {verdict}.")
    st.line_chart(c.carry_idx.rename("Carry profitability index (start=100)"))
    st.caption("CIP needs forward quotes, which FRED lacks. The CIP-implied forward premium is stored as df['cip_prem']; compare with market forwards if you add them.")

# ================= TAB 3: International Fisher Effect =================
with tab3:
    st.subheader("International Fisher Effect: do rate gaps reflect inflation gaps?")
    d = df.dropna(subset=["infl_diff", "rate_diff"])
    slope, icpt = np.polyfit(d.infl_diff, d.rate_diff, 1)
    r = d.infl_diff.corr(d.rate_diff)
    xs = np.linspace(d.infl_diff.min(), d.infl_diff.max(), 50)
    fs = go.Figure()
    fs.add_scatter(x=d.infl_diff, y=d.rate_diff, mode="markers", name="Monthly obs", text=d.index.strftime("%Y-%m"))
    fs.add_scatter(x=xs, y=icpt + slope * xs, name=f"OLS fit (slope {slope:.2f})")
    fs.add_scatter(x=xs, y=xs, name="Fisher line (slope 1)", line=dict(dash="dash"))
    fs.update_layout(xaxis_title="Inflation differential (JP-US, pp)", yaxis_title="Interest differential (JP-US, pp)", height=420)
    st.plotly_chart(fs, use_container_width=True)
    k1, k2, k3 = st.columns(3)
    k1.metric("Slope (Fisher = 1)", f"{slope:.2f}")
    k2.metric("Intercept (real-rate gap)", f"{icpt:.2f} pp")
    k3.metric("Correlation", f"{r:.2f}")
    if abs(slope - 1) < .25 and r > .5:
        st.success("Fisher Effect supported: rate gaps track inflation gaps.")
    else:
        st.warning("Fisher Effect weak: real-rate differentials or risk premia are driving rate gaps.")
    f3 = make_subplots(specs=[[{"secondary_y": True}]])
    f3.add_scatter(x=d.index, y=d.infl_diff, name="Inflation diff (pp)", secondary_y=False)
    f3.add_scatter(x=d.index, y=d.rate_diff, name="Interest diff (pp)", secondary_y=True)
    f3.update_layout(height=380)
    st.plotly_chart(f3, use_container_width=True)
    st.caption("Note: realised YoY inflation is used as a proxy for expected inflation.")

with st.expander("Data source mapping (FRED series used)"):
    st.write(used_ids)
