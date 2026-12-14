"""NIFTY 200 dashboard: snapshot, Order Block charts, Liquidity Board, Market X-Ray.

All signals are computed from Yahoo daily candles (delayed, not live and not
real institutional order-flow). Educational use only, not investment advice.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import requests
import yfinance as yf
from io import StringIO

CONSTITUENTS_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv"


def get_symbols() -> list[str]:
    """Load the official NIFTY 200 constituent list and map to Yahoo tickers."""
    response = requests.get(CONSTITUENTS_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    response.raise_for_status()
    constituents = pd.read_csv(StringIO(response.content.decode("utf-8-sig")))
    symbol_col = next((c for c in constituents.columns if c.strip().upper() == "SYMBOL"), None)
    if not symbol_col:
        raise ValueError(f"NSE CSV has no SYMBOL column. Columns: {list(constituents.columns)}")
    symbols = constituents[symbol_col].dropna().astype(str).str.strip().str.upper()
    symbols = symbols[symbols.ne("")].drop_duplicates().tolist()
    if len(symbols) < 150:
        raise ValueError(f"Expected around 200 constituents; found only {len(symbols)}")
    return [f"{s}.NS" for s in symbols]


def field(data: pd.DataFrame, ticker: str, name: str) -> pd.Series:
    """Get a field from yfinance output across its possible column layouts."""
    if isinstance(data.columns, pd.MultiIndex):
        if (name, ticker) in data.columns:
            return data[(name, ticker)].dropna()
        if (ticker, name) in data.columns:
            return data[(ticker, name)].dropna()
        return pd.Series(dtype="float64")
    if name in data.columns:
        return data[name].dropna()
    return pd.Series(dtype="float64")

st.set_page_config(page_title="NIFTY 200 Dashboard", layout="wide")
st.title("NIFTY 200 – Order Blocks & Liquidity")
st.caption(
    "Daily candles se banaye gaye zones (Yahoo, delayed). Ye live institutional "
    "data nahi hai, sirf price-action ka approximation hai. Investment advice nahi."
)

# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


@st.cache_data(ttl=3600, show_spinner="Data fetch ho raha hai (1-2 min lag sakte hain)...")
def load_data():
    tickers = get_symbols()
    raw = yf.download(
        tickers=tickers,
        period="6mo",
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        actions=False,
        threads=True,
        progress=False,
        timeout=30,
    )

    history_rows, latest_rows, failed = [], [], []
    for ticker in tickers:
        close = field(raw, ticker, "Close")
        if close.empty:
            failed.append(ticker)
            continue
        volume = field(raw, ticker, "Volume")
        history = pd.DataFrame({"Close": close})
        for name in ("Open", "High", "Low", "Volume"):
            history[name] = field(raw, ticker, name).reindex(history.index)
        history.insert(0, "Ticker", ticker)
        history.index.name = "Date"
        history_rows.append(history.reset_index())

        last = close.iloc[-1]
        prev = close.iloc[-2] if len(close) > 1 else float("nan")
        c20 = close.iloc[-21] if len(close) >= 21 else float("nan")
        latest_rows.append({
            "Ticker": ticker,
            "Date": close.index[-1].date().isoformat(),
            "Close": float(last),
            "Day_Change_Pct": float((last / prev - 1) * 100) if pd.notna(prev) and prev else float("nan"),
            "Return_20D_Pct": float((last / c20 - 1) * 100) if pd.notna(c20) and c20 else float("nan"),
            "Volume": float(volume.iloc[-1]) if not volume.empty else float("nan"),
            "Avg_Volume_20D": float(volume.tail(20).mean()) if not volume.empty else float("nan"),
        })

    if not latest_rows:
        raise RuntimeError("Yahoo se koi data nahi aaya.")
    latest = pd.DataFrame(latest_rows).sort_values("Day_Change_Pct", ascending=False)
    history = pd.concat(history_rows, ignore_index=True).sort_values(["Ticker", "Date"])
    history["Date"] = pd.to_datetime(history["Date"]).dt.tz_localize(None)
    return latest, history, failed


# --------------------------------------------------------------------------
# Analysis: order blocks + liquidity
# --------------------------------------------------------------------------


def clean(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.dropna(subset=["Open", "High", "Low", "Close"])
        .sort_values("Date")
        .reset_index(drop=True)
    )


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=1).mean()


def analyze(df: pd.DataFrame, lookahead: int, atr_mult: float, swing_n: int):
    """Return (order_blocks, liquidity_levels) for one stock's cleaned candles."""
    n = len(df)
    o, h, l, c = (df[k].values for k in ("Open", "High", "Low", "Close"))
    a = atr(df).values

    # --- Order blocks: last opposite candle before an impulsive move ---------
    obs = []
    for i in range(n - 2):
        end = min(i + lookahead, n - 1)
        fut_c = c[i + 1 : end + 1]
        if len(fut_c) == 0:
            continue
        if c[i] < o[i] and c[i + 1] > o[i + 1] and fut_c.max() - h[i] > atr_mult * a[i]:
            kind = "Bullish"
            broken = bool((c[i + 1 :] < l[i]).any())
            tested = bool((l[end + 1 :] <= h[i]).any())
        elif c[i] > o[i] and c[i + 1] < o[i + 1] and l[i] - fut_c.min() > atr_mult * a[i]:
            kind = "Bearish"
            broken = bool((c[i + 1 :] > h[i]).any())
            tested = bool((h[end + 1 :] >= l[i]).any())
        else:
            continue
        if broken:
            continue
        obs.append({
            "kind": kind, "idx": i, "date": df["Date"].iloc[i],
            "low": float(l[i]), "high": float(h[i]), "tested": tested,
        })

    # --- Liquidity: swing highs/lows that price has not yet taken out ---------
    liq = []
    for i in range(swing_n, n - swing_n):
        window = slice(i - swing_n, i + swing_n + 1)
        if h[i] == h[window].max():
            level = float(h[i])
            beyond = np.where(h[i + 1 :] > level)[0]
            swept = len(beyond) > 0
            recent = False
            if swept:
                j = i + 1 + int(beyond[0])
                recent = j >= n - 3 and c[j] < level
            liq.append({"side": "Buy-side", "idx": i, "date": df["Date"].iloc[i],
                        "level": level, "swept": swept, "recent_sweep": recent, "equal": False})
        if l[i] == l[window].min():
            level = float(l[i])
            beyond = np.where(l[i + 1 :] < level)[0]
            swept = len(beyond) > 0
            recent = False
            if swept:
                j = i + 1 + int(beyond[0])
                recent = j >= n - 3 and c[j] > level
            liq.append({"side": "Sell-side", "idx": i, "date": df["Date"].iloc[i],
                        "level": level, "swept": swept, "recent_sweep": recent, "equal": False})

    # equal highs / equal lows (within 0.2%) among unswept levels
    for side in ("Buy-side", "Sell-side"):
        pool = [x for x in liq if x["side"] == side and not x["swept"]]
        for x in pool:
            x["equal"] = any(
                y is not x and abs(y["level"] - x["level"]) / x["level"] <= 0.002 for y in pool
            )
    return obs, liq


def make_chart(df, obs, liq, ticker, show_tested=True):
    last_date = df["Date"].iloc[-1]
    fig = go.Figure(go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name=ticker, increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
    ))
    for ob in obs:
        if ob["tested"] and not show_tested:
            continue
        bull = ob["kind"] == "Bullish"
        fig.add_shape(
            type="rect", x0=ob["date"], x1=last_date, y0=ob["low"], y1=ob["high"],
            fillcolor="rgba(38,166,154,0.25)" if bull else "rgba(239,83,80,0.25)",
            line_width=0, layer="below",
        )
        fig.add_annotation(
            x=last_date, y=(ob["low"] + ob["high"]) / 2, xanchor="left", showarrow=False,
            text=f"{'Bull' if bull else 'Bear'} OB{' (tested)' if ob['tested'] else ''}",
            font=dict(size=10, color="#26a69a" if bull else "#ef5350"),
        )
    for x in liq:
        if x["swept"]:
            continue
        buy = x["side"] == "Buy-side"
        fig.add_shape(
            type="line", x0=x["date"], x1=last_date, y0=x["level"], y1=x["level"],
            line=dict(color="#ffa726" if buy else "#42a5f5", width=1, dash="dot"),
        )
        label = ("EQH" if x["equal"] else "BSL") if buy else ("EQL" if x["equal"] else "SSL")
        fig.add_annotation(
            x=last_date, y=x["level"], xanchor="left", showarrow=False, text=label,
            font=dict(size=9, color="#ffa726" if buy else "#42a5f5"),
        )
    fig.update_layout(
        height=600, xaxis_rangeslider_visible=False, margin=dict(l=10, r=60, t=30, b=10),
        title=f"{ticker}: Order Blocks & Liquidity",
    )
    return fig


@st.cache_data(show_spinner="Poore NIFTY 200 ko scan kar raha hoon...")
def run_scan(history: pd.DataFrame, latest: pd.DataFrame, lookahead, atr_mult, swing_n, prox):
    vol_map = latest.set_index("Ticker")
    ret_map = vol_map["Return_20D_Pct"].to_dict()
    avgv = vol_map["Avg_Volume_20D"].to_dict()
    lastv = vol_map["Volume"].to_dict()

    board_rows, xray_rows = [], []
    for ticker, raw in history.groupby("Ticker"):
        df = clean(raw)
        if len(df) < 30:
            continue
        obs, liq = analyze(df, lookahead, atr_mult, swing_n)
        price = float(df["Close"].iloc[-1])

        # ---- liquidity board row
        above = [x for x in liq if x["side"] == "Buy-side" and not x["swept"] and x["level"] > price]
        below = [x for x in liq if x["side"] == "Sell-side" and not x["swept"] and x["level"] < price]
        bsl = min(above, key=lambda x: x["level"]) if above else None
        ssl = max(below, key=lambda x: x["level"]) if below else None
        recent_up = any(x["side"] == "Buy-side" and x["recent_sweep"] for x in liq)
        recent_dn = any(x["side"] == "Sell-side" and x["recent_sweep"] for x in liq)
        board_rows.append({
            "Ticker": ticker,
            "Price": round(price, 2),
            "BuySide_Level": round(bsl["level"], 2) if bsl else np.nan,
            "BuySide_Dist_%": round((bsl["level"] / price - 1) * 100, 2) if bsl else np.nan,
            "Equal_Highs": bool(bsl and bsl["equal"]),
            "SellSide_Level": round(ssl["level"], 2) if ssl else np.nan,
            "SellSide_Dist_%": round((1 - ssl["level"] / price) * 100, 2) if ssl else np.nan,
            "Equal_Lows": bool(ssl and ssl["equal"]),
            "Recent_Sweep": (
                "Buy-side swept, rejected (bearish)" if recent_up
                else "Sell-side swept, rejected (bullish)" if recent_dn else ""
            ),
        })

        # ---- x-ray row
        setups, bull, bear, best_dist, zone = [], 0, 0, np.nan, ""
        for ob in obs:
            if ob["kind"] == "Bullish":
                dist = 0.0 if ob["low"] <= price <= ob["high"] else (price - ob["high"]) / price * 100
            else:
                dist = 0.0 if ob["low"] <= price <= ob["high"] else (ob["low"] - price) / price * 100
            if dist < 0 or dist > prox:
                continue
            if np.isnan(best_dist) or dist < best_dist:
                best_dist, zone = dist, f"{ob['low']:.2f} - {ob['high']:.2f} ({ob['kind']})"
            where = "inside" if dist == 0 else f"{dist:.1f}% from"
            setups.append(f"Price {where} {ob['kind'].lower()} OB")
            if ob["kind"] == "Bullish":
                bull += 1
            else:
                bear += 1
        if recent_dn:
            setups.append("Sell-side liquidity swept")
            bull += 1
        if recent_up:
            setups.append("Buy-side liquidity swept")
            bear += 1
        al, lv = avgv.get(ticker, np.nan), lastv.get(ticker, np.nan)
        xray_rows.append({
            "Ticker": ticker,
            "Price": round(price, 2),
            "Bias": "Bullish" if bull > bear else "Bearish" if bear > bull else ("Mixed" if setups else "-"),
            "Setup": "; ".join(setups),
            "Nearest_OB_Zone": zone,
            "OB_Dist_%": round(best_dist, 2) if not np.isnan(best_dist) else np.nan,
            "Volume_vs_20D_Avg": round(lv / al, 2) if al and not np.isnan(al) and not np.isnan(lv) else np.nan,
            "Return_20D_%": round(ret_map.get(ticker, np.nan), 2),
        })
    return pd.DataFrame(board_rows), pd.DataFrame(xray_rows)


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")
    lookahead = st.slider("Impulse window (candles)", 2, 10, 5)
    atr_mult = st.slider("Impulse strength (x ATR)", 0.5, 4.0, 1.5, 0.1)
    swing_n = st.slider("Swing sensitivity (candles each side)", 2, 6, 3)
    prox = st.slider("Zone ke 'paas' ka matlab (%)", 0.5, 10.0, 3.0, 0.5)
    if st.button("Refresh data"):
        st.cache_data.clear()

try:
    latest, history, failed = load_data()
except Exception as exc:
    st.error(f"Data load nahi hua: {exc}")
    st.stop()

board, xray = run_scan(history, latest, lookahead, atr_mult, swing_n, prox)

tab_snap, tab_ob, tab_liq, tab_xray = st.tabs(
    ["Snapshot", "Order Block Chart", "Liquidity Board", "Market X-Ray"]
)

with tab_snap:
    st.dataframe(latest, use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    c1.download_button("Latest CSV", latest.to_csv(index=False), "nifty200_latest.csv", "text/csv")
    c2.download_button("History CSV", history.to_csv(index=False), "nifty200_history.csv", "text/csv")
    if failed:
        st.caption(f"Data nahi mila: {', '.join(failed)}")

with tab_ob:
    st.markdown(
        "**Hari patti** = bullish order block (demand), **laal patti** = bearish order block (supply). "
        "**BSL/SSL** = buy-side / sell-side liquidity (swing high/low jo abhi tak todi nahi gayi), "
        "**EQH/EQL** = equal highs/lows (stops ka bada jhund)."
    )
    ticker = st.selectbox("Stock chuno", sorted(latest["Ticker"].tolist()), key="ob_ticker")
    show_tested = st.checkbox("Tested (dobara touch hue) zones bhi dikhao", value=True)
    df = clean(history[history["Ticker"] == ticker])
    obs, liq = analyze(df, lookahead, atr_mult, swing_n)
    st.plotly_chart(make_chart(df, obs, liq, ticker, show_tested), use_container_width=True)
    if obs:
        st.dataframe(
            pd.DataFrame(obs)[["kind", "date", "low", "high", "tested"]],
            use_container_width=True, hide_index=True,
        )
    else:
        st.info("Is stock mein abhi koi valid order block nahi mila. Sidebar se strength kam karke dekho.")

with tab_liq:
    st.markdown(
        "Har stock ke sabse paas ke **unswept** liquidity levels: upar buy-side (stops of shorts), "
        "neeche sell-side (stops of longs). Distance jitni kam, level utna paas."
    )
    only_sweep = st.checkbox("Sirf recent sweep wale", value=False)
    only_equal = st.checkbox("Sirf equal highs/lows wale", value=False)
    view = board.copy()
    if only_sweep:
        view = view[view["Recent_Sweep"] != ""]
    if only_equal:
        view = view[view["Equal_Highs"] | view["Equal_Lows"]]
    sort_by = st.radio("Sort by", ["BuySide_Dist_%", "SellSide_Dist_%"], horizontal=True)
    st.dataframe(view.sort_values(sort_by), use_container_width=True, hide_index=True)

with tab_xray:
    st.markdown(
        "Poore NIFTY 200 mein se wo stocks jo kisi order block ke paas/andar hain ya jahan "
        "haal hi mein liquidity sweep hua hai."
    )
    bias = st.multiselect("Bias", ["Bullish", "Bearish", "Mixed"], default=["Bullish", "Bearish", "Mixed"])
    min_vol = st.slider("Minimum volume vs 20D avg (x)", 0.0, 3.0, 0.0, 0.1)
    view = xray[(xray["Setup"] != "") & xray["Bias"].isin(bias)]
    view = view[view["Volume_vs_20D_Avg"].fillna(0) >= min_vol]
    st.caption(f"{len(view)} stocks mile")
    st.dataframe(
        view.sort_values("OB_Dist_%", na_position="last"),
        use_container_width=True, hide_index=True,
    )
