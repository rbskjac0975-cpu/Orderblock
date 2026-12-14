"""NIFTY 200 Order Block terminal (Streamlit).

Tabs: Terminal (live-ish intraday boards) | Daily Scanner | Trading Journal.
Data: Yahoo Finance via yfinance (delayed, may be incomplete). Zones, scores and
rankings are this app's own price-action approximations, not institutional
order-flow data. Educational use only, not investment advice.
"""

from __future__ import annotations

from datetime import time as dtime
from io import StringIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

IST = "Asia/Kolkata"
CONSTITUENTS_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv"

st.set_page_config(page_title="OrderBlock Terminal - NIFTY 200", layout="wide")

# ==========================================================================
# Data loading
# ==========================================================================


@st.cache_data(ttl=86400, show_spinner="NIFTY 200 list la raha hoon...")
def get_universe() -> pd.DataFrame:
    """Official NIFTY 200 constituents with their NSE industry."""
    response = requests.get(CONSTITUENTS_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    response.raise_for_status()
    raw = pd.read_csv(StringIO(response.content.decode("utf-8-sig")))
    cols = {c.strip().upper(): c for c in raw.columns}
    if "SYMBOL" not in cols:
        raise ValueError(f"NSE CSV has no SYMBOL column. Columns: {list(raw.columns)}")
    out = pd.DataFrame({
        "Symbol": raw[cols["SYMBOL"]].astype(str).str.strip().str.upper(),
        "Industry": raw[cols["INDUSTRY"]].astype(str).str.strip() if "INDUSTRY" in cols else "NA",
    })
    out = out[out["Symbol"].ne("") & out["Symbol"].ne("NAN")].drop_duplicates("Symbol")
    if len(out) < 150:
        raise ValueError(f"Expected around 200 constituents; found only {len(out)}")
    out["Ticker"] = out["Symbol"] + ".NS"
    return out.reset_index(drop=True)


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


def _to_long(raw: pd.DataFrame, tickers) -> pd.DataFrame:
    rows = []
    for ticker in tickers:
        close = field(raw, ticker, "Close")
        if close.empty:
            continue
        df = pd.DataFrame({"Close": close})
        for name in ("Open", "High", "Low", "Volume"):
            df[name] = field(raw, ticker, name).reindex(df.index)
        df.insert(0, "Ticker", ticker)
        df.index.name = "Date"
        rows.append(df.reset_index())
    if not rows:
        raise RuntimeError("Yahoo se koi data nahi aaya.")
    out = pd.concat(rows, ignore_index=True)
    d = pd.to_datetime(out["Date"])
    if d.dt.tz is not None:
        d = d.dt.tz_convert(IST).dt.tz_localize(None)
    out["Date"] = d
    return out.sort_values(["Ticker", "Date"]).reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner="Daily data fetch ho raha hai (1-2 min lag sakte hain)...")
def load_daily(tickers: tuple):
    raw = yf.download(
        tickers=list(tickers), period="6mo", interval="1d", group_by="ticker",
        auto_adjust=False, actions=False, threads=True, progress=False, timeout=30,
    )
    history = _to_long(raw, tickers)
    failed = [t for t in tickers if t not in set(history["Ticker"])]
    rows = []
    for tk, g in history.groupby("Ticker"):
        close, volume = g["Close"], g["Volume"]
        last = close.iloc[-1]
        prev = close.iloc[-2] if len(close) > 1 else np.nan
        c20 = close.iloc[-21] if len(close) >= 21 else np.nan
        rows.append({
            "Ticker": tk,
            "Date": g["Date"].iloc[-1].date().isoformat(),
            "Close": float(last),
            "Day_Change_Pct": float((last / prev - 1) * 100) if pd.notna(prev) and prev else np.nan,
            "Return_20D_Pct": float((last / c20 - 1) * 100) if pd.notna(c20) and c20 else np.nan,
            "Volume": float(volume.iloc[-1]) if pd.notna(volume.iloc[-1]) else np.nan,
            "Avg_Volume_20D": float(volume.tail(20).mean()),
        })
    latest = pd.DataFrame(rows).sort_values("Day_Change_Pct", ascending=False)
    return latest, history, failed


@st.cache_data(ttl=60, show_spinner="Intraday data fetch ho raha hai...")
def load_intraday(tickers: tuple, interval: str) -> pd.DataFrame:
    raw = yf.download(
        tickers=list(tickers), period="5d", interval=interval, group_by="ticker",
        auto_adjust=False, actions=False, threads=True, progress=False, timeout=30,
    )
    return _to_long(raw, tickers)


# ==========================================================================
# Analysis: order blocks + liquidity
# ==========================================================================


def clean(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.dropna(subset=["Open", "High", "Low", "Close"])
        .sort_values("Date")
        .reset_index(drop=True)
    )


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=1).mean()


def analyze(df, lookahead, atr_mult, swing_n, keep_broken=False):
    """Order blocks and liquidity levels for one stock's cleaned candles."""
    n = len(df)
    if n < 6:
        return [], []
    o, h, l, c = (df[k].values for k in ("Open", "High", "Low", "Close"))
    a = atr(df).values

    obs = []
    for i in range(n - 2):
        end = min(i + lookahead, n - 1)
        fut_c = c[i + 1 : end + 1]
        if len(fut_c) == 0:
            continue
        if c[i] < o[i] and c[i + 1] > o[i + 1] and fut_c.max() - h[i] > atr_mult * a[i]:
            kind = "Bullish"
            brk = np.where(c[i + 1 :] < l[i])[0]
            tested = bool((l[end + 1 :] <= h[i]).any())
        elif c[i] > o[i] and c[i + 1] < o[i + 1] and l[i] - fut_c.min() > atr_mult * a[i]:
            kind = "Bearish"
            brk = np.where(c[i + 1 :] > h[i])[0]
            tested = bool((h[end + 1 :] >= l[i]).any())
        else:
            continue
        broken = len(brk) > 0
        if broken and not keep_broken:
            continue
        obs.append({
            "kind": kind, "idx": i, "date": df["Date"].iloc[i],
            "low": float(l[i]), "high": float(h[i]), "tested": tested,
            "broken": broken, "end_idx": i + 1 + int(brk[0]) if broken else n - 1,
        })

    liq = []
    for i in range(swing_n, n - swing_n):
        window = slice(i - swing_n, i + swing_n + 1)
        if h[i] == h[window].max():
            level = float(h[i])
            beyond = np.where(h[i + 1 :] > level)[0]
            swept = len(beyond) > 0
            j = i + 1 + int(beyond[0]) if swept else n - 1
            liq.append({"side": "Buy-side", "idx": i, "date": df["Date"].iloc[i], "level": level,
                        "swept": swept, "end_idx": j, "equal": False,
                        "recent_sweep": bool(swept and j >= n - 3 and c[j] < level)})
        if l[i] == l[window].min():
            level = float(l[i])
            beyond = np.where(l[i + 1 :] < level)[0]
            swept = len(beyond) > 0
            j = i + 1 + int(beyond[0]) if swept else n - 1
            liq.append({"side": "Sell-side", "idx": i, "date": df["Date"].iloc[i], "level": level,
                        "swept": swept, "end_idx": j, "equal": False,
                        "recent_sweep": bool(swept and j >= n - 3 and c[j] > level)})

    for side in ("Buy-side", "Sell-side"):
        pool = [x for x in liq if x["side"] == side and not x["swept"]]
        for x in pool:
            x["equal"] = any(
                y is not x and abs(y["level"] - x["level"]) / x["level"] <= 0.002 for y in pool
            )
    return obs, liq


def make_chart(df, obs, liq, title, show_tested=True, show_history=False,
               label_current_only=False, extra=None, daily=False, height=600):
    first_date, last_date = df["Date"].iloc[0], df["Date"].iloc[-1]
    fig = go.Figure(go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name=title, increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
    ))

    active_obs = [ob for ob in obs if not ob.get("broken")]
    current_ob = max(active_obs, key=lambda ob: ob["idx"]) if active_obs else None

    for ob in obs:
        active = not ob.get("broken")
        if not active and not show_history:
            continue
        if active and ob["tested"] and not show_tested:
            continue
        bull = ob["kind"] == "Bullish"
        alpha = 0.25 if active else 0.10
        fig.add_shape(
            type="rect", x0=ob["date"], x1=df["Date"].iloc[ob["end_idx"]],
            y0=ob["low"], y1=ob["high"], line_width=0, layer="below",
            fillcolor=f"rgba(38,166,154,{alpha})" if bull else f"rgba(239,83,80,{alpha})",
        )
        if active and (not label_current_only or ob is current_ob):
            fig.add_annotation(
                x=last_date, y=(ob["low"] + ob["high"]) / 2, xanchor="left", showarrow=False,
                text=f"{'Bull' if bull else 'Bear'} OB{' (tested)' if ob['tested'] else ''}",
                font=dict(size=10, color="#26a69a" if bull else "#ef5350"),
            )

    for x in liq:
        if x["swept"] and not show_history:
            continue
        buy = x["side"] == "Buy-side"
        color = "#ffa726" if buy else "#42a5f5"
        fig.add_shape(
            type="line", x0=x["date"], x1=df["Date"].iloc[x["end_idx"]], y0=x["level"], y1=x["level"],
            line=dict(color=color, width=1, dash="dot"), opacity=0.35 if x["swept"] else 1.0,
        )
        if not x["swept"]:
            label = ("EQH" if x["equal"] else "BSL") if buy else ("EQL" if x["equal"] else "SSL")
            fig.add_annotation(x=last_date, y=x["level"], xanchor="left", showarrow=False,
                               text=label, font=dict(size=9, color=color))

    for lv in extra or []:
        if lv.get("y1") is not None:
            fig.add_shape(type="rect", x0=first_date, x1=last_date, y0=lv["y0"], y1=lv["y1"],
                          line=dict(color="#ab47bc", width=1, dash="dash"),
                          fillcolor="rgba(171,71,188,0.08)", layer="below")
            y = (lv["y0"] + lv["y1"]) / 2
        else:
            fig.add_shape(type="line", x0=first_date, x1=last_date, y0=lv["y0"], y1=lv["y0"],
                          line=dict(color="#ab47bc", width=1, dash="dash"))
            y = lv["y0"]
        fig.add_annotation(x=first_date, y=y, xanchor="left", yanchor="bottom", showarrow=False,
                           text=lv["label"], font=dict(size=9, color="#ab47bc"))

    fig.update_layout(height=height, xaxis_rangeslider_visible=False,
                      margin=dict(l=10, r=70, t=40, b=10), title=title)
    if daily:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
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

        above = [x for x in liq if x["side"] == "Buy-side" and not x["swept"] and x["level"] > price]
        below = [x for x in liq if x["side"] == "Sell-side" and not x["swept"] and x["level"] < price]
        bsl = min(above, key=lambda x: x["level"]) if above else None
        ssl = max(below, key=lambda x: x["level"]) if below else None
        recent_up = any(x["side"] == "Buy-side" and x["recent_sweep"] for x in liq)
        recent_dn = any(x["side"] == "Sell-side" and x["recent_sweep"] for x in liq)
        board_rows.append({
            "Ticker": ticker, "Price": round(price, 2),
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

        setups, bull, bear, best_dist, zone = [], 0, 0, np.nan, ""
        for ob in obs:
            inside = ob["low"] <= price <= ob["high"]
            if ob["kind"] == "Bullish":
                dist = 0.0 if inside else (price - ob["high"]) / price * 100
            else:
                dist = 0.0 if inside else (ob["low"] - price) / price * 100
            if dist < 0 or dist > prox:
                continue
            if np.isnan(best_dist) or dist < best_dist:
                best_dist, zone = dist, f"{ob['low']:.2f} - {ob['high']:.2f} ({ob['kind']})"
            setups.append(f"Price {'inside' if dist == 0 else f'{dist:.1f}% from'} {ob['kind'].lower()} OB")
            bull += ob["kind"] == "Bullish"
            bear += ob["kind"] == "Bearish"
        if recent_dn:
            setups.append("Sell-side liquidity swept")
            bull += 1
        if recent_up:
            setups.append("Buy-side liquidity swept")
            bear += 1
        al, lv = avgv.get(ticker, np.nan), lastv.get(ticker, np.nan)
        xray_rows.append({
            "Ticker": ticker, "Price": round(price, 2),
            "Bias": "Bullish" if bull > bear else "Bearish" if bear > bull else ("Mixed" if setups else "-"),
            "Setup": "; ".join(setups), "Nearest_OB_Zone": zone,
            "OB_Dist_%": round(best_dist, 2) if not np.isnan(best_dist) else np.nan,
            "Volume_vs_20D_Avg": round(lv / al, 2) if al and not np.isnan(al) and not np.isnan(lv) else np.nan,
            "Return_20D_%": round(ret_map.get(ticker, np.nan), 2),
        })
    return pd.DataFrame(board_rows), pd.DataFrame(xray_rows)


# ==========================================================================
# Terminal helpers: strength score, boards, sectors, market status
# ==========================================================================


@st.cache_data(show_spinner=False)
def daily_stats(history: pd.DataFrame, session_date) -> pd.DataFrame:
    """Previous close and typical daily range (%) per stock, before the session.

    Days with a >20% close-to-close jump (splits, bonuses, big special dividends)
    are left out of the range so corporate actions do not inflate the score.
    """
    out = {}
    for tk, g in history.groupby("Ticker"):
        g = clean(g)
        g = g[g["Date"].dt.date < session_date]
        if len(g) < 5:
            continue
        gap = g["Close"].pct_change().abs().fillna(0)
        rng = ((g["High"] - g["Low"]) / g["Close"] * 100)[gap <= 0.2].tail(20)
        out[tk] = {
            "prev_close": float(g["Close"].iloc[-1]),
            "avg_range": max(float(rng.mean()), 0.3) if len(rng) else 1.0,
        }
    return pd.DataFrame.from_dict(out, orient="index")


def build_board(intra: pd.DataFrame, stats: pd.DataFrame, ind_map: dict, session_date) -> pd.DataFrame:
    """One-directional intraday strength per stock.

    Score (0-100) = 60% move size relative to the stock's normal daily range
    + 40% path efficiency (net move / total candle-to-candle travel), where the
    efficiency only counts if the session moved the same way as the day change.
    """
    day = intra[intra["Date"].dt.date == session_date]
    rows = []
    for tk, g in day.groupby("Ticker"):
        g = clean(g)
        if g.empty or tk not in stats.index:
            continue
        prev, rng = stats.loc[tk, "prev_close"], stats.loc[tk, "avg_range"]
        open_, last = float(g["Open"].iloc[0]), float(g["Close"].iloc[-1])
        chg = (last / prev - 1) * 100
        closes = np.r_[open_, g["Close"].values]
        path = np.abs(np.diff(closes)).sum()
        net = last - open_
        eff = abs(net) / path if path > 0 else 0.0
        if np.sign(net) != np.sign(chg):
            eff = 0.0
        move = min(abs(chg) / rng, 2.0) / 2.0
        rows.append({
            "Ticker": tk, "Symbol": tk[:-3], "Industry": ind_map.get(tk, "NA"),
            "Last": round(last, 2), "Chg_%": round(chg, 2),
            "Score": round(100 * (0.6 * move + 0.4 * eff), 1),
            "Day_High": round(float(g["High"].max()), 2), "Day_Low": round(float(g["Low"].min()), 2),
            "Day_Open": round(open_, 2),
        })
    return pd.DataFrame(rows)


def rank_view(side_df: pd.DataFrame, side: str, stamp: str) -> pd.DataFrame:
    """Add rank and rank-change vs the previous refresh (kept in session_state)."""
    store = st.session_state.setdefault(f"rk_{side}", {"stamp": None, "cur": {}, "prev": {}})
    if store["stamp"] != stamp:
        store["prev"] = store["cur"]
        store["cur"] = {t: i + 1 for i, t in enumerate(side_df["Ticker"])}
        store["stamp"] = stamp
    prev = store["prev"]
    delta = []
    for i, t in enumerate(side_df["Ticker"]):
        r = i + 1
        if not prev:
            delta.append("")
        elif t not in prev:
            delta.append("NEW *" if r <= 10 else "NEW")
        else:
            m = prev[t] - r
            s = f"+{m}" if m > 0 else f"{m}" if m < 0 else "-"
            delta.append(s + (" *" if r <= 10 < prev[t] else ""))
    out = side_df[["Symbol", "Chg_%", "Score", "Last"]].copy()
    out.insert(0, "Chg", delta)
    out.insert(0, "Rank", range(1, len(out) + 1))
    return out


def market_status(session_date, last_ts) -> str:
    now = pd.Timestamp.now(tz=IST).tz_localize(None)
    if session_date != now.date():
        if now.weekday() < 5 and now.time() >= dtime(9, 20):
            return f"Market holiday ya aaj ka data nahi mila. {session_date:%d %b %Y} ka closing board"
        return f"Market closed. {session_date:%d %b %Y} ka closing board"
    if now.weekday() >= 5:
        return "Special session (weekend)"
    if now - last_ts <= pd.Timedelta(minutes=20) and now.time() <= dtime(15, 35):
        return "Market open"
    return "Market closed. Aaj ka closing board"


def breadth_bar(up: int, down: int, flat: int):
    tot = max(up + down + flat, 1)
    st.markdown(
        f"""<div style="display:flex;height:24px;border-radius:6px;overflow:hidden;
        font-size:12px;color:#fff;font-weight:600;line-height:24px;text-align:center">
        <div style="width:{up / tot * 100:.1f}%;background:#26a69a">{up}</div>
        <div style="width:{flat / tot * 100:.1f}%;background:#9e9e9e">{flat or ''}</div>
        <div style="width:{down / tot * 100:.1f}%;background:#ef5350">{down}</div></div>""",
        unsafe_allow_html=True,
    )


def market_map(board: pd.DataFrame):
    s = board.sort_values("Chg_%").reset_index(drop=True)
    colors = np.where(s["Chg_%"] >= 0, "#26a69a", "#ef5350")
    fig = go.Figure(go.Scatter(
        x=s.index, y=s["Chg_%"], mode="markers", text=s["Symbol"],
        marker=dict(size=7, color=colors),
        hovertemplate="%{text}: %{y:+.2f}%<extra></extra>",
    ))
    fig.add_hline(y=0, line_color="#9e9e9e", line_width=1)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(title="Day change %")
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    return fig


def sector_table(board: pd.DataFrame) -> pd.DataFrame:
    b = board.copy()
    b["Signed"] = np.where(b["Chg_%"] >= 0, b["Score"], -b["Score"])
    sec = b.groupby("Industry").agg(
        Stocks=("Ticker", "count"), Avg_Move=("Chg_%", "mean"), Avg_Strength=("Signed", "mean"),
    ).reset_index()
    sec["Avg_Move"] = sec["Avg_Move"].round(2)
    sec["Avg_Strength"] = sec["Avg_Strength"].round(1)
    return sec.sort_values("Avg_Strength", ascending=False).reset_index(drop=True)


def set_sel(ticker: str):
    st.session_state["sel_ticker"] = ticker


def step_sel(delta: int, options: list):
    cur = st.session_state.get("sel_ticker")
    i = options.index(cur) if cur in options else 0
    st.session_state["sel_ticker"] = options[(i + delta) % len(options)]


# ==========================================================================
# Journal helpers
# ==========================================================================

JCOLS = ["From", "To", "Symbol", "Side", "Qty", "Entry", "Exit", "Setup", "Note", "PnL"]


def trade_pnl(side, qty, entry, exit_):
    return (exit_ - entry) * qty if side == "Buy" else (entry - exit_) * qty


def pnl_heatmap(j: pd.DataFrame):
    d = j.assign(To=pd.to_datetime(j["To"]).dt.normalize()).groupby("To")["PnL"].sum()
    start = d.index.min() - pd.Timedelta(days=int(d.index.min().weekday()))
    days = pd.date_range(start, d.index.max(), freq="D")
    weeks = np.array([(x - start).days // 7 for x in days])
    z = np.full((7, int(weeks.max()) + 1), np.nan)
    for dt, wk in zip(days, weeks):
        if dt in d.index:
            z[dt.weekday(), wk] = d[dt]
    fig = go.Figure(go.Heatmap(
        z=z, x=[(start + pd.Timedelta(weeks=int(w))).strftime("%d %b") for w in range(z.shape[1])],
        y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], zmid=0, hoverongaps=False,
        colorscale=[[0, "#ef5350"], [0.5, "#eeeeee"], [1, "#26a69a"]],
        hovertemplate="Week of %{x}, %{y}: %{z:,.0f}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10))
    return fig


# ==========================================================================
# App
# ==========================================================================

st.title("OrderBlock Terminal: NIFTY 200")
st.caption(
    "Yahoo ka delayed data. Zones aur scores is app ke apne price-action approximations hain, "
    "asli institutional order-flow nahi. Investment advice nahi."
)

with st.sidebar:
    st.header("Settings")
    st.subheader("Terminal")
    interval = st.selectbox("Intraday candle", ["5m", "1m", "15m"], index=0)
    auto_refresh = st.checkbox("Har 1 minute auto-refresh", value=True)
    st.markdown("**Intraday zones**")
    i_look = st.slider("Impulse window (candles)", 2, 8, 4, key="i_look")
    i_atr = st.slider("Impulse strength (x ATR)", 0.5, 4.0, 1.2, 0.1, key="i_atr")
    i_swing = st.slider("Swing sensitivity", 1, 5, 2, key="i_swing")
    st.subheader("Daily scanner")
    lookahead = st.slider("Impulse window (candles)", 2, 10, 5)
    atr_mult = st.slider("Impulse strength (x ATR)", 0.5, 4.0, 1.5, 0.1)
    swing_n = st.slider("Swing sensitivity (candles each side)", 2, 6, 3)
    prox = st.slider("Zone ke 'paas' ka matlab (%)", 0.5, 10.0, 3.0, 0.5)
    if st.button("Refresh data"):
        st.cache_data.clear()

try:
    universe = get_universe()
except Exception as exc:
    st.error(f"NSE se NIFTY 200 list nahi mili: {exc}")
    st.stop()

tickers = tuple(universe["Ticker"])
ind_map = universe.set_index("Ticker")["Industry"].to_dict()

try:
    latest, history, failed = load_daily(tickers)
except Exception as exc:
    st.error(f"Daily data load nahi hua: {exc}")
    st.stop()


def render_terminal():
    try:
        intra = load_intraday(tickers, interval)
    except Exception as exc:
        st.error(f"Intraday data load nahi hua: {exc}")
        return

    session_date = intra["Date"].dt.date.max()
    last_ts = intra["Date"].max()
    stats = daily_stats(history, session_date)
    board = build_board(intra, stats, ind_map, session_date)
    if board.empty:
        st.warning("Is session ka board nahi ban paya (data kam hai).")
        return

    st.markdown(
        f"**{market_status(session_date, last_ts)}** &nbsp;|&nbsp; "
        f"last candle {last_ts:%d %b %H:%M} IST &nbsp;|&nbsp; {len(board)} stocks"
    )

    up, down = int((board["Chg_%"] > 0).sum()), int((board["Chg_%"] < 0).sum())
    flat = len(board) - up - down
    breadth_bar(up, down, flat)
    st.caption(f"Breadth: {up} up / {down} down / {flat} flat")

    # --- market map + sector flow
    sec = sector_table(board)
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Poora market ek nazar mein** (har dot ek stock)")
        st.plotly_chart(market_map(board))
        st.caption(f"Upar (Bullish): {up}   |   Neeche (Bearish): {down}")
    with right:
        st.markdown("**Sector flow**")
        lead, lag = sec.head(3), sec.tail(3).iloc[::-1]
        st.markdown(
            "Leading: " + ", ".join(f"{r.Industry} ({r.Avg_Move:+.2f}%)" for r in lead.itertuples()) + "  \n"
            "Lagging: " + ", ".join(f"{r.Industry} ({r.Avg_Move:+.2f}%)" for r in lag.itertuples())
        )
        st.dataframe(sec.rename(columns={"Avg_Move": "Avg move %", "Avg_Strength": "Avg strength"}),
                     hide_index=True, height=230)

    # --- boards
    bull = board[board["Chg_%"] > 0].sort_values("Score", ascending=False).reset_index(drop=True)
    bear = board[board["Chg_%"] < 0].sort_values("Score", ascending=False).reset_index(drop=True)
    stamp = str(last_ts)
    bull_v, bear_v = rank_view(bull, "bull", stamp), rank_view(bear, "bear", stamp)

    bc, rc = st.columns(2)
    for col, title, view, src, side in ((bc, "Bullish board", bull_v, bull, "bull"),
                                        (rc, "Bearish board", bear_v, bear, "bear")):
        with col:
            st.markdown(f"**{title}**")
            picks = src.head(5)
            cols = st.columns(max(len(picks), 1))
            for c, (_, r) in zip(cols, picks.iterrows()):
                c.button(f"{r['Symbol']} {r['Chg_%']:+.1f}%", key=f"pick_{side}_{r['Symbol']}",
                         on_click=set_sel, args=(r["Ticker"],))
            st.dataframe(view, hide_index=True, height=320)
    st.caption("Chg column: pichhle refresh se rank kitne sthaan badla (* = top 10 mein naya).")

    # --- selected stock chart
    st.divider()
    options = board.sort_values("Score", ascending=False)["Ticker"].tolist()
    if st.session_state.get("sel_ticker") not in options:
        st.session_state["sel_ticker"] = options[0]

    n1, n2, n3 = st.columns([1, 1, 4])
    n1.button("Prev", on_click=step_sel, args=(-1, options), key="prev_btn")
    n2.button("Next", on_click=step_sel, args=(1, options), key="next_btn")
    sel = n3.selectbox("Stock (search karo)", options, key="sel_ticker",
                       format_func=lambda t: t.replace(".NS", ""))

    day = clean(intra[(intra["Ticker"] == sel) & (intra["Date"].dt.date == session_date)])
    row = board[board["Ticker"] == sel].iloc[0]
    if len(day) < 8:
        st.info("Is stock ke liye abhi kam candles hain.")
        return

    obs, liq = analyze(day, i_look, i_atr, i_swing, keep_broken=True)

    # up to three daily levels near price ("where price could pause")
    extra = []
    d = clean(history[history["Ticker"] == sel])
    if len(d) >= 30:
        dobs, dliq = analyze(d, lookahead, atr_mult, swing_n)
        price = float(day["Close"].iloc[-1])
        cands = []
        for ob in dobs:
            mid = (ob["low"] + ob["high"]) / 2
            cands.append((abs(mid / price - 1), {"label": f"D {ob['kind']} OB", "y0": ob["low"], "y1": ob["high"]}))
        for x in dliq:
            if not x["swept"]:
                tag = "BSL" if x["side"] == "Buy-side" else "SSL"
                cands.append((abs(x["level"] / price - 1), {"label": f"D {tag}", "y0": x["level"], "y1": None}))
        extra = [c for dist, c in sorted(cands, key=lambda t: t[0]) if dist <= 0.08][:3]

    fig = make_chart(day, obs, liq, f"{sel.replace('.NS', '')} | {session_date:%d %b %Y} ({interval})",
                     show_history=True, label_current_only=True, extra=extra, height=520)
    st.plotly_chart(fig)
    st.caption("Har zone apne banne ke samay se dikhta hai. Label sirf current setup par. "
               "Purple dashed = daily timeframe ke levels (D).")

    stats_pairs = [
        ("Last", f"{row['Last']:.2f}"), ("Change", f"{row['Chg_%']:+.2f}%"),
        ("Day high", f"{row['Day_High']:.2f}"), ("Day low", f"{row['Day_Low']:.2f}"),
        ("Strength", f"{row['Score']:.1f}"), ("Sector", str(row["Industry"])),
    ]
    for k in range(0, len(stats_pairs), 2):
        cc = st.columns(2)
        for c, (lab, val) in zip(cc, stats_pairs[k:k + 2]):
            c.metric(lab, val)


terminal = st.fragment(run_every=60 if auto_refresh else None)(render_terminal)

tab_term, tab_scan, tab_journal = st.tabs(["Terminal", "Daily Scanner", "Trading Journal"])

with tab_term:
    terminal()

with tab_scan:
    scan_board, scan_xray = run_scan(history, latest, lookahead, atr_mult, swing_n, prox)
    t_snap, t_ob, t_liq, t_xray = st.tabs(["Snapshot", "Order Block Chart", "Liquidity Board", "Market X-Ray"])

    with t_snap:
        st.dataframe(latest, hide_index=True)
        c1, c2 = st.columns(2)
        c1.download_button("Latest CSV", latest.to_csv(index=False), "nifty200_latest.csv", "text/csv")
        c2.download_button("History CSV", history.to_csv(index=False), "nifty200_history.csv", "text/csv")
        if failed:
            st.caption(f"Data nahi mila: {', '.join(failed)}")

    with t_ob:
        st.markdown(
            "**Hari patti** = bullish order block, **laal patti** = bearish order block. "
            "**BSL/SSL** = buy-side/sell-side liquidity (abhi tak na todi gayi swing high/low), "
            "**EQH/EQL** = equal highs/lows."
        )
        tk = st.selectbox("Stock chuno", sorted(latest["Ticker"].tolist()), key="ob_ticker")
        show_tested = st.checkbox("Tested (dobara touch hue) zones bhi dikhao", value=True)
        df = clean(history[history["Ticker"] == tk])
        obs, liq = analyze(df, lookahead, atr_mult, swing_n)
        st.plotly_chart(make_chart(df, obs, liq, f"{tk}: Order Blocks & Liquidity",
                                   show_tested=show_tested, daily=True))
        if obs:
            st.dataframe(pd.DataFrame(obs)[["kind", "date", "low", "high", "tested"]], hide_index=True)
        else:
            st.info("Abhi koi valid order block nahi mila. Sidebar se strength kam karke dekho.")

    with t_liq:
        st.markdown("Har stock ke sabse paas ke unswept liquidity levels: upar buy-side, neeche sell-side.")
        only_sweep = st.checkbox("Sirf recent sweep wale", value=False)
        only_equal = st.checkbox("Sirf equal highs/lows wale", value=False)
        view = scan_board.copy()
        if only_sweep:
            view = view[view["Recent_Sweep"] != ""]
        if only_equal:
            view = view[view["Equal_Highs"] | view["Equal_Lows"]]
        sort_by = st.radio("Sort by", ["BuySide_Dist_%", "SellSide_Dist_%"], horizontal=True)
        st.dataframe(view.sort_values(sort_by), hide_index=True)

    with t_xray:
        st.markdown("NIFTY 200 mein se wo stocks jo kisi order block ke paas/andar hain ya jahan haal hi mein liquidity sweep hua.")
        bias = st.multiselect("Bias", ["Bullish", "Bearish", "Mixed"], default=["Bullish", "Bearish", "Mixed"])
        min_vol = st.slider("Minimum volume vs 20D avg (x)", 0.0, 3.0, 0.0, 0.1)
        view = scan_xray[(scan_xray["Setup"] != "") & scan_xray["Bias"].isin(bias)]
        view = view[view["Volume_vs_20D_Avg"].fillna(0) >= min_vol]
        st.caption(f"{len(view)} stocks mile")
        st.dataframe(view.sort_values("OB_Dist_%", na_position="last"), hide_index=True)

with tab_journal:
    st.markdown(
        "Trade log karo aur P&L calendar dekho. **Dhyan:** Streamlit Cloud pe data permanent save nahi hota, "
        "isliye neeche CSV download karke rakho aur baad mein wapas upload kar do."
    )
    if "journal" not in st.session_state:
        st.session_state["journal"] = pd.DataFrame(columns=JCOLS)
    today = pd.Timestamp.now(tz=IST).date()

    with st.form("trade_form", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        d_from = c1.date_input("From", value=today)
        d_to = c2.date_input("To", value=today)
        sym = c3.text_input("Symbol")
        c4, c5, c6, c7 = st.columns(4)
        side = c4.selectbox("Side", ["Buy", "Sell"])
        qty = c5.number_input("Qty", min_value=1, value=1, step=1)
        entry = c6.number_input("Entry", min_value=0.0, format="%.2f")
        exit_ = c7.number_input("Exit", min_value=0.0, format="%.2f")
        setup = st.selectbox("Setup", ["Bullish OB", "Bearish OB", "Liquidity sweep", "Other"])
        note = st.text_input("Note")
        submitted = st.form_submit_button("Trade add karo")
    if submitted:
        if not sym.strip():
            st.warning("Symbol daalo.")
        elif d_to < d_from:
            st.warning("'To' date 'From' se pehle nahi ho sakti.")
        else:
            new = pd.DataFrame([{
                "From": d_from, "To": d_to, "Symbol": sym.strip().upper(), "Side": side, "Qty": qty,
                "Entry": entry, "Exit": exit_, "Setup": setup, "Note": note,
                "PnL": round(trade_pnl(side, qty, entry, exit_), 2),
            }])
            old = st.session_state["journal"]
            st.session_state["journal"] = new if old.empty else pd.concat([old, new], ignore_index=True)

    j = st.session_state["journal"]
    if j.empty:
        st.info("Abhi koi trade nahi hai.")
    else:
        j = j.copy()
        j["PnL"] = pd.to_numeric(j["PnL"], errors="coerce")
        st.metric("Total P&L", f"{j['PnL'].sum():,.0f}")
        st.plotly_chart(pnl_heatmap(j))
        by_setup = j.groupby("Setup").agg(
            Trades=("PnL", "count"), Wins=("PnL", lambda s: int((s > 0).sum())), Total_PnL=("PnL", "sum"),
        ).reset_index()
        by_setup["Win_%"] = (by_setup["Wins"] / by_setup["Trades"] * 100).round(0)
        st.markdown("**Setup ke hisaab se result**")
        st.dataframe(by_setup, hide_index=True)
        st.dataframe(j, hide_index=True)
        b1, b2 = st.columns(2)
        b1.download_button("Journal CSV download", j.to_csv(index=False), "journal.csv", "text/csv")
        if b2.button("Last trade delete karo"):
            st.session_state["journal"] = st.session_state["journal"].iloc[:-1]
            st.rerun()

    up_file = st.file_uploader("Purani journal CSV restore karo", type="csv")
    if up_file is not None and st.button("Is file se restore karo"):
        rest = pd.read_csv(up_file)
        if set(JCOLS).issubset(rest.columns):
            st.session_state["journal"] = rest[JCOLS]
            st.rerun()
        else:
            st.error("CSV mein ye columns chahiye: " + ", ".join(JCOLS))
