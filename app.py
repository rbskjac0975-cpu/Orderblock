"""Streamlit app for NIFTY 200 daily data (uses nifty200_fetch.py helpers)."""

import pandas as pd
import streamlit as st
import yfinance as yf

from nifty200_fetch import field, get_symbols

st.set_page_config(page_title="NIFTY 200 Dashboard", layout="wide")
st.title("NIFTY 200 – Daily Data")


@st.cache_data(ttl=3600, show_spinner="Data fetch ho raha hai (1-2 min lag sakte hain)...")
def load_data():
    tickers = get_symbols()
    raw = yf.download(
        tickers=tickers,
        period="3mo",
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
    return latest, history, failed


if st.button("Refresh data"):
    st.cache_data.clear()

try:
    latest, history, failed = load_data()
except Exception as exc:
    st.error(f"Data load nahi hua: {exc}")
    st.stop()

st.subheader("Latest snapshot")
st.dataframe(latest, use_container_width=True, hide_index=True)

st.subheader("Price history")
ticker = st.selectbox("Stock chuno", latest["Ticker"].tolist())
st.line_chart(history[history["Ticker"] == ticker].set_index("Date")["Close"])

c1, c2 = st.columns(2)
c1.download_button("Latest CSV", latest.to_csv(index=False), "nifty200_latest.csv", "text/csv")
c2.download_button("History CSV", history.to_csv(index=False), "nifty200_history.csv", "text/csv")

if failed:
    st.caption(f"Data nahi mila: {', '.join(failed)}")
