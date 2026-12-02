#!/usr/bin/env python3
"""
My Screener — Automated US Stock 14-Period Wilder's RSI History Generator
Fetches all common stocks on NYSE, NASDAQ, and AMEX, downloads 15 months of
historical daily OHLCV prices via yfinance, calculates exact Wilder's 14-RSI
(matching TradingView ta.rsi(close, 14)) on Daily and Weekly (W-FRI) timeframes,
and outputs history.json for the last 9 months across all 6 RSI scans.
"""

import io
import json
import math
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
import yfinance as yf


SECTOR_MAP = {
    "Technology Services": "Technology",
    "Electronic Technology": "Technology",
    "Finance": "Financials",
    "Health Technology": "Healthcare",
    "Health Services": "Healthcare",
    "Retail Trade": "Consumer Discretionary",
    "Consumer Services": "Consumer Discretionary",
    "Consumer Durables": "Consumer Discretionary",
    "Consumer Non-Durables": "Consumer Staples",
    "Producer Manufacturing": "Industrials",
    "Industrial Services": "Industrials",
    "Transportation": "Industrials",
    "Commercial Services": "Industrials",
    "Distribution Services": "Industrials",
    "Energy Minerals": "Energy",
    "Non-Energy Minerals": "Materials",
    "Process Industries": "Materials",
    "Utilities": "Utilities",
    "Communications": "Communication Services",
    "Real Estate": "Real Estate",
}


def normalize_sector(raw_sector: str) -> str:
    if not raw_sector:
        return "Other"
    return SECTOR_MAP.get(raw_sector, raw_sector)


def classify_market_cap(mcap: float) -> str:
    if mcap >= 10_000_000_000:
        return "Largecap"
    elif mcap >= 2_000_000_000:
        return "Midcap"
    return "Smallcap"


def fetch_us_stock_metadata() -> pd.DataFrame:
    """
    Pulls all common stocks on NYSE, NASDAQ, and AMEX with official name,
    exchange, sector, and market cap in a single fast request.
    """
    url = "https://scanner.tradingview.com/america/scan"
    payload = {
        "filter": [
            {"left": "exchange", "operation": "in_range", "right": ["NYSE", "NASDAQ", "AMEX"]},
            {"left": "type", "operation": "equal", "right": "stock"},
            {"left": "typespecs", "operation": "has_none_of", "right": ["preferred", "warrant", "right", "unit"]},
            {"left": "close", "operation": "greater", "right": 1.0},
            {"left": "market_cap_basic", "operation": "greater", "right": 50000000},
        ],
        "options": {"lang": "en"},
        "markets": ["america"],
        "symbols": {"query": {"types": []}, "tickers": []},
        "columns": ["name", "description", "exchange", "market_cap_basic", "sector"],
        "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"},
        "range": [0, 8000],
    }
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0",
        "Origin": "https://www.tradingview.com",
        "Referer": "https://www.tradingview.com/",
    }
    resp = requests.post(url, json=payload, headers=headers, timeout=30)
    resp.raise_for_status()
    rows = []
    for item in resp.json().get("data", []):
        d = item.get("d", [])
        if len(d) < 5:
            continue
        sym, desc, exch, mcap, sec = d[0], d[1], d[2], d[3], d[4]
        if not sym or "." in sym or "/" in sym:
            # Convert BRK.B -> BRK-B for Yahoo Finance compatibility
            yf_sym = sym.replace(".", "-") if sym else ""
        else:
            yf_sym = sym
        if not yf_sym or mcap is None:
            continue
        rows.append({
            "symbol": sym,
            "yf_symbol": yf_sym,
            "name": desc or sym,
            "exchange": exch,
            "marketcap": float(mcap),
            "marketcapname": classify_market_cap(float(mcap)),
            "sector": normalize_sector(sec),
        })
    df = pd.DataFrame(rows).drop_duplicates(subset=["symbol"])
    print(f"Loaded {len(df)} US common stocks across NYSE, NASDAQ, AMEX.")
    return df


def compute_wilders_rsi_matrix(close_matrix: np.ndarray, period: int = 14) -> np.ndarray:
    """
    Exact Wilder's RSI matching TradingView ta.rsi(close, 14):
    - Initializes average gain/loss with the simple moving average of the first `period` changes.
    - Updates exponentially with alpha = 1 / period.
    close_matrix shape: (num_bars, num_tickers)
    Returns rsi_matrix of same shape with NaN where insufficient history exists.
    """
    n_bars, n_tickers = close_matrix.shape
    rsi = np.full((n_bars, n_tickers), np.nan, dtype=np.float64)
    if n_bars <= period:
        return rsi

    deltas = np.diff(close_matrix, axis=0)  # shape: (n_bars - 1, n_tickers)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    # Track valid non-NaN streaks per ticker
    valid = ~np.isnan(deltas)
    gains = np.where(valid, gains, 0.0)
    losses = np.where(valid, losses, 0.0)

    avg_gain = np.full(n_tickers, np.nan, dtype=np.float64)
    avg_loss = np.full(n_tickers, np.nan, dtype=np.float64)
    streak = np.zeros(n_tickers, dtype=np.int32)
    sum_gain = np.zeros(n_tickers, dtype=np.float64)
    sum_loss = np.zeros(n_tickers, dtype=np.float64)

    for i in range(n_bars - 1):
        v = valid[i]
        # Reset streak if NaN encountered before initialization
        not_init = np.isnan(avg_gain)
        reset_mask = (~v) & not_init
        streak[reset_mask] = 0
        sum_gain[reset_mask] = 0.0
        sum_loss[reset_mask] = 0.0

        inc_mask = v & not_init
        streak[inc_mask] += 1
        sum_gain[inc_mask] += gains[i, inc_mask]
        sum_loss[inc_mask] += losses[i, inc_mask]

        # Initialize on bar == period
        init_now = (streak == period) & not_init
        if np.any(init_now):
            avg_gain[init_now] = sum_gain[init_now] / period
            avg_loss[init_now] = sum_loss[init_now] / period

        # Update already initialized tickers (for bars after initialization)
        upd_mask = v & (~not_init) & (~init_now)
        if np.any(upd_mask):
            avg_gain[upd_mask] = (avg_gain[upd_mask] * (period - 1) + gains[i, upd_mask]) / period
            avg_loss[upd_mask] = (avg_loss[upd_mask] * (period - 1) + losses[i, upd_mask]) / period

        ready = ~np.isnan(avg_gain)
        if np.any(ready):
            ag = avg_gain[ready]
            al = avg_loss[ready]
            with np.errstate(divide="ignore", invalid="ignore"):
                rs = np.where(al == 0, np.inf, ag / al)
                val = np.where(al == 0, 100.0, 100.0 - (100.0 / (1.0 + rs)))
            rsi[i + 1, ready] = val

    return rsi


def download_all_closes(yf_symbols: list[str], batch_size: int = 250) -> pd.DataFrame:
    """Downloads 15 months of daily Close prices in batches via yfinance."""
    all_chunks = []
    total = len(yf_symbols)
    for start in range(0, total, batch_size):
        batch = yf_symbols[start : start + batch_size]
        print(f"Downloading batch {start + 1}..{min(start + batch_size, total)} of {total}...")
        try:
            raw = yf.download(
                tickers=batch,
                period="15mo",
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            if raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                closes = raw["Close"]
            else:
                closes = raw[["Close"]].rename(columns={"Close": batch[0]})
            all_chunks.append(closes)
        except Exception as exc:
            print(f"Batch {start} warning: {exc}")
        time.sleep(0.6)

    if not all_chunks:
        raise RuntimeError("No historical price data downloaded from Yahoo Finance.")

    combined = pd.concat(all_chunks, axis=1)
    combined = combined.loc[:, ~combined.columns.duplicated()]
    combined.index = pd.to_datetime(combined.index).tz_localize(None)
    combined = combined.sort_index()
    return combined


def extract_scan_events(
    dates: pd.DatetimeIndex,
    tickers: list[str],
    close_mat: np.ndarray,
    rsi_mat: np.ndarray,
    meta_lookup: dict,
    cutoff_date: pd.Timestamp,
    prefix: str,
) -> dict:
    """Evaluates the 3 RSI conditions across all historical bars >= cutoff_date."""
    scans = {
        f"{prefix}_35_55": [],
        f"{prefix}_gt_55": [],
        f"{prefix}_lt_35": [],
    }

    n_bars, n_tickers = rsi_mat.shape
    for b in range(1, n_bars):
        dt = dates[b]
        if dt < cutoff_date:
            continue
        date_str = dt.strftime("%d-%m-%Y")
        iso_str = dt.strftime("%Y-%m-%d")

        curr = rsi_mat[b]
        prev = rsi_mat[b - 1]
        px = close_mat[b]

        valid = (~np.isnan(curr)) & (~np.isnan(prev)) & (~np.isnan(px))

        # 1. Crossed above 35 & < 55
        m_35_55 = valid & (prev <= 35.0) & (curr > 35.0) & (curr < 55.0)
        # 2. Crossed above 55
        m_gt_55 = valid & (prev <= 55.0) & (curr > 55.0)
        # 3. Less than 35
        m_lt_35 = valid & (curr < 35.0)

        for scan_key, mask in [
            (f"{prefix}_35_55", m_35_55),
            (f"{prefix}_gt_55", m_gt_55),
            (f"{prefix}_lt_35", m_lt_35),
        ]:
            idxs = np.where(mask)[0]
            for idx in idxs:
                yf_sym = tickers[idx]
                meta = meta_lookup.get(yf_sym)
                if not meta:
                    continue
                scans[scan_key].append({
                    "date": date_str,
                    "iso": iso_str,
                    "symbol": meta["symbol"],
                    "name": meta["name"],
                    "exchange": meta["exchange"],
                    "marketcap": round(meta["marketcap"] / 1e9, 2),
                    "marketcapname": meta["marketcapname"],
                    "sector": meta["sector"],
                    "close": round(float(px[idx]), 2),
                    "rsi": round(float(curr[idx]), 2),
                    "prev_rsi": round(float(prev[idx]), 2),
                })
    return scans


def main():
    meta_df = fetch_us_stock_metadata()
    meta_lookup = {row["yf_symbol"]: row.to_dict() for _, row in meta_df.iterrows()}

    daily_closes = download_all_closes(meta_df["yf_symbol"].tolist(), batch_size=250)
    # Forward-fill tiny single-day exchange gaps up to 2 days, then align
    daily_closes = daily_closes.ffill(limit=2)

    tickers = list(daily_closes.columns)
    daily_mat = daily_closes.to_numpy(dtype=np.float64)
    daily_rsi = compute_wilders_rsi_matrix(daily_mat, period=14)

    # Weekly Friday close resample for exact weekly 14-RSI
    weekly_closes = daily_closes.resample("W-FRI").last().dropna(how="all")
    weekly_mat = weekly_closes.to_numpy(dtype=np.float64)
    weekly_rsi = compute_wilders_rsi_matrix(weekly_mat, period=14)

    # Keep last 9 months (~275 calendar days) of historical signals
    latest_dt = daily_closes.index[-1]
    cutoff_dt = latest_dt - pd.DateOffset(months=9)

    print(f"Computing historical signals from {cutoff_dt.strftime('%Y-%m-%d')} to {latest_dt.strftime('%Y-%m-%d')}...")
    daily_scans = extract_scan_events(
        daily_closes.index, tickers, daily_mat, daily_rsi, meta_lookup, cutoff_dt, "daily"
    )
    weekly_scans = extract_scan_events(
        weekly_closes.index, tickers, weekly_mat, weekly_rsi, meta_lookup, cutoff_dt, "weekly"
    )

    output = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "as_of": latest_dt.strftime("%d-%m-%Y"),
        "universe_count": len(tickers),
        "scans": {**daily_scans, **weekly_scans},
    }

    for k, v in output["scans"].items():
        print(f"  {k}: {len(v)} historical matches")

    with open("history.json", "w", encoding="utf-8") as f:
        json.dump(output, f, separators=(",", ":"))

    size_mb = len(json.dumps(output, separators=(",", ":"))) / (1024 * 1024)
    print(f"Saved history.json ({size_mb:.2f} MB) successfully.")


if __name__ == "__main__":
    main()
