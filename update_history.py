#!/usr/bin/env python3
"""
My Screener — Automated US & Indian Stock 14-Period Wilder's RSI History Generator
- US Market (NYSE, NASDAQ, AMEX) -> outputs history.json
- Indian Market (NSE & BSE) -> outputs history_india.json
Calculates exact Wilder's 14-RSI (matching TradingView ta.rsi(close, 14)) on
Daily and Weekly (W-FRI) timeframes across the last 9 months for all 6 scans.
"""

import json
import sys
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


def classify_market_cap(mcap: float, market: str) -> str:
    if market == "india":
        # INR thresholds: Largecap >= 20,000 Cr, Midcap 5,000 - 20,000 Cr, Smallcap < 5,000 Cr
        if mcap >= 200_000_000_000:
            return "Largecap"
        elif mcap >= 50_000_000_000:
            return "Midcap"
        return "Smallcap"
    else:
        # USD thresholds: Largecap >= $10B, Midcap $2B - $10B, Smallcap < $2B
        if mcap >= 10_000_000_000:
            return "Largecap"
        elif mcap >= 2_000_000_000:
            return "Midcap"
        return "Smallcap"


def fetch_stock_metadata(market: str) -> pd.DataFrame:
    """Pulls common stocks for either 'america' (US) or 'india' (NSE/BSE)."""
    if market == "india":
        url = "https://scanner.tradingview.com/india/scan"
        exchanges = ["NSE", "BSE"]
        min_close = 5.0
        min_mcap = 1_000_000_000  # Rs 100 Cr minimum for clean liquid universe
    else:
        url = "https://scanner.tradingview.com/america/scan"
        exchanges = ["NYSE", "NASDAQ", "AMEX"]
        min_close = 1.0
        min_mcap = 50_000_000  # $50M minimum

    payload = {
        "filter": [
            {"left": "exchange", "operation": "in_range", "right": exchanges},
            {"left": "type", "operation": "equal", "right": "stock"},
            {"left": "typespecs", "operation": "has_none_of", "right": ["preferred", "warrant", "right", "unit"]},
            {"left": "close", "operation": "greater", "right": min_close},
            {"left": "market_cap_basic", "operation": "greater", "right": min_mcap},
        ],
        "options": {"lang": "en"},
        "markets": [market],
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
        if not sym or mcap is None:
            continue

        if market == "india":
            # Map NSE -> SYMBOL.NS, BSE -> SYMBOL.BO for Yahoo Finance
            clean_sym = sym.replace("_", "-")
            yf_sym = f"{clean_sym}.NS" if exch == "NSE" else f"{clean_sym}.BO"
            # Market cap in INR Crores (1 Cr = 1e7)
            mcap_display = round(float(mcap) / 1e7, 2)
        else:
            yf_sym = sym.replace(".", "-") if ("." in sym or "/" in sym) else sym
            # Market cap in USD Billions (1 B = 1e9)
            mcap_display = round(float(mcap) / 1e9, 2)

        rows.append({
            "symbol": sym,
            "yf_symbol": yf_sym,
            "name": desc or sym,
            "exchange": exch,
            "marketcap": mcap_display,
            "marketcapname": classify_market_cap(float(mcap), market),
            "sector": normalize_sector(sec),
            "_exch_prio": 0 if exch == "NSE" else 1,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    if market == "india":
        # Prefer NSE listing when a company trades on both NSE and BSE to avoid duplicates
        df = df.sort_values(["_exch_prio", "marketcap"], ascending=[True, False])
        df = df.drop_duplicates(subset=["symbol"], keep="first")
    else:
        df = df.drop_duplicates(subset=["symbol"], keep="first")

    df = df.drop(columns=["_exch_prio"])
    print(f"[{market.upper()}] Loaded {len(df)} common stocks.")
    return df


def compute_wilders_rsi_matrix(close_matrix: np.ndarray, period: int = 14) -> np.ndarray:
    """Exact Wilder's RSI matching TradingView ta.rsi(close, 14)."""
    n_bars, n_tickers = close_matrix.shape
    rsi = np.full((n_bars, n_tickers), np.nan, dtype=np.float64)
    if n_bars <= period:
        return rsi

    deltas = np.diff(close_matrix, axis=0)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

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
        not_init = np.isnan(avg_gain)
        reset_mask = (~v) & not_init
        streak[reset_mask] = 0
        sum_gain[reset_mask] = 0.0
        sum_loss[reset_mask] = 0.0

        inc_mask = v & not_init
        streak[inc_mask] += 1
        sum_gain[inc_mask] += gains[i, inc_mask]
        sum_loss[inc_mask] += losses[i, inc_mask]

        init_now = (streak == period) & not_init
        if np.any(init_now):
            avg_gain[init_now] = sum_gain[init_now] / period
            avg_loss[init_now] = sum_loss[init_now] / period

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
        print(f"  Downloading batch {start + 1}..{min(start + batch_size, total)} of {total}...")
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
            print(f"  Batch {start} warning: {exc}")
        time.sleep(0.6)

    if not all_chunks:
        raise RuntimeError("No historical price data downloaded from Yahoo Finance.")

    combined = pd.concat(all_chunks, axis=1)
    combined = combined.loc[:, ~combined.columns.duplicated()]
    combined = combined.dropna(axis=1, how="all")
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
    scans = {
        f"{prefix}_35_55": [],
        f"{prefix}_gt_55": [],
        f"{prefix}_lt_35": [],
    }

    n_bars, _ = rsi_mat.shape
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

        m_35_55 = valid & (prev <= 35.0) & (curr > 35.0) & (curr < 55.0)
        m_gt_55 = valid & (prev <= 55.0) & (curr > 55.0)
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
                    "marketcap": meta["marketcap"],
                    "marketcapname": meta["marketcapname"],
                    "sector": meta["sector"],
                    "close": round(float(px[idx]), 2),
                    "rsi": round(float(curr[idx]), 2),
                    "prev_rsi": round(float(prev[idx]), 2),
                })
    return scans


def run_market(market: str, output_file: str):
    meta_df = fetch_stock_metadata(market)
    if meta_df.empty:
        print(f"[{market.upper()}] No stocks found, skipping.")
        return

    meta_lookup = {row["yf_symbol"]: row.to_dict() for _, row in meta_df.iterrows()}
    daily_closes = download_all_closes(meta_df["yf_symbol"].tolist(), batch_size=250)
    daily_closes = daily_closes.ffill(limit=2)

    tickers = list(daily_closes.columns)
    daily_mat = daily_closes.to_numpy(dtype=np.float64)
    daily_rsi = compute_wilders_rsi_matrix(daily_mat, period=14)

    weekly_closes = daily_closes.resample("W-FRI").last().dropna(how="all")
    weekly_mat = weekly_closes.to_numpy(dtype=np.float64)
    weekly_rsi = compute_wilders_rsi_matrix(weekly_mat, period=14)

    latest_dt = daily_closes.index[-1]
    cutoff_dt = latest_dt - pd.DateOffset(months=9)

    print(f"[{market.upper()}] Computing signals from {cutoff_dt.strftime('%Y-%m-%d')} to {latest_dt.strftime('%Y-%m-%d')}...")
    daily_scans = extract_scan_events(
        daily_closes.index, tickers, daily_mat, daily_rsi, meta_lookup, cutoff_dt, "daily"
    )
    weekly_scans = extract_scan_events(
        weekly_closes.index, tickers, weekly_mat, weekly_rsi, meta_lookup, cutoff_dt, "weekly"
    )

    output = {
        "market": market,
        "currency": "INR" if market == "india" else "USD",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "as_of": latest_dt.strftime("%d-%m-%Y"),
        "universe_count": len(tickers),
        "scans": {**daily_scans, **weekly_scans},
    }

    for k, v in output["scans"].items():
        print(f"  [{market.upper()}] {k}: {len(v)} historical matches")

    serialized = json.dumps(output, separators=(",", ":"))
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(serialized)

    print(f"[{market.upper()}] Saved {output_file} ({len(serialized) / (1024 * 1024):.2f} MB) successfully.")


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["america", "india"]
    if "america" in targets:
        run_market("america", "history.json")
    if "india" in targets:
        run_market("india", "history_india.json")


if __name__ == "__main__":
    main()
