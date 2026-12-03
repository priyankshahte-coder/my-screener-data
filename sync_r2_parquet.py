#!/usr/bin/env python3
"""
My Screener — 15-Year US & India OHLCV Parquet Builder & Incremental R2 Sync
- First run (or --full): Downloads 16 years of daily OHLCV for NYSE/NASDAQ/AMEX
  and NSE/BSE common stocks and uploads compact float32 zstd Parquet files to
  Cloudflare R2 (us_15y.parquet, us_meta.parquet, india_15y.parquet, india_meta.parquet).
- Daily scheduled runs: Fetches only the last 10 trading days, merges onto the
  existing Parquet from R2, prunes bars older than 16 years, and re-uploads (~90s).
"""

import argparse
import io
import os
import time
from datetime import datetime, timezone

import boto3
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from botocore.config import Config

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
        if mcap >= 200_000_000_000:
            return "Largecap"
        if mcap >= 50_000_000_000:
            return "Midcap"
        return "Smallcap"
    if mcap >= 10_000_000_000:
        return "Largecap"
    if mcap >= 2_000_000_000:
        return "Midcap"
    return "Smallcap"


def get_r2_client():
    acct = os.environ["R2_ACCOUNT_ID"].strip()
    return boto3.client(
        "s3",
        endpoint_url=f"https://{acct}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"].strip(),
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"].strip(),
        region_name="auto",
        config=Config(signature_version="s3v4"),
    )


def fetch_stock_metadata(market: str) -> pd.DataFrame:
    if market == "india":
        url = "https://scanner.tradingview.com/india/scan"
        exchanges = ["NSE", "BSE"]
        min_close = 5.0
        min_mcap = 1_000_000_000
    else:
        url = "https://scanner.tradingview.com/america/scan"
        exchanges = ["NYSE", "NASDAQ", "AMEX"]
        min_close = 1.0
        min_mcap = 50_000_000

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
            clean_sym = sym.replace("_", "-")
            yf_sym = f"{clean_sym}.NS" if exch == "NSE" else f"{clean_sym}.BO"
            mcap_display = round(float(mcap) / 1e7, 2)
        else:
            yf_sym = sym.replace(".", "-") if ("." in sym or "/" in sym) else sym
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
        df = df.sort_values(["_exch_prio", "marketcap"], ascending=[True, False])
    df = df.drop_duplicates(subset=["symbol"], keep="first").drop(columns=["_exch_prio"])
    print(f"[{market.upper()}] Metadata loaded: {len(df)} common stocks.")
    return df


def download_ohlcv_long(meta_df: pd.DataFrame, period: str, batch_size: int = 120) -> pd.DataFrame:
    yf_to_sym = dict(zip(meta_df["yf_symbol"], meta_df["symbol"]))
    yf_syms = meta_df["yf_symbol"].tolist()
    frames = []
    total = len(yf_syms)

    for start in range(0, total, batch_size):
        batch = yf_syms[start : start + batch_size]
        print(f"  [{period}] Batch {start + 1}..{min(start + batch_size, total)} of {total}...")
        try:
            raw = yf.download(
                tickers=batch,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
                group_by="ticker",
            )
            if raw.empty:
                continue

            if len(batch) == 1 and not isinstance(raw.columns, pd.MultiIndex):
                sub = raw[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).copy()
                sub["symbol"] = yf_to_sym[batch[0]]
                sub["date"] = pd.to_datetime(sub.index).tz_localize(None)
                frames.append(sub.reset_index(drop=True))
            else:
                lvl0 = set(raw.columns.get_level_values(0))
                for yfs in batch:
                    if yfs not in lvl0:
                        continue
                    sub = raw[yfs]
                    if not {"Open", "High", "Low", "Close", "Volume"}.issubset(sub.columns):
                        continue
                    sub = sub[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).copy()
                    if sub.empty:
                        continue
                    sub["symbol"] = yf_to_sym[yfs]
                    sub["date"] = pd.to_datetime(sub.index).tz_localize(None)
                    frames.append(sub.reset_index(drop=True))
        except Exception as exc:
            print(f"  Batch {start} warning: {exc}")
        time.sleep(0.5)

    if not frames:
        return pd.DataFrame(columns=["date", "symbol", "open", "high", "low", "close", "volume"])

    out = pd.concat(frames, ignore_index=True)
    out.rename(
        columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"},
        inplace=True,
    )
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None)
    return out[["date", "symbol", "open", "high", "low", "close", "volume"]]


def upload_parquet_r2(s3, bucket: str, key: str, df: pd.DataFrame):
    buf = io.BytesIO()
    df.to_parquet(buf, engine="pyarrow", compression="zstd", index=False)
    size_mb = buf.tell() / (1024 * 1024)
    buf.seek(0)
    s3.put_object(Bucket=bucket, Key=key, Body=buf.getvalue(), ContentType="application/octet-stream")
    print(f"Uploaded s3://{bucket}/{key} ({size_mb:.2f} MB, {len(df):,} rows)")


def sync_market(market: str, full_rebuild: bool = False):
    bucket = os.environ.get("R2_BUCKET_NAME", "my-screener-data").strip()
    s3 = get_r2_client()

    ohlcv_key = "us_15y.parquet" if market == "america" else "india_15y.parquet"
    meta_key = "us_meta.parquet" if market == "america" else "india_meta.parquet"

    meta_df = fetch_stock_metadata(market)
    if meta_df.empty:
        print(f"[{market.upper()}] No stocks returned, aborting.")
        return

    existing_df = None
    if not full_rebuild:
        try:
            obj = s3.get_object(Bucket=bucket, Key=ohlcv_key)
            existing_df = pd.read_parquet(io.BytesIO(obj["Body"].read()))
            print(f"[{market.upper()}] Loaded existing {ohlcv_key} from R2 ({len(existing_df):,} rows). Running fast incremental update...")
        except Exception:
            print(f"[{market.upper()}] No existing {ohlcv_key} in R2. Running full 16-year bootstrap...")

    if existing_df is None:
        final_df = download_ohlcv_long(meta_df, period="16y", batch_size=80)
    else:
        recent_df = download_ohlcv_long(meta_df, period="10d", batch_size=200)
        final_df = pd.concat([existing_df, recent_df], ignore_index=True)
        final_df.drop_duplicates(subset=["date", "symbol"], keep="last", inplace=True)
        cutoff = pd.Timestamp.utcnow().tz_localize(None) - pd.DateOffset(years=16)
        final_df = final_df[final_df["date"] >= cutoff]

    final_df.sort_values(["symbol", "date"], inplace=True)
    final_df.reset_index(drop=True, inplace=True)

    upload_parquet_r2(s3, bucket, ohlcv_key, final_df)
    upload_parquet_r2(s3, bucket, meta_key, meta_df)
    print(f"[{market.upper()}] Sync finished at {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("markets", nargs="*", default=["america", "india"])
    parser.add_argument("--full", action="store_true", help="Force full 16-year rebuild instead of incremental update")
    args = parser.parse_args()

    for m in args.markets:
        if m in ("america", "india"):
            sync_market(m, full_rebuild=args.full)


if __name__ == "__main__":
    main()
