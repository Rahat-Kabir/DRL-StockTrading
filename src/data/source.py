"""
Data fetching from yfinance or Tiingo.

Usage (from train.py)::

    ds = DataSource(cfg)
    df = ds.data  # raw DataFrame with columns like adjclose_GOOG, adjopen_GOOG, ...
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("deeprl_trade.data")


class DataSource:
    """Fetch and cache OHLCV + technical indicator data for given tickers."""

    def __init__(self, cfg: dict) -> None:
        data_cfg = cfg["data"]
        self.tickers: list[str] = data_cfg["tickers"]
        self.source: str = data_cfg.get("source", "yfinance")
        self.start_date = data_cfg["start_date"]
        self.end_date = data_cfg["end_date"]
        self.data_path = Path(data_cfg.get("data_path", "./data"))
        self.data_path.mkdir(parents=True, exist_ok=True)

        self.data = pd.DataFrame()
        for ticker in self.tickers:
            ticker_df = self._load_ticker(ticker)
            self.data = pd.concat([self.data, ticker_df], axis=1)

    # ------------------------------------------------------------------

    def _load_ticker(self, ticker: str) -> pd.DataFrame:
        """Load data for a single ticker, using cache CSV if available."""
        start_str = self.start_date.strftime("%Y%m%d")
        end_str = self.end_date.strftime("%Y%m%d")
        csv_path = self.data_path / f"{ticker}_from_{start_str}_to_{end_str}.csv"

        if csv_path.exists():
            log.info("Loading cached data for %s from %s", ticker, csv_path)
            df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
            return df

        log.info("Fetching %s data for %s (%s -> %s)", self.source, ticker,
                 self.start_date, self.end_date)

        if self.source == "yfinance":
            df = self._fetch_yfinance(ticker)
        elif self.source == "tiingo":
            df = self._fetch_tiingo(ticker)
        else:
            raise ValueError(f"Unknown data source: {self.source!r}")

        # Add technical indicators
        df = self._add_indicators(df, ticker)

        # Save cache
        df.to_csv(csv_path)
        log.info("Cached data for %s -> %s", ticker, csv_path)
        return df

    # ------------------------------------------------------------------
    # Fetchers
    # ------------------------------------------------------------------

    def _fetch_yfinance(self, ticker: str) -> pd.DataFrame:
        import yfinance as yf

        raw = yf.download(
            ticker,
            start=self.start_date,
            end=self.end_date,
            auto_adjust=False,
            progress=False,
        )
        if raw.empty:
            raise RuntimeError(f"yfinance returned no data for {ticker}")

        # Flatten MultiIndex columns if present (yfinance >= 0.2.28)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        df = pd.DataFrame(index=raw.index)
        df[f"adjclose_{ticker}"] = raw["Adj Close"]
        df[f"adjopen_{ticker}"] = raw["Open"] * (raw["Adj Close"] / raw["Close"])
        df[f"adjvolume_{ticker}"] = raw["Volume"]
        return df

    def _fetch_tiingo(self, ticker: str) -> pd.DataFrame:
        import pandas_datareader as pdr

        api_key = os.environ.get("TIINGO_API_KEY", "")
        raw = pdr.get_data_tiingo(
            ticker,
            start=self.start_date,
            end=self.end_date,
            api_key=api_key,
        ).dropna()

        raw.columns = [c.lower() for c in raw.columns]

        df = pd.DataFrame(index=raw.index)
        df[f"adjclose_{ticker}"] = raw["adjclose"]
        df[f"adjopen_{ticker}"] = raw["adjopen"]
        df[f"adjvolume_{ticker}"] = raw["adjvolume"]
        return df

    # ------------------------------------------------------------------
    # Technical indicators (pure pandas/numpy — no TA-Lib dependency)
    # ------------------------------------------------------------------

    @staticmethod
    def _add_indicators(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        close = df[f"adjclose_{ticker}"]

        # Momentum returns
        df[f"ret_5_{ticker}"] = close.pct_change(5)
        df[f"ret_10_{ticker}"] = close.pct_change(10)
        df[f"ret_21_{ticker}"] = close.pct_change(21)

        # Stochastic RSI (14-period)
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / (loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        stoch_rsi = (rsi - rsi.rolling(14).min()) / (
            rsi.rolling(14).max() - rsi.rolling(14).min() + 1e-10
        )
        df[f"rsi_{ticker}"] = stoch_rsi

        # MACD signal line
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd_line = ema12 - ema26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        df[f"macd_{ticker}"] = signal_line

        # ATR (14-period) — approximate using close-to-close since we may
        # not have separate high/low columns from yfinance adjusted data
        high = df.get(f"adjhigh_{ticker}", close)
        low = df.get(f"adjlow_{ticker}", close)
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ], axis=1).max(axis=1)
        df[f"atr_{ticker}"] = tr.rolling(14).mean()

        # Drop rows with NaN from indicator warm-up
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        return df
