"""
Autonomous US Stock & Options AI Agent — Phase 1 Starter (Adaptive Free Tier)
===========================================================================
Stack:
  - Market Data & Options: TradeStation API v3 (strictly MarketData-only OAuth scope)
  - News: Finnhub Free API (https://finnhub.io)
  - SEC Filings: SEC EDGAR via edgartools (https://edgartools.readthedocs.io)
  - Macro: FRED API (https://fred.stlouisfed.org/docs/api/fred/)
  - LLM Reasoning: DeepSeek V4.1 Flash / Gemini 2.5 Flash-Lite (event- & schedule-gated)

Adaptive Schedule Policy (Anti-Waste & High Precision):
  - Regular Hours (09:30-16:00 ET, Mon-Fri):
      Quant check every 5 min ($0 LLM) | LLM synthesis every 15 min or on critical trigger
  - Pre-Market (04:00-09:30 ET) & After-Hours (16:00-20:00 ET):
      Quant check every 15 min ($0 LLM) | LLM synthesis every 60 min or on >2% move / 8-K
  - Overnight & Weekends (20:00-04:00 ET, Sat-Sun):
      $0 price polling | Lightweight news/SEC 8-K check every 120 min

Security Note:
  This script ONLY requests `openid offline_access MarketData` scopes.
  It intentionally omits `Trade`, `OptionSpreads`, and `ReadAccount` so the
  agent cannot read balances, view positions, or place orders.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, asdict
from datetime import datetime, time as dt_time, timezone
from typing import Any, Literal
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests


ET_TZ = ZoneInfo("America/New_York")


# ---------------------------------------------------------------------------
# 0. Adaptive Market-Session Scheduler & Cooldown Guard
# ---------------------------------------------------------------------------

# Major US Equity Market Holidays (NYSE/NASDAQ closed)
US_MARKET_HOLIDAYS = {
    "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26",
    "2027-05-31", "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
}


@dataclass(frozen=True)
class SchedulePolicy:
    session_name: Literal["regular", "pre_market", "after_hours", "overnight_closed"]
    quant_interval_min: int
    llm_interval_min: int
    poll_prices: bool
    poll_options: bool
    run_llm: bool


def get_schedule_policy(now_utc: datetime | None = None) -> SchedulePolicy:
    """Return polling and LLM cadence. Strictly $0 / zero-analysis when US market is closed."""
    now_utc = now_utc or datetime.now(timezone.utc)
    now_et = now_utc.astimezone(ET_TZ)

    # Weekend (Saturday=5, Sunday=6) or US Market Holiday -> completely idle ($0 tokens)
    if now_et.weekday() >= 5 or now_et.strftime("%Y-%m-%d") in US_MARKET_HOLIDAYS:
        return SchedulePolicy(
            session_name="overnight_closed",
            quant_interval_min=30,
            llm_interval_min=0,
            poll_prices=False,
            poll_options=False,
            run_llm=False,
        )

    t = now_et.time()
    if dt_time(9, 30) <= t < dt_time(16, 0):
        return SchedulePolicy(
            session_name="regular",
            quant_interval_min=15,
            llm_interval_min=30,
            poll_prices=True,
            poll_options=True,
            run_llm=True,
        )
    if dt_time(7, 30) <= t < dt_time(9, 30):
        return SchedulePolicy(
            session_name="pre_market",
            quant_interval_min=15,
            llm_interval_min=30,
            poll_prices=True,
            poll_options=False,
            run_llm=True,
        )
    if dt_time(16, 0) <= t < dt_time(17, 0):
        return SchedulePolicy(
            session_name="after_hours",
            quant_interval_min=15,
            llm_interval_min=60,
            poll_prices=True,
            poll_options=False,
            run_llm=True,
        )
    # Weeknights 17:00-07:30 ET -> completely idle ($0 tokens)
    return SchedulePolicy(
        session_name="overnight_closed",
        quant_interval_min=15,
        llm_interval_min=0,
        poll_prices=False,
        poll_options=False,
        run_llm=False,
    )


class TriggerCooldownGuard:
    """Prevents burning LLM tokens repeatedly on the exact same signal/news."""

    def __init__(self, cooldown_seconds: int = 900) -> None:
        self.cooldown_seconds = cooldown_seconds
        self._last_fired: dict[str, float] = {}
        self._last_snapshot_hash: dict[str, str] = {}

    def should_call_llm(
        self,
        symbol: str,
        triggers: list[str],
        snapshot_signature: dict[str, Any],
        scheduled_due: bool,
    ) -> tuple[bool, str]:
        now = time.time()
        sig_hash = hashlib.sha256(
            json.dumps(snapshot_signature, sort_keys=True).encode()
        ).hexdigest()[:12]

        # 1. Critical trigger fired -> check cooldown per trigger key
        if triggers:
            key = f"{symbol}:{'+'.join(sorted(triggers))}"
            last_t = self._last_fired.get(key, 0.0)
            if now - last_t >= self.cooldown_seconds:
                self._last_fired[key] = now
                self._last_snapshot_hash[symbol] = sig_hash
                return True, f"critical_trigger:{','.join(triggers)}"

        # 2. Scheduled 15m/60m checkpoint -> skip if market state hasn't changed
        if scheduled_due:
            if self._last_snapshot_hash.get(symbol) != sig_hash:
                self._last_snapshot_hash[symbol] = sig_hash
                self._last_fired[f"{symbol}:scheduled"] = now
                return True, "scheduled_checkpoint_with_delta"
            return False, "skipped_unchanged_state"

        return False, "no_trigger_quant_only"


# ---------------------------------------------------------------------------
# 1. TradeStation MarketData-Only Client (No Trading / No Account Access)
# ---------------------------------------------------------------------------

class TradeStationMarketDataClient:
    AUTH_URL = "https://signin.tradestation.com/authorize"
    TOKEN_URL = "https://signin.tradestation.com/oauth/token"
    BASE_URL = "https://api.tradestation.com/v3"
    SCOPES = "openid offline_access MarketData"

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        redirect_uri: str = "http://localhost:8080",
        refresh_token: str | None = None,
    ) -> None:
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri
        self.refresh_token = refresh_token
        self.access_token: str | None = None
        self.expires_at: float = 0.0

    def get_authorization_url(self, state: str = "ts_marketdata_init") -> str:
        params = {
            "response_type": "code",
            "client_id": self.client_id,
            "audience": "https://api.tradestation.com",
            "redirect_uri": self.redirect_uri,
            "scope": self.SCOPES,
            "state": state,
        }
        return f"{self.AUTH_URL}?{urlencode(params)}"

    def exchange_code(self, auth_code: str) -> dict[str, Any]:
        resp = requests.post(
            self.TOKEN_URL,
            data={
                "grant_type": "authorization_code",
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "code": auth_code,
                "redirect_uri": self.redirect_uri,
            },
            timeout=15,
        )
        resp.raise_for_status()
        payload = resp.json()
        self._store_tokens(payload)
        return payload

    def _refresh_access_token(self) -> None:
        if not self.refresh_token:
            raise RuntimeError("Missing refresh_token. Run OAuth authorization first.")
        resp = requests.post(
            self.TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "refresh_token": self.refresh_token,
            },
            timeout=15,
        )
        resp.raise_for_status()
        self._store_tokens(resp.json())

    def _store_tokens(self, payload: dict[str, Any]) -> None:
        self.access_token = payload["access_token"]
        if "refresh_token" in payload:
            self.refresh_token = payload["refresh_token"]
        expires_in = int(payload.get("expires_in", 1200))
        self.expires_at = time.time() + expires_in - 60

    def _headers(self) -> dict[str, str]:
        if not self.access_token or time.time() >= self.expires_at:
            self._refresh_access_token()
        return {"Authorization": f"Bearer {self.access_token}"}

    def get_bars(
        self,
        symbol: str,
        interval: int = 5,
        unit: str = "Minute",
        barsback: int = 200,
        include_extended_hours: bool = True,
    ) -> pd.DataFrame:
        params: dict[str, Any] = {
            "interval": interval,
            "unit": unit,
            "barsback": barsback,
        }
        if unit == "Minute" and include_extended_hours:
            params["sessiontemplate"] = "USEQPreAndPost"

        url = f"{self.BASE_URL}/marketdata/barcharts/{symbol}"
        resp = requests.get(url, headers=self._headers(), params=params, timeout=20)
        resp.raise_for_status()
        bars = resp.json().get("Bars", [])
        if not bars:
            return pd.DataFrame()

        df = pd.DataFrame(bars)
        for col in ("Open", "High", "Low", "Close", "TotalVolume", "UpVolume", "DownVolume"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df["TimeStamp"] = pd.to_datetime(df["TimeStamp"], utc=True)
        return df.sort_values("TimeStamp").reset_index(drop=True)

    def get_quotes(self, symbols: list[str]) -> list[dict[str, Any]]:
        joined = ",".join(symbols)
        url = f"{self.BASE_URL}/marketdata/quotes/{joined}"
        resp = requests.get(url, headers=self._headers(), timeout=15)
        resp.raise_for_status()
        return resp.json().get("Quotes", [])

    def get_option_chain_snapshot(
        self,
        underlying: str,
        expiration: str | None = None,
        max_rows: int = 60,
    ) -> list[dict[str, Any]]:
        url = f"{self.BASE_URL}/marketdata/stream/options/chains/{underlying}"
        params: dict[str, Any] = {"enableGreeks": "true", "strikeRange": "All"}
        if expiration:
            params["expiration"] = expiration

        rows: list[dict[str, Any]] = []
        with requests.get(
            url, headers=self._headers(), params=params, stream=True, timeout=20
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                data = json.loads(line)
                if "Heartbeat" in data or "Error" in data:
                    continue
                rows.append(data)
                if len(rows) >= max_rows:
                    break
        return rows


# ---------------------------------------------------------------------------
# 2. Deterministic Quantitative & Trigger Engine (Runs at $0 LLM cost)
# ---------------------------------------------------------------------------

def compute_technical_snapshot(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty or len(df) < 50:
        return {"status": "insufficient_data", "triggers": []}

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["TotalVolume"]

    ema_20 = close.ewm(span=20, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_14 = 100 - (100 / (1 + rs))

    tr = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.rolling(14).mean()

    # MACD (12, 26, 9)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal

    # Intraday Session VWAP (current US Eastern trading day, fallback to all bars)
    typical_price = (high + low + close) / 3.0
    try:
        et_dates = pd.to_datetime(df["TimeStamp"], utc=True).dt.tz_convert("America/New_York").dt.date
        session_mask = et_dates == et_dates.iloc[-1]
        sess_vol = vol[session_mask]
        if sess_vol.sum() > 0:
            last_vwap = float((typical_price[session_mask] * sess_vol).sum() / sess_vol.sum())
        else:
            cum_vol = vol.cumsum().replace(0, np.nan)
            vwap_series = (typical_price * vol).cumsum() / cum_vol
            last_vwap = float(vwap_series.iloc[-1]) if pd.notna(vwap_series.iloc[-1]) else float(close.iloc[-1])
    except Exception:
        cum_vol = vol.cumsum().replace(0, np.nan)
        vwap_series = (typical_price * vol).cumsum() / cum_vol
        last_vwap = float(vwap_series.iloc[-1]) if pd.notna(vwap_series.iloc[-1]) else float(close.iloc[-1])

    avg_vol_20 = vol.iloc[-21:-1].mean()
    vol_ratio = float(vol.iloc[-1] / avg_vol_20) if avg_vol_20 > 0 else 1.0

    recent_high = float(high.iloc[-21:-1].max())
    recent_low = float(low.iloc[-21:-1].min())
    last_close = float(close.iloc[-1])

    triggers: list[str] = []
    if last_close > recent_high:
        triggers.append("breakout_above_resistance")
    if last_close < recent_low:
        triggers.append("breakdown_below_support")
    if vol_ratio >= 2.0:
        triggers.append("volume_spike_2x")
    last_rsi = float(rsi_14.iloc[-1])
    if last_rsi >= 70:
        triggers.append("rsi_overbought")
    elif last_rsi <= 30:
        triggers.append("rsi_oversold")

    return {
        "last_timestamp_utc": df["TimeStamp"].iloc[-1].isoformat(),
        "last_close": round(last_close, 4),
        "ema_20": round(float(ema_20.iloc[-1]), 4),
        "ema_50": round(float(ema_50.iloc[-1]), 4),
        "vwap": round(last_vwap, 4),
        "above_vwap": bool(last_close >= last_vwap),
        "macd_hist": round(float(macd_hist.iloc[-1]), 4),
        "rsi_14": round(last_rsi, 2),
        "atr_14": round(float(atr_14.iloc[-1]), 4),
        "volume_ratio_20": round(vol_ratio, 2),
        "support_20bar": round(recent_low, 4),
        "resistance_20bar": round(recent_high, 4),
        "triggers": triggers,
    }


# ---------------------------------------------------------------------------
# 3. Free News & Macro Fetchers (Finnhub + FRED)
# ---------------------------------------------------------------------------

def fetch_finnhub_news(symbol: str, api_key: str, limit: int = 5) -> list[dict[str, Any]]:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    resp = requests.get(
        "https://finnhub.io/api/v1/company-news",
        params={"symbol": symbol, "from": today, "to": today, "token": api_key},
        timeout=15,
    )
    resp.raise_for_status()
    items = resp.json()[:limit]
    return [
        {
            "headline": item.get("headline"),
            "source": item.get("source"),
            "url": item.get("url"),
            "published_utc": datetime.fromtimestamp(
                item["datetime"], tz=timezone.utc
            ).isoformat()
            if item.get("datetime")
            else None,
        }
        for item in items
    ]


def fetch_fred_series(series_id: str, api_key: str) -> dict[str, Any]:
    resp = requests.get(
        "https://api.stlouisfed.org/fred/series/observations",
        params={
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "sort_order": "desc",
            "limit": 5,
        },
        timeout=15,
    )
    resp.raise_for_status()
    for obs in resp.json().get("observations", []):
        if obs.get("value") not in (None, "."):
            return {
                "series_id": series_id,
                "date": obs["date"],
                "value": float(obs["value"]),
                "source_url": f"https://fred.stlouisfed.org/series/{series_id}",
            }
    return {"series_id": series_id, "error": "no_valid_observation"}


# ---------------------------------------------------------------------------
# 4. In-App Alert & Dashboard State Builder
# ---------------------------------------------------------------------------

def create_in_app_alert(
    symbol: str,
    alert_type: str,
    title_he: str,
    detail_he: str,
    severity: Literal["high", "medium", "info"] = "medium",
) -> dict[str, Any]:
    return {
        "id": f"{symbol}_{int(time.time() * 1000)}",
        "symbol": symbol,
        "type": alert_type,
        "severity": severity,
        "title": title_he,
        "detail": detail_he,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "read": False,
    }


if __name__ == "__main__":
    # Dry-run verification of Adaptive Scheduler + Cooldown Guard + Quant Engine
    policy_reg = get_schedule_policy(datetime(2026, 12, 3, 15, 0, tzinfo=timezone.utc))   # 10:00 ET
    policy_ah = get_schedule_policy(datetime(2026, 12, 3, 22, 0, tzinfo=timezone.utc))    # 17:00 ET
    policy_night = get_schedule_policy(datetime(2026, 12, 4, 3, 0, tzinfo=timezone.utc))  # 22:00 ET

    np.random.seed(42)
    dates = pd.date_range("2026-12-03 14:30", periods=100, freq="5min", tz="UTC")
    prices = 220 + np.cumsum(np.random.randn(100) * 0.4)
    sample_df = pd.DataFrame(
        {
            "TimeStamp": dates,
            "Open": prices - 0.1,
            "High": prices + 0.3,
            "Low": prices - 0.3,
            "Close": prices,
            "TotalVolume": np.random.randint(10_000, 50_000, size=100),
        }
    )
    snap = compute_technical_snapshot(sample_df)
    guard = TriggerCooldownGuard(cooldown_seconds=900)
    invoke_1, reason_1 = guard.should_call_llm("NVDA", snap["triggers"], snap, scheduled_due=True)
    invoke_2, reason_2 = guard.should_call_llm("NVDA", snap["triggers"], snap, scheduled_due=True)

    print("Adaptive Policies:", {
        "regular": asdict(policy_reg),
        "after_hours": asdict(policy_ah),
        "overnight": asdict(policy_night),
    })
    print("Quant Snapshot:", json.dumps(snap, indent=2))
    print("Cooldown Check 1:", invoke_1, reason_1)
    print("Cooldown Check 2 (same state):", invoke_2, reason_2)