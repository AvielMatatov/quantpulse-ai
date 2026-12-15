"""
QuantPulse AI — Modular Options Data Provider & Entry Screener
==============================================================
Supports:
  - MODE = "FREE"   (Finnhub live quote + yfinance option chain + pure-Python Black-Scholes Greeks)
  - MODE = "BROKER" (Auto-detected when TradeStation or Alpaca keys exist in env/Secrets)
"""

from __future__ import annotations

import math
import os
from datetime import datetime, timezone
from typing import Any

import requests
try:
    import yfinance as yf
except ImportError:
    yf = None


def get_provider_mode() -> tuple[str, str]:
    if os.getenv("TRADESTATION_CLIENT_ID") or os.getenv("TRADESTATION_API_KEY"):
        return "BROKER", "Live Broker API (TradeStation)"
    if os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY"):
        return "BROKER", "Live Broker API (Alpaca)"
    return "FREE", "Free Engine (Finnhub + Black-Scholes)"


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def black_scholes_greeks(
    spot: float,
    strike: float,
    years_to_exp: float,
    rate: float,
    sigma: float,
    option_type: str = "call",
) -> dict[str, float]:
    """Pure-Python Black-Scholes fair price + Delta, Gamma, daily Theta (zero scipy needed)."""
    S = max(float(spot), 0.01)
    K = max(float(strike), 0.01)
    T = max(float(years_to_exp), 1.0 / 365.0)
    r = float(rate)
    v = max(float(sigma), 0.05)

    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * v * v) * T) / (v * sqrt_T)
    d2 = d1 - v * sqrt_T

    pdf_d1 = _norm_pdf(d1)
    disc = math.exp(-r * T)
    gamma = pdf_d1 / (S * v * sqrt_T)

    if option_type.lower() == "call":
        fair = S * _norm_cdf(d1) - K * disc * _norm_cdf(d2)
        delta = _norm_cdf(d1)
        theta_annual = -(S * pdf_d1 * v) / (2.0 * sqrt_T) - r * K * disc * _norm_cdf(d2)
    else:
        fair = K * disc * _norm_cdf(-d2) - S * _norm_cdf(-d1)
        delta = _norm_cdf(d1) - 1.0
        theta_annual = -(S * pdf_d1 * v) / (2.0 * sqrt_T) + r * K * disc * _norm_cdf(-d2)

    return {
        "fair_price": round(max(fair, 0.01), 2),
        "delta": round(delta, 3),
        "gamma": round(gamma, 4),
        "theta": round(theta_annual / 365.0, 3),
    }


def fetch_live_quote_finnhub(symbol: str, api_key: str) -> dict[str, Any] | None:
    if not api_key:
        return None
    try:
        resp = requests.get(
            "https://finnhub.io/api/v1/quote",
            params={"symbol": symbol, "token": api_key},
            timeout=8,
        )
        resp.raise_for_status()
        q = resp.json()
        if isinstance(q, dict) and float(q.get("c") or 0) > 0:
            return {
                "price": round(float(q["c"]), 2),
                "change_pct": round(float(q.get("dp") or 0.0), 2),
                "high": round(float(q.get("h") or q["c"]), 2),
                "low": round(float(q.get("l") or q["c"]), 2),
            }
    except Exception:
        pass
    return None


def screen_options_entry(
    symbol: str,
    price: float,
    tech: dict[str, Any],
    hourly_ctx: dict[str, Any],
    options: dict[str, Any],
    forecast_category: str,
    finnhub_key: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Evaluate real-time entry quality (1-10), optimal strike (Delta ~0.25-0.40),
    recommended Limit price, and Greeks for weekly options / Spreads.
    """
    live_q = None if dry_run else fetch_live_quote_finnhub(symbol, finnhub_key)
    spot = live_q["price"] if live_q else float(price)

    vwap = float(tech.get("vwap") or spot)
    vol_ratio = float(tech.get("volume_ratio_20") or 1.0)
    rsi = float(tech.get("rsi_14") or 50.0)
    sup = float(tech.get("support_20bar") or spot * 0.97)
    res = float(tech.get("resistance_20bar") or spot * 1.03)

    is_bearish = "ירידה" in forecast_category
    opt_type = "put" if is_bearish else "call"
    direction_label = "Bear Call / Put" if is_bearish else "Bull Put / Call"

    # Choose nearest weekly expiration (prefer 2-7 days out)
    weekly = options.get("weekly_expirations") or []
    chosen_exp = options.get("expiration") or "קרובה"
    days_out = 4
    iv_pct = float(options.get("iv_num") or 35.0)
    for wk in weekly:
        d = int(wk.get("days", 0) or 0)
        if 1 <= d <= 7:
            chosen_exp = wk.get("expiration") or chosen_exp
            days_out = d
            iv_pct = float(wk.get("iv") or iv_pct)
            break
    sigma = max(iv_pct / 100.0, 0.15)
    years_to_exp = max(days_out, 1) / 365.0

    # Try fetching real strike bid/ask from yfinance chain when not dry_run
    best_strike = round(spot * (0.97 if is_bearish else 1.03), 1)
    mkt_bid = None
    mkt_ask = None
    if not dry_run and yf is not None and chosen_exp and "-" in str(chosen_exp):
        try:
            chain = yf.Ticker(symbol).option_chain(str(chosen_exp))
            df = chain.puts if opt_type == "put" else chain.calls
            if df is not None and not df.empty:
                best_diff = 999.0
                for _, row in df.iterrows():
                    k = float(row.get("strike") or 0)
                    if k <= 0:
                        continue
                    row_iv = float(row.get("impliedVolatility") or sigma)
                    g = black_scholes_greeks(spot, k, years_to_exp, 0.042, max(row_iv, 0.10), opt_type)
                    abs_d = abs(g["delta"])
                    diff = abs(abs_d - 0.33)
                    if 0.22 <= abs_d <= 0.45 and diff < best_diff:
                        best_diff = diff
                        best_strike = round(k, 2)
                        mkt_bid = float(row.get("bid") or 0.0)
                        mkt_ask = float(row.get("ask") or 0.0)
                        sigma = max(row_iv, 0.10)
        except Exception:
            pass

    greeks = black_scholes_greeks(spot, best_strike, years_to_exp, 0.042, sigma, opt_type)
    fair_px = greeks["fair_price"]
    if mkt_bid and mkt_ask and mkt_ask > 0:
        mid_px = round((mkt_bid + mkt_ask) / 2.0, 2)
        limit_price = round((mid_px * 0.65) + (fair_px * 0.35), 2)
        spread_pct = round(((mkt_ask - mkt_bid) / max(mkt_ask, 0.01)) * 100.0, 1)
    else:
        limit_price = fair_px
        spread_pct = 4.0

    # Momentum & Volume Entry Check
    above_vwap = spot >= vwap
    vwap_aligned = (not is_bearish and above_vwap) or (is_bearish and not above_vwap)
    momentum_notes: list[str] = []
    score = 5
    if vwap_aligned:
        score += 2
        momentum_notes.append("מיושר עם VWAP")
    else:
        score -= 1
        momentum_notes.append("ממתין לחציית VWAP")

    if vol_ratio >= 1.3:
        score += 2
        momentum_notes.append(f"קפיצת נפח {vol_ratio:.1f}x")
    elif vol_ratio < 0.7:
        score -= 1
        momentum_notes.append("נפח חלש")

    if (not is_bearish and 40 <= rsi <= 65) or (is_bearish and 35 <= rsi <= 60):
        score += 1
        momentum_notes.append(f"RSI מאוזן ({rsi:.0f})")
    elif (not is_bearish and rsi > 72) or (is_bearish and rsi < 28):
        score -= 1
        momentum_notes.append(f"RSI קיצוני ({rsi:.0f})")

    if spread_pct > 12.0:
        score -= 1
        momentum_notes.append("מרווח Bid-Ask רחב")

    score = max(1, min(10, score))
    if score >= 8:
        signal = "כניסה מומלצת"
    elif score >= 6:
        signal = "כניסה סלקטיבית"
    else:
        signal = "המתן לתזמון"

    return {
        "symbol": symbol,
        "spot": round(spot, 2),
        "direction": direction_label,
        "option_type": opt_type.upper(),
        "expiration": chosen_exp,
        "days_out": days_out,
        "strike": best_strike,
        "limit_price": limit_price,
        "fair_price": fair_px,
        "spread_pct": spread_pct,
        "delta": greeks["delta"],
        "gamma": greeks["gamma"],
        "theta": greeks["theta"],
        "vwap": round(vwap, 2),
        "vol_ratio": vol_ratio,
        "entry_score": score,
        "signal": signal,
        "momentum_note": " · ".join(momentum_notes),
        "ai_summary_he": f"{signal}: סטרייק ${best_strike} לפקיעת {chosen_exp} במחיר Limit סביב ${limit_price:.2f}.",
        "ai_exit_plan_he": f"יעד מימוש 50%-60% מהרווח; יציאה אם המחיר שובר {'מעל $' + str(res) if is_bearish else 'מתחת ל-$' + str(sup)}.",
    }
