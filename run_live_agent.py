"""
QuantPulse AI — Live Runner with Sticky Multi-Timeframe Trend & LAN Mobile Mode
=============================================================================
Features:
  - Sticky Trend Lock (Hysteresis + 15% anti-flip threshold + previous_forecast memory)
  - Multi-timeframe hierarchy: 1h + VWAP for EOD trend, 1D + Options + News for Expiration
  - Daily Gemini token usage counter (`token_usage.json`)
  - Optional `--lan` flag to open the dashboard on your phone over Wi-Fi / Tailscale
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import threading
import time
import webbrowser
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from options_provider import get_provider_mode, screen_options_entry
from tradestation_agent_starter import (
    TriggerCooldownGuard,
    compute_technical_snapshot,
    create_in_app_alert,
    fetch_fred_series,
    get_schedule_policy,
)

DEFAULT_WATCHLIST = ["NVDA", "AAPL", "TSLA", "MSFT", "AMD"]
WATCHLIST_FILE = Path("watchlist.json")
STATE_FILE = Path("dashboard_state.json")
TOKEN_USAGE_FILE = Path("token_usage.json")
FORECAST_HISTORY_FILE = Path("forecast_history.json")
AGENT_CACHE_FILE = Path("agent_cache.json")
PAPER_TRADES_FILE = Path("paper_trades.json")
DASHBOARD_HTML = Path("stock_agent_dashboard.html")

_STATE_LOCK = threading.Lock()
_GUARD = TriggerCooldownGuard(cooldown_seconds=900)


def load_today_token_usage() -> dict[str, Any]:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if TOKEN_USAGE_FILE.exists():
        try:
            data = json.loads(TOKEN_USAGE_FILE.read_text(encoding="utf-8"))
            if data.get("date") == today:
                return data
        except Exception:
            pass
    return {"date": today, "calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def record_token_usage(usage_meta: dict[str, Any]) -> dict[str, Any]:
    data = load_today_token_usage()
    in_tok = int(usage_meta.get("promptTokenCount", 0))
    out_tok = int(usage_meta.get("candidatesTokenCount", 0))
    tot_tok = int(usage_meta.get("totalTokenCount", in_tok + out_tok))
    data["calls"] += 1
    data["input_tokens"] += in_tok
    data["output_tokens"] += out_tok
    data["total_tokens"] += tot_tok
    TOKEN_USAGE_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data



def load_forecast_history() -> list[dict[str, Any]]:
    if FORECAST_HISTORY_FILE.exists():
        try:
            data = json.loads(FORECAST_HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return []


def save_forecast_history(rows: list[dict[str, Any]]) -> None:
    FORECAST_HISTORY_FILE.write_text(
        json.dumps(rows[-300:], ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _is_forecast_hit(category: str, ret_pct: float) -> bool:
    if category == "עלייה":
        return ret_pct > 0.3
    if category == "עלייה ודשדוש":
        return ret_pct >= -0.3
    if category == "דשדוש":
        return -1.2 <= ret_pct <= 1.2
    if category == "ירידה ודשדוש":
        return ret_pct <= 0.3
    if category == "ירידה":
        return ret_pct < -0.3
    return False


def evaluate_forecast_history(
    history: list[dict[str, Any]],
    current_prices: dict[str, float],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    now = datetime.now(timezone.utc)
    updated = False
    for row in history:
        if row.get("evaluated"):
            continue
        sym = row.get("symbol")
        if sym not in current_prices:
            continue
        eval_after = row.get("eval_after_utc")
        if not eval_after:
            continue
        try:
            due = datetime.fromisoformat(eval_after)
        except Exception:
            continue
        if now >= due:
            entry_px = float(row["entry_price"])
            cur_px = float(current_prices[sym])
            ret_pct = ((cur_px - entry_px) / entry_px) * 100 if entry_px else 0.0
            hit = _is_forecast_hit(row["category"], ret_pct)
            row["evaluated"] = True
            row["actual_price"] = round(cur_px, 2)
            row["actual_return_pct"] = round(ret_pct, 2)
            row["hit"] = hit
            updated = True

    if updated:
        save_forecast_history(history)

    evaluated = [r for r in history if r.get("evaluated")]
    if evaluated:
        hits = sum(1 for r in evaluated if r.get("hit"))
        acc = round((hits / len(evaluated)) * 100, 1)
        brier_vals = [
            ((float(r.get("confidence", 50)) / 100.0) - (1.0 if r.get("hit") else 0.0)) ** 2
            for r in evaluated
        ]
        brier = round(sum(brier_vals) / len(brier_vals), 3)
    else:
        acc = None
        brier = None

    table_rows = []
    for r in reversed(history[-25:]):
        if r.get("evaluated"):
            ret = r.get("actual_return_pct", 0.0)
            actual_str = f"{'+' if ret >= 0 else ''}{ret:.2f}%"
            hit_val = r.get("hit")
        else:
            actual_str = "ממתין לבדיקה"
            hit_val = None
        table_rows.append(
            {
                "date": r.get("date", ""),
                "symbol": r.get("symbol", ""),
                "pred": r.get("category", ""),
                "prob": f"{r.get('top_prob', r.get('confidence', 60))}% / ביטחון {r.get('confidence', 60)}%",
                "actual": actual_str,
                "hit": hit_val,
            }
        )

    summary = {
        "directional_accuracy_pct": acc,
        "brier_score": brier,
        "total_evaluated": len(evaluated),
        "total_logged": len(history),
        "rows": table_rows,
    }
    return history, summary


def build_calibration_feedback(history: list[dict[str, Any]], symbol: str) -> dict[str, Any] | None:
    evals = [r for r in history if r.get("evaluated")]
    if not evals:
        return None
    sym_evals = [r for r in evals if r.get("symbol") == symbol][-5:]
    overall_acc = round((sum(1 for r in evals if r.get("hit")) / len(evals)) * 100, 1)
    return {
        "overall_accuracy_pct": overall_acc,
        "total_evaluated_forecasts": len(evals),
        "recent_symbol_outcomes": [
            {
                "date": r.get("date"),
                "predicted": r.get("category"),
                "confidence": r.get("confidence"),
                "actual_return_pct": r.get("actual_return_pct"),
                "hit": r.get("hit"),
            }
            for r in sym_evals
        ],
    }


def record_forecast_if_new(
    history: list[dict[str, Any]],
    symbol: str,
    price: float,
    forecast: dict[str, Any],
) -> None:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cat = forecast.get("category", "דשדוש")
    already = any(
        r.get("symbol") == symbol and r.get("date") == today and r.get("category") == cat
        for r in history
    )
    if already:
        return
    probs = forecast.get("probs") or {}
    top_prob = max([int(v) for v in probs.values()], default=int(forecast.get("confidence", 60)))
    eval_after = (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat()
    history.append(
        {
            "date": today,
            "symbol": symbol,
            "entry_price": round(price, 2),
            "category": cat,
            "confidence": int(forecast.get("confidence", 60)),
            "top_prob": top_prob,
            "eval_after_utc": eval_after,
            "evaluated": False,
        }
    )
    save_forecast_history(history)


def load_paper_trades() -> list[dict[str, Any]]:
    if PAPER_TRADES_FILE.exists():
        try:
            data = json.loads(PAPER_TRADES_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data[-150:]
        except Exception:
            pass
    if STATE_FILE.exists():
        try:
            st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(st, dict) and isinstance(st.get("_paper_trades_raw"), list):
                return st["_paper_trades_raw"][-150:]
        except Exception:
            pass
    return []


def save_paper_trades(trades: list[dict[str, Any]]) -> None:
    try:
        PAPER_TRADES_FILE.write_text(
            json.dumps(trades[-150:], ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        pass


def _parse_range_bounds(range_str: str | None) -> tuple[float, float] | None:
    if not range_str:
        return None
    nums = re.findall(r"\d+(?:\.\d+)?", str(range_str))
    if len(nums) >= 2:
        try:
            a, b = float(nums[0]), float(nums[1])
            return (min(a, b), max(a, b))
        except Exception:
            return None
    return None


def _ai_select_paper_strategy(
    api_key: str,
    symbol: str,
    exp_date: str,
    horizon_type: str,
    cat: str,
    conf: int,
    price: float,
    implied_pct: float,
    sup: float,
    res: float,
    tech: dict[str, Any],
    vix: float,
    ai_range: str | None,
    exp_reasoning: str,
    max_pain: Any,
    pc_ratio: Any,
    paper_lessons: dict[str, Any] | None,
    dry_run: bool = False,
) -> dict[str, Any] | None:
    if dry_run or not api_key:
        return None
    prompt = {
        "symbol": symbol,
        "horizon": horizon_type,
        "expiration": exp_date,
        "current_price": round(price, 2),
        "forecast_category": cat,
        "forecast_confidence": conf,
        "ai_expected_range": ai_range,
        "forecast_reasoning": exp_reasoning,
        "support_20bar": round(sup, 2),
        "resistance_20bar": round(res, 2),
        "rsi_14": tech.get("rsi_14", 50.0),
        "implied_move_pct": implied_pct,
        "max_pain": max_pain,
        "put_call_ratio": pc_ratio,
        "vix": round(vix, 2),
        "past_paper_lessons": paper_lessons,
        "instructions": (
            "Think carefully as a disciplined weekly options Spreads trader before choosing ONE strategy for this simulated trade. "
            "Make sure the chosen strategy and strikes DO NOT contradict ai_expected_range, forecast_reasoning, or support/resistance. "
            "Return ONLY valid JSON with keys: "
            "strategy (exact one of: 'Bull Put Spread', 'Bear Call Spread', 'Iron Condor', 'המתנה בצד (Skip)'), "
            "strike_low (float or null; required for Bull Put Spread and Iron Condor), "
            "strike_high (float or null; required for Bear Call Spread and Iron Condor), "
            "selection_reason_he (1-2 concise Hebrew sentences explaining WHY you chose this strategy and these exact strike levels)."
        ),
    }
    try:
        parsed, _ = _post_gemini_json(api_key, "gemini-flash-lite-latest", prompt, temperature=0.15, timeout=20)
        if isinstance(parsed, dict) and parsed.get("strategy") in (
            "Bull Put Spread", "Bear Call Spread", "Iron Condor", "המתנה בצד (Skip)"
        ):
            return parsed
    except Exception:
        pass
    return None


def _build_paper_trade_record(
    api_key: str,
    symbol: str,
    exp_date: str,
    horizon_type: str,
    cat: str,
    conf: int,
    price: float,
    implied_pct: float,
    sup: float,
    res: float,
    tech: dict[str, Any],
    vix: float,
    ai_range: str | None = None,
    exp_reasoning: str = "",
    max_pain: Any = None,
    pc_ratio: Any = None,
    paper_lessons: dict[str, Any] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    ai_pick = _ai_select_paper_strategy(
        api_key, symbol, exp_date, horizon_type, cat, conf, price, implied_pct,
        sup, res, tech, vix, ai_range, exp_reasoning, max_pain, pc_ratio, paper_lessons, dry_run=dry_run
    )

    strategy = None
    strike_low = None
    strike_high = None
    selection_reason_he = ""

    if ai_pick:
        strategy = ai_pick["strategy"]
        selection_reason_he = str(ai_pick.get("selection_reason_he") or "").strip()
        try:
            strike_low = round(float(ai_pick["strike_low"]), 2) if ai_pick.get("strike_low") is not None else None
        except Exception:
            strike_low = None
        try:
            strike_high = round(float(ai_pick["strike_high"]), 2) if ai_pick.get("strike_high") is not None else None
        except Exception:
            strike_high = None

    # Deterministic fallback if AI unavailable or dry_run (or missing strike)
    bounds = _parse_range_bounds(ai_range) if horizon_type != "תוך-יומי" else None
    scale = 0.25 if horizon_type == "תוך-יומי" else 0.40
    if not strategy or (strategy == "Bull Put Spread" and strike_low is None) or (strategy == "Bear Call Spread" and strike_high is None) or (strategy == "Iron Condor" and (strike_low is None or strike_high is None)):
        effective_cat = cat
        if bounds and effective_cat == "דשדוש":
            if bounds[1] < price * 0.995:
                effective_cat = "ירידה ודשדוש"
            elif bounds[0] > price * 1.005:
                effective_cat = "עלייה ודשדוש"
        if effective_cat in ("עלייה", "עלייה ודשדוש"):
            strategy = "Bull Put Spread"
            base_lo = price * (1.0 - implied_pct * scale / 100.0)
            if bounds and bounds[0] < price:
                base_lo = (base_lo + bounds[0]) / 2.0
            strike_low = round(min(sup, base_lo), 2)
            strike_high = None
            selection_reason_he = selection_reason_he or f"נבחר Bull Put מתחת לתמיכת ${sup:.2f} ובהתאמה למגמת {effective_cat}."
        elif effective_cat in ("ירידה", "ירידה ודשדוש"):
            strategy = "Bear Call Spread"
            strike_low = None
            base_hi = price * (1.0 + implied_pct * scale / 100.0)
            if bounds and bounds[1] > price:
                base_hi = (base_hi + bounds[1]) / 2.0
            strike_high = round(max(res, base_hi), 2)
            selection_reason_he = selection_reason_he or f"נבחר Bear Call מעל התנגדות ${res:.2f} כדי לנצל לחץ יורד/דשדוש."
        elif effective_cat == "דשדוש":
            strategy = "Iron Condor"
            ic_scale = 0.45 if horizon_type == "תוך-יומי" else 0.65
            if bounds and bounds[0] < price < bounds[1]:
                strike_low, strike_high = round(bounds[0], 2), round(bounds[1], 2)
            else:
                strike_low = round(price * (1.0 - implied_pct * ic_scale / 100.0), 2)
                strike_high = round(price * (1.0 + implied_pct * ic_scale / 100.0), 2)
            selection_reason_he = selection_reason_he or f"נבחר Iron Condor בטווח ${strike_low:.2f}–${strike_high:.2f} על בסיס צפי דשדוש ותנועה משתמעת ±{implied_pct:.1f}%."
        else:
            strategy = "המתנה בצד (Skip)"
            strike_low = None
            strike_high = None
            selection_reason_he = selection_reason_he or "הוחלט להמתין בצד עקב תנודתיות חריגה וסיכון פריצה לשני הכיוונים."

    if strategy == "Bull Put Spread":
        rule_desc = f"מעל ${strike_low:.2f}"
    elif strategy == "Bear Call Spread":
        rule_desc = f"מתחת ל-${strike_high:.2f}"
    elif strategy == "Iron Condor":
        rule_desc = f"בין ${strike_low:.2f} ל-${strike_high:.2f}"
    else:
        rule_desc = "ללא פוזיציה עקב תנודתיות חריגה"

    return {
        "opened_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "symbol": symbol,
        "expiration": exp_date,
        "horizon_type": horizon_type,
        "category": cat,
        "confidence": int(conf),
        "entry_price": round(price, 2),
        "strategy": strategy,
        "strike_low": strike_low,
        "strike_high": strike_high,
        "rule_desc": rule_desc,
        "selection_reason_he": selection_reason_he,
        "rsi_at_entry": tech.get("rsi_14", 50.0),
        "vix_at_entry": round(vix, 2),
        "status": "skipped" if strategy.startswith("המתנה") else "open",
        "close_price": None,
        "win": None,
        "lesson_he": "",
    }


def open_paper_trades_multi_horizon(
    api_key: str,
    trades: list[dict[str, Any]],
    symbol: str,
    price: float,
    forecast: dict[str, Any],
    tech: dict[str, Any],
    options: dict[str, Any],
    vix: float,
    paper_lessons: dict[str, Any] | None = None,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    try:
        from zoneinfo import ZoneInfo
        now_et = datetime.now(timezone.utc).astimezone(ZoneInfo("America/New_York"))
    except Exception:
        now_et = datetime.now(timezone.utc)
    today_et = now_et.strftime("%Y-%m-%d")
    sup = float(tech.get("support_20bar") or price * 0.97)
    res = float(tech.get("resistance_20bar") or price * 1.03)
    opened_for_symbol: list[dict[str, Any]] = []

    # Entry gate: only open NEW paper trades after Regular Market Open (09:30-16:00 ET, Mon-Fri)
    et_hm = now_et.hour * 60 + now_et.minute
    is_regular_open = (now_et.weekday() < 5) and (9 * 60 + 30 <= et_hm < 16 * 60)
    if not dry_run and not is_regular_open:
        for t in trades:
            if t.get("symbol") == symbol and t.get("status") == "open":
                opened_for_symbol.append(t)
        return opened_for_symbol

    def _find_or_add(
        exp_date: str,
        horizon_type: str,
        cat: str,
        conf: int,
        implied_pct: float,
        ai_range: str | None = None,
        exp_reasoning: str = "",
        max_pain: Any = None,
        pc_ratio: Any = None,
    ) -> None:
        existing = next(
            (
                t for t in trades
                if t.get("symbol") == symbol
                and t.get("expiration") == exp_date
                and t.get("horizon_type", "שבועי") == horizon_type
            ),
            None,
        )
        if existing:
            opened_for_symbol.append(existing)
            return
        rec = _build_paper_trade_record(
            api_key, symbol, exp_date, horizon_type, cat, conf, price, implied_pct,
            sup, res, tech, vix, ai_range=ai_range, exp_reasoning=exp_reasoning,
            max_pain=max_pain, pc_ratio=pc_ratio, paper_lessons=paper_lessons, dry_run=dry_run
        )
        trades.append(rec)
        opened_for_symbol.append(rec)

    if dry_run or now_et.weekday() < 5:
        _find_or_add(
            today_et,
            "תוך-יומי",
            str(forecast.get("category") or "דשדוש"),
            int(forecast.get("confidence", 60)),
            1.6,
            ai_range=None,
            exp_reasoning=str(forecast.get("reasoning") or ""),
            max_pain=options.get("maxPain"),
            pc_ratio=options.get("pc"),
        )

    weekly_exps = options.get("weekly_expirations") or []
    short_picked = None
    weekly_picked = None
    for wk in weekly_exps:
        ed = str(wk.get("expiration") or "").strip()
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", ed):
            continue
        days = int(wk.get("days", 0) or 0)
        if 1 <= days <= 3 and short_picked is None:
            short_picked = wk
        elif days >= 4 and weekly_picked is None:
            weekly_picked = wk

    if short_picked is None and weekly_picked is None and weekly_exps:
        weekly_picked = weekly_exps[0]

    top_exp = forecast.get("expiration_forecast") or {}
    top_range = top_exp.get("expected_range")
    top_reason = str(top_exp.get("reasoning") or "")
    for wk, h_label in ((short_picked, "קצר טווח"), (weekly_picked, "שבועי")):
        if not wk:
            continue
        ed = str(wk.get("expiration") or "").strip()
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", ed):
            continue
        cat = str(wk.get("bias") or top_exp.get("category") or forecast.get("category") or "דשדוש")
        conf = int(wk.get("ai_confidence") or top_exp.get("confidence") or 60)
        imp = float(wk.get("implied_pct") or 3.5)
        rng = wk.get("ai_range") or top_range
        rsn = str(wk.get("ai_reasoning") or top_reason)
        _find_or_add(
            ed, h_label, cat, conf, imp, ai_range=rng, exp_reasoning=rsn,
            max_pain=wk.get("max_pain"), pc_ratio=wk.get("pc")
        )

    save_paper_trades(trades)
    return opened_for_symbol


def _generate_paper_lesson(api_key: str, trade: dict[str, Any], dry_run: bool = False) -> str:
    sym = trade.get("symbol", "")
    strat = trade.get("strategy", "")
    win = trade.get("win")
    entry = trade.get("entry_price")
    close = trade.get("close_price")
    rule = trade.get("rule_desc", "")
    if dry_run or not api_key:
        if win:
            return f"עסקת {strat} ב-{sym} הצליחה ({rule}); מכניסה ${entry} לסגירה ${close}."
        return f"עסקת {strat} ב-{sym} נפרצה ({rule}); המחיר סגר ב-${close} מול כניסה ${entry} — יש להרחיק סטרייק בתנודתיות דומה."
    try:
        prompt = (
            f"Write ONE concise Hebrew post-mortem lesson (max 18 words) for a simulated weekly options trade: "
            f"symbol={sym}, strategy={strat}, target={rule}, entry_price={entry}, close_price={close}, "
            f"rsi_at_entry={trade.get('rsi_at_entry')}, vix_at_entry={trade.get('vix_at_entry')}, outcome={'WIN' if win else 'LOSS'}. "
            'Return ONLY JSON: {"lesson_he": "..."}'
        )
        parsed, _ = _post_gemini_json(api_key, "gemini-flash-lite-latest", prompt, temperature=0.1, timeout=15)
        if isinstance(parsed, dict) and parsed.get("lesson_he"):
            return str(parsed["lesson_he"]).strip()
    except Exception:
        pass
    return f"{'רווח' if win else 'הפסד'} ב-{strat} ({sym}): כניסה ${entry}, סגירה ${close} ({rule})."


def evaluate_paper_trades(
    trades: list[dict[str, Any]],
    current_prices: dict[str, float],
    api_key: str,
    dry_run: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    now_utc = datetime.now(timezone.utc)
    today_et_str = now_utc.astimezone(ET_TZ).strftime("%Y-%m-%d") if "ET_TZ" in globals() else now_utc.strftime("%Y-%m-%d")
    updated = False

    for t in trades:
        if t.get("status") != "open":
            continue
        sym = t.get("symbol")
        exp = t.get("expiration", "")
        if sym not in current_prices or not exp:
            continue
        # Evaluate once expiration date has passed (or after 21:00 UTC on expiration day)
        is_past = today_et_str > exp or (today_et_str == exp and now_utc.hour >= 21)
        if not is_past:
            continue
        close_px = round(float(current_prices[sym]), 2)
        strat = t.get("strategy", "")
        lo = t.get("strike_low")
        hi = t.get("strike_high")
        if strat == "Bull Put Spread" and lo is not None:
            win = close_px >= float(lo)
        elif strat == "Bear Call Spread" and hi is not None:
            win = close_px <= float(hi)
        elif strat == "Iron Condor" and lo is not None and hi is not None:
            win = float(lo) <= close_px <= float(hi)
        else:
            win = None
        t["close_price"] = close_px
        t["win"] = win
        t["status"] = "closed"
        t["lesson_he"] = _generate_paper_lesson(api_key, t, dry_run=dry_run)
        updated = True

    if updated:
        save_paper_trades(trades)

    closed = [t for t in trades if t.get("status") == "closed" and t.get("win") is not None]
    wins = sum(1 for t in closed if t.get("win"))
    losses = len(closed) - wins
    win_rate = round((wins / len(closed)) * 100.0, 1) if closed else None
    open_cnt = sum(1 for t in trades if t.get("status") == "open")

    return trades, {
        "win_rate_pct": win_rate,
        "wins": wins,
        "losses": losses,
        "total_closed": len(closed),
        "open_count": open_cnt,
        "rows": list(reversed(trades[-60:])),
    }


def build_paper_lessons_for_symbol(trades: list[dict[str, Any]], symbol: str) -> dict[str, Any] | None:
    sym_closed = [t for t in trades if t.get("symbol") == symbol and t.get("status") == "closed"]
    if not sym_closed:
        return None
    wins = sum(1 for t in sym_closed if t.get("win"))
    return {
        "closed_trades": len(sym_closed),
        "win_rate_pct": round((wins / len(sym_closed)) * 100.0, 1),
        "recent_lessons": [t.get("lesson_he") for t in sym_closed[-3:] if t.get("lesson_he")],
    }


def load_previous_stocks_map() -> dict[str, dict[str, Any]]:
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            return {s["symbol"]: s for s in data.get("stocks", []) if "symbol" in s}
        except Exception:
            pass
    return {}


def load_watchlist() -> list[str]:
    if WATCHLIST_FILE.exists():
        try:
            data = json.loads(WATCHLIST_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return [str(s).strip().upper() for s in data if str(s).strip()]
        except Exception:
            pass
    save_watchlist(DEFAULT_WATCHLIST)
    return list(DEFAULT_WATCHLIST)


def save_watchlist(symbols: list[str]) -> list[str]:
    cleaned: list[str] = []
    for s in symbols:
        sym = str(s).strip().upper()
        if sym and sym not in cleaned:
            cleaned.append(sym)
    WATCHLIST_FILE.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    return cleaned



_SEC_CIK_CACHE: dict[str, str] = {}
_SEC_HEADERS = {"User-Agent": "QuantPulseAI research@quantpulse.local"}


def fetch_sec_filings(symbol: str, limit: int = 3) -> list[dict[str, Any]]:
    """Fetch latest 8-K / 10-Q / 10-K filings directly from official SEC EDGAR JSON API."""
    global _SEC_CIK_CACHE
    try:
        if not _SEC_CIK_CACHE:
            r = requests.get(
                "https://www.sec.gov/files/company_tickers.json",
                headers=_SEC_HEADERS,
                timeout=15,
            )
            r.raise_for_status()
            for item in r.json().values():
                _SEC_CIK_CACHE[str(item["ticker"]).upper()] = str(item["cik_str"]).zfill(10)

        cik = _SEC_CIK_CACHE.get(symbol.upper())
        if not cik:
            return []

        sub = requests.get(
            f"https://data.sec.gov/submissions/CIK{cik}.json",
            headers=_SEC_HEADERS,
            timeout=15,
        )
        sub.raise_for_status()
        recent = sub.json().get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        acc_nums = recent.get("accessionNumber", [])
        prim_docs = recent.get("primaryDocument", [])
        descs = recent.get("primaryDocDescription", [])

        out: list[dict[str, Any]] = []
        cik_int = str(int(cik))
        for form, fdate, acc, doc, desc in zip(forms, dates, acc_nums, prim_docs, descs):
            if form in ("8-K", "10-Q", "10-K", "6-K"):
                acc_clean = acc.replace("-", "")
                url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_clean}/{doc}"
                out.append(
                    {
                        "form": form,
                        "date": fdate,
                        "description": desc or f"דיווח {form} רשמי",
                        "url": url,
                    }
                )
                if len(out) >= limit:
                    break
        return out
    except Exception:
        return []

def fetch_recent_finnhub_news(symbol: str, api_key: str, limit: int = 5) -> list[dict[str, Any]]:
    now_utc = datetime.now(timezone.utc)
    date_to = now_utc.strftime("%Y-%m-%d")
    date_from = (now_utc - timedelta(days=3)).strftime("%Y-%m-%d")
    resp = requests.get(
        "https://finnhub.io/api/v1/company-news",
        params={"symbol": symbol, "from": date_from, "to": date_to, "token": api_key},
        timeout=15,
    )
    resp.raise_for_status()
    items = resp.json()[:limit]
    return [
        {
            "headline": item.get("headline"),
            "summary": (item.get("summary") or "")[:220],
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



def fetch_sector_performance(dry_run: bool = False) -> dict[str, float]:
    if dry_run:
        return {"XLK": 1.35, "SMH": 2.10, "XLF": 0.45, "XLE": -0.65, "XLV": 0.20}
    import yfinance as yf
    out: dict[str, float] = {}
    for sym in ("XLK", "SMH", "XLF", "XLE", "XLV"):
        try:
            hist = yf.Ticker(sym).history(period="5d", interval="1d")
            if len(hist) >= 2:
                last_px = float(hist["Close"].iloc[-1])
                prev_px = float(hist["Close"].iloc[-2])
                out[sym] = round(((last_px - prev_px) / prev_px) * 100, 2) if prev_px else 0.0
        except Exception:
            pass
    return out

def fetch_market_indices(dry_run: bool = False) -> dict[str, Any]:
    if dry_run:
        return {
            "SPY": {"price": 604.25, "changePct": 0.68},
            "QQQ": {"price": 521.80, "changePct": 1.12},
            "VIX": {"price": 13.85, "changePct": -4.20},
        }
    import yfinance as yf

    out: dict[str, Any] = {}
    for label, ticker in (("SPY", "SPY"), ("QQQ", "QQQ"), ("VIX", "^VIX")):
        try:
            hist = yf.Ticker(ticker).history(period="5d", interval="1d")
            if len(hist) >= 2:
                last_px = float(hist["Close"].iloc[-1])
                prev_px = float(hist["Close"].iloc[-2])
                chg = ((last_px - prev_px) / prev_px) * 100 if prev_px else 0.0
                out[label] = {"price": round(last_px, 2), "changePct": round(chg, 2)}
        except Exception:
            pass
    return out



HEBREW_WEEKDAYS = {
    0: "יום ב'",
    1: "יום ג'",
    2: "יום ד'",
    3: "יום ה'",
    4: "יום ו'",
    5: "שבת",
    6: "יום א'",
}


def analyze_weekly_expirations(symbol: str, last_price: float, max_days: int = 10) -> list[dict[str, Any]]:
    """Compute option metrics (Max Pain, P/C, IV, Implied Move, Bias) for all expirations Mon-to-Mon (~10 days)."""
    import yfinance as yf

    out: list[dict[str, Any]] = []
    try:
        tk = yf.Ticker(symbol)
        exps = list(tk.options or [])
        today = datetime.now(timezone.utc).date()
        for exp_str in exps:
            try:
                exp_dt = datetime.strptime(exp_str, "%Y-%m-%d").date()
            except Exception:
                continue
            days = (exp_dt - today).days
            if days < 0 or days > max_days:
                continue
            chain = tk.option_chain(exp_str)
            calls, puts = chain.calls, chain.puts
            call_oi = float(calls["openInterest"].fillna(0).sum())
            put_oi = float(puts["openInterest"].fillna(0).sum())
            pc_ratio = round(put_oi / call_oi, 2) if call_oi > 0 else 0.0
            atm_call = calls.iloc[(calls["strike"] - last_price).abs().argsort()[:1]]
            atm_put = puts.iloc[(puts["strike"] - last_price).abs().argsort()[:1]]
            iv_val = float(atm_call["impliedVolatility"].iloc[0] * 100) if not atm_call.empty else 0.0
            straddle = (
                float(atm_call["lastPrice"].iloc[0]) + float(atm_put["lastPrice"].iloc[0])
                if not atm_call.empty and not atm_put.empty
                else 0.0
            )
            implied_pct = round((straddle / last_price) * 100, 1) if last_price else 0.0
            mp = compute_max_pain(calls, puts)
            if mp is not None and mp > last_price * 1.01 and pc_ratio <= 0.85:
                bias = "עלייה ודשדוש"
            elif mp is not None and mp < last_price * 0.99 and pc_ratio >= 1.05:
                bias = "ירידה ודשדוש"
            elif implied_pct >= 4.5:
                bias = "תנודתי"
            else:
                bias = "דשדוש"
            out.append(
                {
                    "expiration": exp_str,
                    "weekday": HEBREW_WEEKDAYS.get(exp_dt.weekday(), ""),
                    "days": days,
                    "pc": pc_ratio,
                    "iv": round(iv_val, 1),
                    "implied_pct": implied_pct,
                    "max_pain": round(mp, 2) if mp is not None else None,
                    "bias": bias,
                }
            )
            if len(out) >= 6:
                break
    except Exception:
        pass
    return out


def build_weekly_market_outlook(
    market_indices: dict[str, Any],
    dry_run: bool = False,
    next_fomc: str = "",
    today_str: str = "",
) -> dict[str, Any]:
    """Build Monday-to-Monday market direction & SPY/QQQ expirations overview."""
    if dry_run:
        spy_exps = [
            {"expiration": "2026-12-07", "weekday": "יום ב'", "days": 0, "pc": 0.92, "iv": 15.2, "implied_pct": 0.8, "max_pain": 604.0, "bias": "דשדוש"},
            {"expiration": "2026-12-09", "weekday": "יום ד'", "days": 2, "pc": 1.05, "iv": 19.8, "implied_pct": 1.6, "max_pain": 602.0, "bias": "תנודתי"},
            {"expiration": "2026-12-11", "weekday": "יום ו'", "days": 4, "pc": 0.88, "iv": 17.5, "implied_pct": 2.1, "max_pain": 606.0, "bias": "עלייה ודשדוש"},
            {"expiration": "2026-12-14", "weekday": "יום ב'", "days": 7, "pc": 0.90, "iv": 16.9, "implied_pct": 2.5, "max_pain": 607.0, "bias": "עלייה ודשדוש"},
        ]
    else:
        spy_px = (market_indices.get("SPY") or {}).get("price", 600.0)
        spy_exps = analyze_weekly_expirations("SPY", float(spy_px), max_days=10)

    vix_px = float((market_indices.get("VIX") or {}).get("price", 16.0))
    spy_chg = float((market_indices.get("SPY") or {}).get("changePct", 0.0))
    qqq_chg = float((market_indices.get("QQQ") or {}).get("changePct", 0.0))

    avg_pc = round(sum(e["pc"] for e in spy_exps) / len(spy_exps), 2) if spy_exps else 1.0
    if vix_px >= 22.0:
        mkt_dir = "תנודתי"
        summary = f"מדד VIX גבוה ({vix_px}) מצביע על תנודתיות חדה הצפויה לאורך השבוע."
    elif avg_pc <= 0.88 and (spy_chg + qqq_chg) >= 0:
        mkt_dir = "עלייה ודשדוש"
        summary = f"יחס Put/Call שבועי מתון ({avg_pc}) ותמיכה במדדים מצביעים על נטייה לעלייה ודשדוש עד שני הבא."
    elif avg_pc >= 1.15 and (spy_chg + qqq_chg) < 0:
        mkt_dir = "ירידה ודשדוש"
        summary = f"יחס Put/Call גבוה ({avg_pc}) ולחץ במדדים מצביעים על נטייה לירידה ודשדוש."
    else:
        mkt_dir = "דשדוש"
        summary = f"שיווי משקל בין קולים לפוטים בפקיעות השבוע (P/C ממוצע {avg_pc}) תומך בטווח דשדוש."

    if next_fomc and today_str:
        for e in spy_exps:
            if e.get("expiration") and e["expiration"] >= next_fomc >= today_str:
                if e["bias"] == "דשדוש":
                    e["bias"] = "תנודתי"
        if next_fomc >= today_str:
            summary += f" שים לב: החלטת ריבית הפד ({next_fomc}) צפויה לייצר תנודתיות בפקיעות שמחצות את התאריך."

    return {
        "direction": mkt_dir,
        "vix": vix_px,
        "avg_spy_pc": avg_pc,
        "summary": summary,
        "spy_expirations": spy_exps,
    }

def compute_max_pain(calls: pd.DataFrame, puts: pd.DataFrame) -> float | None:
    try:
        strikes = sorted(set(calls["strike"]).union(set(puts["strike"])))
        if not strikes:
            return None
        call_oi = calls.groupby("strike")["openInterest"].sum().to_dict()
        put_oi = puts.groupby("strike")["openInterest"].sum().to_dict()
        best_strike = None
        min_pain = float("inf")
        for s in strikes:
            c_loss = sum(max(0.0, s - k) * oi for k, oi in call_oi.items() if pd.notna(oi))
            p_loss = sum(max(0.0, k - s) * oi for k, oi in put_oi.items() if pd.notna(oi))
            total = c_loss + p_loss
            if total < min_pain:
                min_pain = total
                best_strike = float(s)
        return best_strike
    except Exception:
        return None



def _format_series_labels(df: pd.DataFrame, fmt: str) -> list[str]:
    if df is None or df.empty:
        return []
    tail_idx = df.tail(20).index
    out: list[str] = []
    try:
        from zoneinfo import ZoneInfo
        il_tz = ZoneInfo("Asia/Jerusalem")
    except Exception:
        il_tz = None
    for ts in tail_idx:
        try:
            if hasattr(ts, "tzinfo") and ts.tzinfo is not None and il_tz is not None:
                ts = ts.tz_convert(il_tz)
            out.append(ts.strftime(fmt))
        except Exception:
            out.append(str(ts)[-5:])
    return out


def fetch_yfinance_market_data(symbol: str) -> dict[str, Any]:
    import yfinance as yf

    tk = yf.Ticker(symbol)
    df_5m = tk.history(period="5d", interval="5m", prepost=True)
    df_1h = tk.history(period="1mo", interval="1h", prepost=True)
    df_1d = tk.history(period="6mo", interval="1d")

    if df_5m.empty:
        raise RuntimeError(f"No 5m data returned for {symbol}")

    df_5m_norm = pd.DataFrame(
        {
            "TimeStamp": pd.to_datetime(df_5m.index, utc=True),
            "Open": df_5m["Open"].values,
            "High": df_5m["High"].values,
            "Low": df_5m["Low"].values,
            "Close": df_5m["Close"].values,
            "TotalVolume": df_5m["Volume"].values,
        }
    )

    ext_last = float(df_5m["Close"].iloc[-1])
    reg_close = float(df_1d["Close"].iloc[-1]) if not df_1d.empty else ext_last
    prev_close = float(df_1d["Close"].iloc[-2]) if len(df_1d) >= 2 else reg_close
    last_price = reg_close
    change_pct = ((reg_close - prev_close) / prev_close) * 100 if prev_close else 0.0
    ext_pct = ((ext_last - reg_close) / reg_close) * 100 if reg_close else 0.0

    # Hourly (1h) + Daily (1D) structural trend context
    hourly_ctx: dict[str, Any] = {}
    if len(df_1h) >= 20:
        c1h = df_1h["Close"]
        ema20_1h = float(c1h.ewm(span=20, adjust=False).mean().iloc[-1])
        hourly_ctx = {
            "ema20_1h": round(ema20_1h, 2),
            "above_ema20_1h": last_price >= ema20_1h,
            "high_10h": round(float(df_1h["High"].tail(10).max()), 2),
            "low_10h": round(float(df_1h["Low"].tail(10).min()), 2),
        }

    swing_summary: dict[str, Any] = {}
    if len(df_1d) >= 20:
        c1d = df_1d["Close"]
        swing_summary = {
            "ema20_daily": round(float(c1d.ewm(span=20, adjust=False).mean().iloc[-1]), 2),
            "ema50_daily": round(float(c1d.ewm(span=50, adjust=False).mean().iloc[-1]), 2)
            if len(df_1d) >= 50
            else None,
            "high_20d": round(float(df_1d["High"].tail(20).max()), 2),
            "low_20d": round(float(df_1d["Low"].tail(20).min()), 2),
        }

    nearest_exp = "קרובה"
    opt_summary = {
        "expiration": nearest_exp,
        "expirations": [],
        "iv_num": 35.0,
        "pc": "N/A",
        "iv": "N/A",
        "implied": "N/A",
        "maxPain": "N/A",
        "unusual": [],
        "summary": "נתוני אופציות אינם זמינים כרגע למניה זו.",
    }
    try:
        exps = tk.options
        if exps:
            nearest_exp = exps[0]
            chain = tk.option_chain(nearest_exp)
            calls, puts = chain.calls, chain.puts
            call_oi = float(calls["openInterest"].fillna(0).sum())
            put_oi = float(puts["openInterest"].fillna(0).sum())
            pc_ratio = round(put_oi / call_oi, 2) if call_oi > 0 else 0.0
            atm_call = calls.iloc[(calls["strike"] - last_price).abs().argsort()[:1]]
            atm_put = puts.iloc[(puts["strike"] - last_price).abs().argsort()[:1]]
            iv_val = float(atm_call["impliedVolatility"].iloc[0] * 100) if not atm_call.empty else 0.0
            straddle = (
                float(atm_call["lastPrice"].iloc[0]) + float(atm_put["lastPrice"].iloc[0])
                if not atm_call.empty and not atm_put.empty
                else 0.0
            )
            implied_pct = round((straddle / last_price) * 100, 1) if last_price else 0.0
            mp = compute_max_pain(calls, puts)
            mp_str = f"${mp:.2f}" if mp is not None else f"פקיעה {nearest_exp}"

            # Detect Unusual Options Activity (Volume >= 2x Open Interest & Volume >= 500)
            unusual_list: list[str] = []
            for side_label, df_side in (("Call", calls), ("Put", puts)):
                sub_df = df_side.copy()
                sub_df["vol"] = pd.to_numeric(sub_df["volume"], errors="coerce").fillna(0)
                sub_df["oi"] = pd.to_numeric(sub_df["openInterest"], errors="coerce").fillna(0)
                hits = sub_df[(sub_df["vol"] >= 500) & (sub_df["oi"] > 0) & (sub_df["vol"] >= 2.0 * sub_df["oi"])]
                hits = hits.sort_values("vol", ascending=False).head(2)
                for _, r in hits.iterrows():
                    unusual_list.append(
                        f"{side_label} ${r['strike']:.1f} (Vol {int(r['vol']):,} / OI {int(r['oi']):,})"
                    )

            unusual_note = f" | חריגות: {', '.join(unusual_list)}" if unusual_list else ""
            opt_summary = {
                "expiration": nearest_exp,
                "expirations": list(exps[:4]),
                "iv_num": round(iv_val, 1),
                "pc": str(pc_ratio),
                "iv": f"{iv_val:.1f}%",
                "implied": f"±{implied_pct}%",
                "maxPain": mp_str,
                "unusual": unusual_list,
                "weekly_expirations": analyze_weekly_expirations(symbol, last_price, max_days=10),
                "summary": f"פקיעה {nearest_exp}: Max Pain ב־{mp_str}, יחס Put/Call {pc_ratio}, תנועה משתמעת ±{implied_pct}%{unusual_note}.",
            }
    except Exception:
        pass

    name = symbol
    earnings_date = None
    sector_etf = None
    try:
        info_dict = tk.info or {}
        name = info_dict.get("shortName") or symbol
        ind = str(info_dict.get("industry") or "").lower()
        sec = str(info_dict.get("sector") or "").lower()
        if "semiconductor" in ind:
            sector_etf = "SMH"
        elif "technology" in sec or "communication" in sec:
            sector_etf = "XLK"
        elif "financial" in sec:
            sector_etf = "XLF"
        elif "energy" in sec:
            sector_etf = "XLE"
        elif "health" in sec:
            sector_etf = "XLV"
    except Exception:
        pass
    try:
        cal = tk.calendar
        if isinstance(cal, dict) and cal.get("Earnings Date"):
            earnings_date = str(cal["Earnings Date"][0])
    except Exception:
        pass

    return {
        "symbol": symbol,
        "name": name,
        "df_5m": df_5m_norm,
        "hourly_ctx": hourly_ctx,
        "swing": swing_summary,
        "earnings_date": earnings_date,
        "sector_etf": sector_etf,
        "price": round(last_price, 2),
        "changePct": round(change_pct, 2),
        "extPrice": round(ext_last, 2),
        "extPct": round(ext_pct, 2),
        "series": {
            "5m": [round(float(x), 2) for x in df_5m["Close"].tail(20)],
            "1h": [round(float(x), 2) for x in df_1h["Close"].tail(20)] if not df_1h.empty else [],
            "1D": [round(float(x), 2) for x in df_1d["Close"].tail(20)] if not df_1d.empty else [],
        },
        "series_labels": {
            "5m": _format_series_labels(df_5m, "%H:%M"),
            "1h": _format_series_labels(df_1h, "%d/%m %H:%M"),
            "1D": _format_series_labels(df_1d, "%d/%m"),
        },
        "options": opt_summary,
    }



SIX_CATEGORIES = ("עלייה", "עלייה ודשדוש", "דשדוש", "ירידה ודשדוש", "ירידה", "תנודתי")


def normalize_probs(probs: dict[str, Any] | None) -> dict[str, int]:
    """Ensure all 6 Hebrew categories exist and sum strictly to 100."""
    raw = {k: max(0, int(round(float((probs or {}).get(k, 0))))) for k in SIX_CATEGORIES}
    total = sum(raw.values())
    if total <= 0:
        return {"עלייה": 15, "עלייה ודשדוש": 20, "דשדוש": 35, "ירידה ודשדוש": 15, "ירידה": 10, "תנודתי": 5}
    scaled = {k: int(round((v / total) * 100)) for k, v in raw.items()}
    diff = 100 - sum(scaled.values())
    if diff != 0:
        top_k = max(scaled, key=lambda k: scaled[k])
        scaled[top_k] = max(0, scaled[top_k] + diff)
    return scaled


def compute_risk_manager(
    symbol: str,
    price: float,
    tech: dict[str, Any],
    options: dict[str, Any],
    next_fomc: str,
    days_to_fomc: int,
    earnings_date: str | None,
    vix: float,
) -> dict[str, Any]:
    """Deterministic Risk Manager Agent: scores risk 0-100, sets invalidation levels & warnings."""
    score = 20
    warnings: list[str] = []

    iv_num = float(options.get("iv_num") or 35.0)
    atr = float(tech.get("atr_14") or (price * 0.015))
    atr_pct = (atr / price) * 100 if price else 1.5
    rsi = float(tech.get("rsi_14") or 50.0)

    if iv_num >= 70:
        score += 25
        warnings.append(f"תנודתיות גלומה גבוהה מאוד (IV {iv_num:.1f}%) — סיכון קפיצה חד-יומית.")
    elif iv_num >= 45:
        score += 12
        warnings.append(f"IV מוגבר ({iv_num:.1f}%) — יש להרחיק את נקודת ה-Breakeven.")

    if vix >= 22:
        score += 15
        warnings.append(f"מדד הפחד VIX גבוה ({vix}) — שוק תנודתי, מומלץ להקטין גודל פוזיציה.")

    if 0 <= days_to_fomc <= 5:
        score += 20
        warnings.append(f"אירוע מאקרו קרוב: החלטת הפד ({next_fomc}) בעוד {days_to_fomc} ימים.")

    if earnings_date:
        warnings.append(f"מועד דוח רבעוני קרוב: {earnings_date} — הימנע מספרד צמוד לפני דוח.")

    if rsi >= 72:
        score += 10
        warnings.append(f"RSI ({rsi}) בקניית יתר — סיכון למימוש מהיר.")
    elif rsi <= 28:
        score += 10
        warnings.append(f"RSI ({rsi}) במכירת יתר — סיכון לתיקון חד כלפי מעלה (Short Squeeze).")

    if atr_pct >= 1.2:
        score += 10
        warnings.append(f"תנודתיות תוך-יומית גבוהה (ATR {atr_pct:.2f}% לנר 5 דקות).")

    score = min(100, max(5, score))
    if score >= 75:
        level = "קריטי"
        max_alloc = "עד 0.5%–1% מהתיק"
    elif score >= 55:
        level = "גבוה"
        max_alloc = "עד 1%–1.5% מהתיק"
    elif score >= 35:
        level = "בינוני"
        max_alloc = "עד 2% מהתיק"
    else:
        level = "נמוך"
        max_alloc = "עד 2%–3% מהתיק"

    sup = float(tech.get("support_20bar") or price * 0.97)
    res = float(tech.get("resistance_20bar") or price * 1.03)
    return {
        "risk_score": score,
        "risk_level": level,
        "recommended_max_risk": max_alloc,
        "invalidation_below": round(sup - atr, 2),
        "invalidation_above": round(res + atr, 2),
        "warnings": warnings if warnings else ["אין התראות סיכון חריגות כרגע; שמור על ניהול סיכונים רגיל."],
    }

def apply_trend_hysteresis(
    new_forecast: dict[str, Any],
    prev_stock: dict[str, Any] | None,
    triggers: list[str],
    change_pct: float = 0.0,
    ext_pct: float = 0.0,
) -> dict[str, Any]:
    """
    Prevent noisy 5m flip-flops while ALWAYS allowing real directional moves (>=1.5%).
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    if not prev_stock:
        new_forecast["probs"] = normalize_probs(new_forecast.get("probs"))
        new_forecast["locked_since_utc"] = now_iso
        return new_forecast

    prev_cat = prev_stock.get("category")
    new_cat = new_forecast.get("category")
    probs = new_forecast.get("probs") or {}
    strong_move = abs(change_pct) >= 1.5 or abs(ext_pct) >= 1.5
    invalidation_broken = bool(new_forecast.get("_invalidation_broken"))

    if prev_cat and new_cat and prev_cat != new_cat:
        structural_break = strong_move or invalidation_broken or any(
            t in triggers for t in ("breakout_above_resistance", "breakdown_below_support")
        )
        prev_prob = int(probs.get(prev_cat, 0))
        new_prob = int(probs.get(new_cat, 0))
        if not structural_break and (new_prob - prev_prob) < 8:
            new_forecast["category"] = prev_cat
            new_forecast["locked_since_utc"] = prev_stock.get("locked_since_utc", now_iso)
            new_forecast["reasoning"] = (
                f"{new_forecast.get('reasoning', '')} (המגמה הראשית '{prev_cat}' נשארה נעולה למניעת רעש תוך־יומי)."
            ).strip()
            return new_forecast

    new_forecast["probs"] = normalize_probs(new_forecast.get("probs"))
    new_forecast["locked_since_utc"] = (
        prev_stock.get("locked_since_utc", now_iso) if prev_cat == new_cat else now_iso
    )
    # Stabilize expiration_forecast: ignore 5m intraday noise; only flip on +15% confidence shift or major daily break
    prev_exp = (prev_stock.get("expiration_forecast") or {}) if prev_stock else {}
    new_exp = new_forecast.get("expiration_forecast") or {}
    if prev_exp.get("category") and new_exp.get("category") and prev_exp["category"] != new_exp["category"]:
        if int(new_exp.get("confidence", 50)) < int(prev_exp.get("confidence", 50)) + 15:
            new_exp["category"] = prev_exp["category"]
            new_forecast["expiration_forecast"] = new_exp
    return new_forecast



def _has_hebrew(text: str) -> bool:
    return any("\u0590" <= ch <= "\u05FF" for ch in (text or ""))


def _extract_translated_list(raw_list: Any) -> list[str]:
    if not isinstance(raw_list, list):
        return []
    out: list[str] = []
    for item in raw_list:
        if isinstance(item, str):
            out.append(item.strip())
        elif isinstance(item, dict):
            val = item.get("headline") or item.get("translation") or item.get("hebrew") or item.get("text") or ""
            out.append(str(val).strip())
        else:
            out.append("")
    return out


def translate_headlines_fallback(api_key: str, headlines: list[str]) -> list[str]:
    if not api_key or not headlines:
        return headlines
    try:
        url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-lite-latest:generateContent"
        prompt = (
            "Translate each US stock news headline below to concise natural Hebrew. "
            "Return ONLY a JSON array of Hebrew strings in the exact same order:\n"
            + json.dumps(headlines, ensure_ascii=False)
        )
        resp = requests.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
            },
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        if "usageMetadata" in payload:
            record_token_usage(payload["usageMetadata"])
        arr = json.loads(payload["candidates"][0]["content"]["parts"][0]["text"])
        if isinstance(arr, list) and len(arr) == len(headlines):
            return [str(x).strip() or orig for x, orig in zip(arr, headlines)]
    except Exception:
        pass
    return headlines


def load_agent_cache() -> dict[str, Any]:
    """Load persisted news translations & market brief from agent_cache.json or dashboard_state.json."""
    if AGENT_CACHE_FILE.exists():
        try:
            data = json.loads(AGENT_CACHE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    if STATE_FILE.exists():
        try:
            st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(st, dict) and isinstance(st.get("_agent_cache"), dict):
                return st["_agent_cache"]
        except Exception:
            pass
    return {"news_translations": {}, "market_brief": {}}


def save_agent_cache(cache: dict[str, Any]) -> None:
    try:
        nt = cache.get("news_translations") or {}
        if len(nt) > 80:
            # Keep newest 80 entries
            keys = list(nt.keys())[-80:]
            cache["news_translations"] = {k: nt[k] for k in keys}
        AGENT_CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _post_gemini_json(api_key: str, model_name: str, prompt_obj: Any, temperature: float = 0.1, timeout: int = 35) -> tuple[Any, str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    text_input = prompt_obj if isinstance(prompt_obj, str) else json.dumps(prompt_obj, ensure_ascii=False)
    body = {
        "contents": [{"parts": [{"text": text_input}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": temperature},
    }
    resp = requests.post(
        url,
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        json=body,
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    if "usageMetadata" in payload:
        record_token_usage(payload["usageMetadata"])
    raw_text = payload["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(raw_text), model_name


def run_news_agent(
    api_key: str,
    news_items: list[dict[str, Any]],
    cache: dict[str, Any],
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """
    Agent 1 (News Translator & Classifier):
    Translates ONLY uncached headlines into natural Hebrew and tags sentiment (חיובי / שלילי / ניטרלי).
    """
    nt_cache = cache.setdefault("news_translations", {})
    valid = [n for n in news_items if n.get("headline")]
    missing_indices: list[int] = []
    missing_headlines: list[str] = []

    for idx, item in enumerate(valid):
        hl = item["headline"].strip()
        cached = nt_cache.get(hl)
        if isinstance(cached, dict) and _has_hebrew(cached.get("he", "")):
            item["headline_he"] = cached["he"]
            item["sentiment"] = cached.get("sentiment", "ניטרלי")
        else:
            missing_indices.append(idx)
            missing_headlines.append(hl)

    if missing_headlines and not dry_run and api_key:
        try:
            prompt = (
                "Translate each US stock news headline below to concise natural Hebrew, and classify its short-term impact on the stock as 'חיובי', 'שלילי', or 'ניטרלי'. "
                "Return ONLY a JSON array of objects [{\"he\": \"...\", \"sentiment\": \"חיובי|שלילי|ניטרלי\"}] in the exact same order:\n"
                + json.dumps(missing_headlines, ensure_ascii=False)
            )
            arr, _ = _post_gemini_json(api_key, "gemini-flash-lite-latest", prompt, temperature=0.1, timeout=20)
            if isinstance(arr, list):
                for m_idx, res_obj in zip(missing_indices, arr):
                    orig_hl = valid[m_idx]["headline"].strip()
                    if isinstance(res_obj, dict):
                        he_txt = str(res_obj.get("he") or "").strip() or orig_hl
                        sent = str(res_obj.get("sentiment") or "ניטרלי").strip()
                        if sent not in ("חיובי", "שלילי", "ניטרלי"):
                            sent = "ניטרלי"
                    else:
                        he_txt = str(res_obj).strip() or orig_hl
                        sent = "ניטרלי"
                    valid[m_idx]["headline_he"] = he_txt
                    valid[m_idx]["sentiment"] = sent
                    if _has_hebrew(he_txt):
                        nt_cache[orig_hl] = {"he": he_txt, "sentiment": sent}
        except Exception:
            pass

    for item in valid:
        if not item.get("headline_he"):
            item["headline_he"] = item["headline"]
        if not item.get("sentiment"):
            item["sentiment"] = "ניטרלי"
    return valid


def run_market_strategist_agent(
    api_key: str,
    market_indices: dict[str, Any],
    sector_perf: dict[str, float],
    macro_data: list[dict[str, Any]],
    next_fomc: str,
    days_to_fomc: int,
    weekly_outlook: dict[str, Any],
    cache: dict[str, Any],
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """
    Agent 2 (Market Strategist):
    Runs once per hour (or on sharp SPY/VIX shift) to produce a crisp 3-line Hebrew Market Brief.
    """
    spy_pct = float((market_indices.get("SPY") or {}).get("changePct", 0.0))
    vix_px = float((market_indices.get("VIX") or {}).get("price", 16.0))
    if dry_run:
        return {
            "headline": f"השוק נסחר במגמה מעורבת (SPY {spy_pct:+.2f}%, VIX {vix_px:.1f}) עם מיקוד בהחלטת הפד ({next_fomc}).",
            "drivers": [
                f"מדד הפחד VIX ברמה של {vix_px:.1f} משקף דריכות מתונה לקראת הפקיעות השבועיות.",
                "רוטציה סלקטיבית בין השבבים לאנרגיה משפיעה על תמחור האופציות.",
            ],
            "trading_implication": "מומלץ להעדיף Spreads מוגדרי סיכון עם מרחק ביטחון מרמות תמיכה והתנגדות.",
            "model_used": "dry-run",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    cached = cache.get("market_brief") or {}
    now_dt = datetime.now(timezone.utc)
    if not force and cached.get("headline") and cached.get("generated_at_utc"):
        try:
            age_sec = (now_dt - datetime.fromisoformat(cached["generated_at_utc"])).total_seconds()
            prev_spy = float(cached.get("_spy_pct", spy_pct))
            prev_vix = float(cached.get("_vix_px", vix_px))
            vix_move = abs(vix_px - prev_vix) / max(prev_vix, 1.0) * 100.0
            if age_sec < 3600 and abs(spy_pct - prev_spy) < 1.0 and vix_move < 5.0:
                return cached
        except Exception:
            pass

    if not api_key:
        return cached or {
            "headline": weekly_outlook.get("summary", "סיכום שוק כמותי זמין בטבלת המדדים."),
            "drivers": [],
            "trading_implication": "",
            "model_used": "quant-only",
            "generated_at_utc": now_dt.isoformat(),
        }

    prompt = {
        "market_indices": market_indices,
        "sector_performance_pct": sector_perf,
        "macro_indicators": macro_data,
        "next_fomc_date": next_fomc,
        "days_to_fomc": days_to_fomc,
        "weekly_spy_outlook": {
            "direction": weekly_outlook.get("direction"),
            "summary": weekly_outlook.get("summary"),
        },
        "instructions": (
            "You are a senior US equity & options strategist writing a concise Hebrew briefing for a weekly Spreads trader. "
            "Return ONLY valid JSON with keys: "
            "headline (1 sharp Hebrew sentence summarizing what is driving US markets today), "
            "drivers (list of 2 short Hebrew bullets with specific index/sector/VIX/FOMC numbers), "
            "trading_implication (1 practical Hebrew sentence on what this market regime means for weekly options/Spreads)."
        ),
    }
    for model_name in ("gemini-flash-latest", "gemini-flash-lite-latest"):
        try:
            parsed, used = _post_gemini_json(api_key, model_name, prompt, temperature=0.15, timeout=25)
            if isinstance(parsed, dict) and parsed.get("headline"):
                brief = {
                    "headline": str(parsed.get("headline", "")).strip(),
                    "drivers": [str(d).strip() for d in (parsed.get("drivers") or [])[:3] if str(d).strip()],
                    "trading_implication": str(parsed.get("trading_implication", "")).strip(),
                    "model_used": used,
                    "generated_at_utc": now_dt.isoformat(),
                    "_spy_pct": spy_pct,
                    "_vix_px": vix_px,
                }
                cache["market_brief"] = brief
                return brief
        except Exception:
            continue
    return cached or {
        "headline": weekly_outlook.get("summary", "נתוני שוק מעודכנים."),
        "drivers": [],
        "trading_implication": "",
        "model_used": "fallback",
        "generated_at_utc": now_dt.isoformat(),
    }


def _check_invalidation_breach(price: float, ext_price: float, prev_brief: dict[str, Any] | None) -> bool:
    if not isinstance(prev_brief, dict):
        return False
    inv_px = prev_brief.get("invalidation_price")
    inv_dir = prev_brief.get("invalidation_direction")
    if inv_px is None or inv_dir not in ("above", "below"):
        return False
    try:
        lvl = float(inv_px)
    except Exception:
        return False
    ref_px = ext_price if ext_price and ext_price > 0 else price
    if inv_dir == "above" and (price >= lvl or ref_px >= lvl):
        return True
    if inv_dir == "below" and (price <= lvl or ref_px <= lvl):
        return True
    return False


def run_chief_trend_verifier_agent(
    api_key: str,
    symbol: str,
    price_move: dict[str, Any],
    tech: dict[str, Any],
    hourly_ctx: dict[str, Any],
    swing: dict[str, Any],
    options: dict[str, Any],
    news_translated: list[dict[str, Any]],
    sec_filings: list[dict[str, Any]],
    market_brief: dict[str, Any],
    base_forecast: dict[str, Any],
    prev_stock: dict[str, Any] | None,
    paper_lessons: dict[str, Any] | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """
    Agent 3 (Chief Trend Verifier & Summarizer):
    Cross-checks the initial forecast against Pre-Market, technical levels, options, news, and market brief.
    Produces sharp Bull vs Bear arguments, exact Invalidation price, and sanity checks.
    Runs hourly, on triggers/strong moves, or when invalidation level is crossed.
    """
    px = float(price_move.get("price", 0.0))
    sup = tech.get("support_20bar", px)
    res = tech.get("resistance_20bar", px)
    if dry_run:
        cat = (base_forecast.get("expiration_forecast") or {}).get("category") or base_forecast.get("category", "דשדוש")
        is_bear = "ירידה" in cat
        inv_px = round(float(res), 2) if is_bear else round(float(sup), 2)
        return {
            "bottom_line": f"עד הפקיעה הקרובה המגמה המרכזית היא {cat}, עם תמיכה ב-${sup} והתנגדות ב-${res}.",
            "bull_case": f"פריצה ושמירה מעל ${res} עם יחס נפח {tech.get('volume_ratio_20', 1.0)}x יכולות להוביל להמשך עליות.",
            "bear_case": f"לחץ מתחת ל-EMA20 (${hourly_ctx.get('ema20_1h', px)}) ו-VIX מוגבר עלולים למשוך חזרה לכיוון ${sup}.",
            "invalidation": f"סגירה יציבה {'מעל' if is_bear else 'מתחת ל-'}${inv_px} מבטלת את תרחיש ה{cat}.",
            "invalidation_price": inv_px,
            "invalidation_direction": "above" if is_bear else "below",
            "sanity_check": "",
            "model_used": "dry-run",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    prev_brief = (prev_stock or {}).get("trend_brief") or {}
    now_dt = datetime.now(timezone.utc)
    invalidation_broken = _check_invalidation_breach(
        px, float(price_move.get("extended_hours_price", px)), prev_brief
    )
    strong_move = abs(float(price_move.get("daily_change_pct", 0.0))) >= 1.5 or abs(float(price_move.get("extended_hours_pct", 0.0))) >= 1.5
    has_triggers = bool(tech.get("triggers") or options.get("unusual"))

    if not force and not invalidation_broken and not strong_move and not has_triggers and prev_brief.get("bottom_line") and prev_brief.get("generated_at_utc"):
        try:
            age_sec = (now_dt - datetime.fromisoformat(prev_brief["generated_at_utc"])).total_seconds()
            if age_sec < 3600:
                return prev_brief
        except Exception:
            pass

    if not api_key:
        return prev_brief or {
            "bottom_line": (base_forecast.get("expiration_forecast") or {}).get("reasoning", base_forecast.get("reasoning", "")),
            "bull_case": f"שמירה מעל תמיכת ${sup} ופריצת התנגדות ${res}.",
            "bear_case": f"שבירת תמיכת ${sup} תגביר לחץ מכירות.",
            "invalidation": f"חציית רמת ${res} או ${sup} משנה את המבנה הטכני.",
            "invalidation_price": None,
            "invalidation_direction": None,
            "sanity_check": "",
            "model_used": "quant-only",
            "generated_at_utc": now_dt.isoformat(),
        }

    prompt = {
        "symbol": symbol,
        "price_and_session": price_move,
        "technical_snapshot": tech,
        "hourly_structure": hourly_ctx,
        "daily_swing": swing,
        "options_summary": {
            "nearest_expiration": options.get("expiration"),
            "maxPain": options.get("maxPain"),
            "pc": options.get("pc"),
            "iv": options.get("iv"),
            "implied": options.get("implied"),
            "unusual": options.get("unusual"),
        },
        "translated_news": [{"headline_he": n.get("headline_he"), "sentiment": n.get("sentiment")} for n in news_translated],
        "sec_filings": sec_filings,
        "market_brief": market_brief,
        "initial_forecast": {
            "today_category": base_forecast.get("category"),
            "expiration_forecast": base_forecast.get("expiration_forecast"),
        },
        "paper_trading_lessons": paper_lessons,
        "invalidation_previously_broken": invalidation_broken,
        "instructions": (
            "You are the Chief Research Verifier reviewing the initial forecast for a weekly Spreads trader. "
            "Check for contradictions (e.g., if Pre-Market is up +1.7% while initial forecast says 'ירידה', clarify clearly whether this is a minor bounce below resistance or a real trend reversal). "
            "Return ONLY valid JSON with keys: "
            "bottom_line (1-2 sharp Hebrew sentences explaining the true trend until expiration and why), "
            "bull_case (1 concrete Hebrew sentence with exact price/indicator numbers supporting upside), "
            "bear_case (1 concrete Hebrew sentence with exact price/indicator numbers supporting downside), "
            "invalidation (1 concrete Hebrew sentence naming the exact price level that invalidates the main trend), "
            "invalidation_price (float price level, e.g. 133.50), "
            "invalidation_direction ('above' if bearish trend breaks above that price, 'below' if bullish trend breaks below that price), "
            "sanity_check (1 short Hebrew note ONLY if there is tension between Pre-Market/intraday move and the expiration trend, otherwise empty string '')."
        ),
    }
    for model_name in ("gemini-flash-latest", "gemini-flash-lite-latest"):
        try:
            parsed, used = _post_gemini_json(api_key, model_name, prompt, temperature=0.1, timeout=30)
            if isinstance(parsed, dict) and parsed.get("bottom_line"):
                inv_px = parsed.get("invalidation_price")
                try:
                    inv_px = round(float(inv_px), 2) if inv_px is not None else None
                except Exception:
                    inv_px = None
                inv_dir = parsed.get("invalidation_direction")
                if inv_dir not in ("above", "below"):
                    inv_dir = None
                return {
                    "bottom_line": str(parsed.get("bottom_line", "")).strip(),
                    "bull_case": str(parsed.get("bull_case", "")).strip(),
                    "bear_case": str(parsed.get("bear_case", "")).strip(),
                    "invalidation": str(parsed.get("invalidation", "")).strip(),
                    "invalidation_price": inv_px,
                    "invalidation_direction": inv_dir,
                    "sanity_check": str(parsed.get("sanity_check", "")).strip(),
                    "model_used": used,
                    "generated_at_utc": now_dt.isoformat(),
                    "_invalidation_broken": invalidation_broken,
                }
        except Exception:
            continue
    return prev_brief or {
        "bottom_line": (base_forecast.get("expiration_forecast") or {}).get("reasoning", ""),
        "bull_case": f"שמירה מעל תמיכת ${sup}.",
        "bear_case": f"שבירת תמיכת ${sup}.",
        "invalidation": f"חציית רמת ${res} או ${sup}.",
        "invalidation_price": None,
        "invalidation_direction": None,
        "sanity_check": "",
        "model_used": "fallback",
        "generated_at_utc": now_dt.isoformat(),
    }


def call_gemini_forecast(
    api_key: str,
    symbol: str,
    price_move: dict[str, Any],
    tech_5m: dict[str, Any],
    hourly_ctx: dict[str, Any],
    swing: dict[str, Any],
    options: dict[str, Any],
    news: list[dict[str, Any]],
    sec_filings: list[dict[str, Any]],
    macro: list[dict[str, Any]],
    market_indices: dict[str, Any],
    earnings_date: str | None,
    prev_stock: dict[str, Any] | None,
    calibration_feedback: dict[str, Any] | None,
    high_stakes: bool = False,
) -> dict[str, Any]:
    primary_model = "gemini-flash-latest" if high_stakes else "gemini-flash-lite-latest"
    models_to_try = [primary_model] if primary_model == "gemini-flash-lite-latest" else [primary_model, "gemini-flash-lite-latest"]
    prev_summary = None
    if prev_stock:
        prev_summary = {
            "previous_today_category": prev_stock.get("category"),
            "previous_expiration_category": (prev_stock.get("expiration_forecast") or {}).get("category"),
        }

    prompt = {
        "symbol": symbol,
        "price_and_session_move": price_move,
        "previous_forecast": prev_summary,
        "historical_calibration_feedback": calibration_feedback,
        "hourly_structure_for_eod": hourly_ctx,
        "intraday_5m_triggers": tech_5m,
        "daily_swing_for_expiration": swing,
        "options_chain": options,
        "expiration_dates_required": [e.get("expiration") for e in (options.get("weekly_expirations") or []) if e.get("expiration")],
        "upcoming_earnings": earnings_date,
        "recent_news": news,
        "sec_edgar_filings": sec_filings,
        "macro_context": macro,
        "market_indices": market_indices,
        "instructions": (
            "Provide a STABLE, decisive forecast in Hebrew across TWO horizons: "
            "(1) End-of-Day (based primarily on hourly_structure_for_eod, NOT 5m noise), and "
            f"(2) Until nearest options expiration ({options.get('expiration', 'קרובה')}, based ONLY on daily_swing_for_expiration, options_chain, news, sec_edgar_filings, macro — IGNORE 5m intraday dips if the multi-day/expiration outlook remains intact). "
            "DIRECTIONAL ACCURACY RULE: Never default to 'דשדוש' when price_and_session_move shows a clear move (>= 1.5% up or down) or price is trending away from VWAP/EMA20_1h — classify accurately as 'ירידה'/'ירידה ודשדוש' or 'עלייה'/'עלייה ודשדוש'. Only keep previous_forecast if price action is genuinely flat/range-bound. "
            "Return ONLY valid JSON with keys: "
            "category (one of: 'עלייה', 'עלייה ודשדוש', 'דשדוש', 'ירידה ודשדוש', 'ירידה', 'תנודתי'), "
            "confidence (int 0-100), "
            "probs (object with the 6 exact Hebrew category keys ('עלייה', 'עלייה ודשדוש', 'דשדוש', 'ירידה ודשדוש', 'ירידה', 'תנודתי') summing to 100), "
            "target (string e.g. '$148.50 / $154.00'), "
            "reasoning (2 concise Hebrew sentences grounded ONLY in provided facts), "
            "expiration_forecast (object with keys: expiration_date, category, confidence, expected_range, catalysts (2-3 short Hebrew strings), reasoning), "
            "per_expiration_forecasts (REQUIRED object mapping EVERY date in expiration_dates_required to {category, confidence, expected_range, catalysts (2 short Hebrew strings), reasoning (2 Hebrew sentences synthesizing news, SEC filings, market_indices, FOMC/macro, daily_swing, AND that date's options)} — do NOT contradict news/sentiment just because Max Pain is higher/lower)."
        ),
    }
    body = {
        "contents": [{"parts": [{"text": json.dumps(prompt, ensure_ascii=False)}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }
    last_err: Exception | None = None
    for model_name in models_to_try:
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent"
            )
            resp = requests.post(
                url,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json=body,
                timeout=35,
            )
            resp.raise_for_status()
            payload = resp.json()
            if "usageMetadata" in payload:
                record_token_usage(payload["usageMetadata"])
            text = payload["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            parsed["model_used"] = model_name
            return parsed
        except Exception as exc:
            last_err = exc
            continue
    raise last_err or RuntimeError("All Gemini models failed")



def run_options_entry_gemini_batch(
    api_key: str,
    items: list[dict[str, Any]],
    cache: dict[str, Any],
    dry_run: bool = False,
    force: bool = False,
) -> list[dict[str, Any]]:
    """
    Single batched Gemini call (cached 60 min) to summarize entry timing, Limit price, and exit/stop plan for all stocks.
    """
    if dry_run or not api_key or not items:
        return items
    cached = cache.get("options_entry_batch") or {}
    now_dt = datetime.now(timezone.utc)
    if not force and cached.get("generated_at_utc") and isinstance(cached.get("by_symbol"), dict):
        try:
            age_sec = (now_dt - datetime.fromisoformat(cached["generated_at_utc"])).total_seconds()
            if age_sec < 3600:
                by_sym = cached["by_symbol"]
                for it in items:
                    c = by_sym.get(it["symbol"])
                    if isinstance(c, dict):
                        if c.get("ai_summary_he"):
                            it["ai_summary_he"] = c["ai_summary_he"]
                        if c.get("ai_exit_plan_he"):
                            it["ai_exit_plan_he"] = c["ai_exit_plan_he"]
                return items
        except Exception:
            pass

    prompt = {
        "candidates": [
            {
                "symbol": it["symbol"],
                "spot": it["spot"],
                "direction": it["direction"],
                "strike": it["strike"],
                "expiration": it["expiration"],
                "limit_price": it["limit_price"],
                "delta": it["delta"],
                "theta": it["theta"],
                "vwap": it["vwap"],
                "vol_ratio": it["vol_ratio"],
                "entry_score": it["entry_score"],
                "signal": it["signal"],
                "momentum_note": it["momentum_note"],
            }
            for it in items
        ],
        "instructions": (
            "You are an options entry timing advisor. For EACH symbol in candidates, return a concise Hebrew bottom-line entry recommendation "
            "and a concrete take-profit / stop-loss plan. "
            'Return ONLY valid JSON mapping symbol -> {"ai_summary_he": "...", "ai_exit_plan_he": "..."} (max 16 words per field).'
        ),
    }
    try:
        parsed, _ = _post_gemini_json(api_key, "gemini-flash-lite-latest", prompt, temperature=0.1, timeout=25)
        if isinstance(parsed, dict):
            by_sym = {}
            for it in items:
                res = parsed.get(it["symbol"])
                if isinstance(res, dict):
                    if res.get("ai_summary_he"):
                        it["ai_summary_he"] = str(res["ai_summary_he"]).strip()
                    if res.get("ai_exit_plan_he"):
                        it["ai_exit_plan_he"] = str(res["ai_exit_plan_he"]).strip()
                    by_sym[it["symbol"]] = {
                        "ai_summary_he": it["ai_summary_he"],
                        "ai_exit_plan_he": it["ai_exit_plan_he"],
                    }
            cache["options_entry_batch"] = {
                "generated_at_utc": now_dt.isoformat(),
                "by_symbol": by_sym,
            }
    except Exception:
        pass
    return items



def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_obj(v) for v in obj]
    if hasattr(obj, "item") and callable(getattr(obj, "item")):
        try:
            return _sanitize_json_obj(obj.item())
        except Exception:
            return None
    return obj


def run_cycle(
    dry_run: bool = False,
    output_file: str = str(STATE_FILE),
    force_llm: bool = False,
) -> dict[str, Any]:
    load_dotenv()
    finnhub_key = os.getenv("FINNHUB_API_KEY", "").strip()
    fred_key = os.getenv("FRED_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    watchlist = load_watchlist()
    fomc_dates = ["2026-12-09", "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-16", "2027-07-28", "2027-09-15", "2027-10-27", "2027-12-08"]
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    next_fomc = next((d for d in fomc_dates if d >= today_str), fomc_dates[-1])
    days_to_fomc = (datetime.strptime(next_fomc, "%Y-%m-%d") - datetime.strptime(today_str, "%Y-%m-%d")).days

    policy = get_schedule_policy()
    market_indices = fetch_market_indices(dry_run=dry_run)
    sector_perf = fetch_sector_performance(dry_run=dry_run)
    scheduler_logs: list[str] = []
    prev_map = load_previous_stocks_map()
    agent_cache = load_agent_cache()
    forecast_history = load_forecast_history()
    paper_trades = load_paper_trades()
    live_prices_for_eval: dict[str, float] = {}

    macro_data: list[dict[str, Any]] = []
    if not dry_run and fred_key:
        for sid in ("CPIAUCSL", "FEDFUNDS", "UNRATE", "DGS10"):
            try:
                macro_data.append(fetch_fred_series(sid, fred_key))
            except Exception as exc:
                macro_data.append({"series_id": sid, "error": str(exc)})

    weekly_outlook = build_weekly_market_outlook(market_indices, dry_run=dry_run, next_fomc=next_fomc, today_str=today_str)
    market_brief = run_market_strategist_agent(
        gemini_key,
        market_indices,
        sector_perf,
        macro_data,
        next_fomc,
        days_to_fomc,
        weekly_outlook,
        agent_cache,
        dry_run=dry_run,
        force=force_llm,
    )

    stocks_out: list[dict[str, Any]] = []
    alerts_out: list[dict[str, Any]] = []
    options_entry_items: list[dict[str, Any]] = []

    for sym in watchlist:
        prev_stock = prev_map.get(sym)
        if dry_run:
            np.random.seed(abs(hash(sym)) % 1000)
            dates = pd.date_range("2026-12-03 14:30", periods=80, freq="5min", tz="UTC")
            px = 140 + np.cumsum(np.random.randn(80) * 0.4)
            df_5m = pd.DataFrame(
                {
                    "TimeStamp": dates,
                    "Open": px - 0.1,
                    "High": px + 0.3,
                    "Low": px - 0.3,
                    "Close": px,
                    "TotalVolume": np.random.randint(15_000, 60_000, size=80),
                }
            )
            mkt = {
                "symbol": sym,
                "name": f"{sym} (Dry Run)",
                "df_5m": df_5m,
                "hourly_ctx": {"ema20_1h": 139.2, "above_ema20_1h": True, "high_10h": 144.0, "low_10h": 137.0},
                "swing": {"ema20_daily": 139.5, "ema50_daily": 136.0, "high_20d": 148.0, "low_20d": 134.0},
                "earnings_date": None,
                "price": round(float(px[-1]), 2),
                "changePct": 1.25,
                "series": {
                    "5m": [round(float(x), 2) for x in px[-15:]],
                    "1h": [round(float(x), 2) for x in px[-15:]],
                    "1D": [round(float(x), 2) for x in px[-15:]],
                },
                "series_labels": {
                    "5m": [d.strftime("%H:%M") for d in dates[-15:]],
                    "1h": [d.strftime("%d/%m %H:%M") for d in dates[-15:]],
                    "1D": [d.strftime("%d/%m") for d in dates[-15:]],
                },
                "options": {
                    "expiration": "2026-12-11",
                    "expirations": ["2026-12-11", "2026-12-18"],
                    "iv_num": 35.0,
                    "pc": "0.75",
                    "iv": "35.0%",
                    "implied": "±3.8%",
                    "maxPain": "$140.00",
                    "weekly_expirations": [
                        {"expiration": "2026-12-15", "weekday": "יום ג'", "days": 2, "pc": 0.75, "iv": 35.0, "implied_pct": 2.4, "max_pain": 140.0, "bias": "עלייה ודשדוש"},
                        {"expiration": "2026-12-18", "weekday": "יום ו'", "days": 5, "pc": 0.72, "iv": 36.2, "implied_pct": 5.1, "max_pain": 142.0, "bias": "עלייה ודשדוש"},
                    ],
                    "summary": "נתוני סימולציה להרצה יבשה.",
                },
            }
        else:
            try:
                mkt = fetch_yfinance_market_data(sym)
            except Exception as exc:
                alerts_out.append(
                    create_in_app_alert(
                        symbol=sym,
                        alert_type="news",
                        title_he=f"שגיאה בטעינת {sym}",
                        detail_he=str(exc),
                        severity="medium",
                    )
                )
                continue

        tech = compute_technical_snapshot(mkt["df_5m"])
        raw_news = fetch_recent_finnhub_news(sym, finnhub_key, limit=5) if (not dry_run and finnhub_key) else []
        news = run_news_agent(gemini_key, raw_news, agent_cache, dry_run=dry_run)
        sec_filings = fetch_sec_filings(sym, limit=3) if not dry_run else []

        invoke_llm, reason = _GUARD.should_call_llm(
            sym, tech.get("triggers", []), tech, scheduled_due=force_llm
        )
        now_hm = datetime.now().strftime("%H:%M")
        if not dry_run and gemini_key and (invoke_llm or force_llm):
            scheduler_logs.append(f"[{now_hm}] {sym}: מחיר ${mkt['price']} | הפעלת Gemini ({reason})")
        else:
            scheduler_logs.append(f"[{now_hm}] {sym}: מחיר ${mkt['price']} | בדיקה כמותית בלבד ({reason})")

        exp_date = mkt["options"].get("expiration", "קרובה")
        forecast: dict[str, Any] = {
            "category": prev_stock.get("category", "דשדוש") if prev_stock else "דשדוש",
            "confidence": prev_stock.get("confidence", 60) if prev_stock else 60,
            "probs": prev_stock.get("probs") if prev_stock else {"עלייה": 20, "עלייה ודשדוש": 25, "דשדוש": 35, "ירידה ודשדוש": 12, "ירידה": 8},
            "target": prev_stock.get("target") if prev_stock else f"${tech.get('resistance_20bar', mkt['price'])}",
            "reasoning": prev_stock.get("reasoning") if prev_stock else f"מצב כמותי: RSI {tech.get('rsi_14')} ויחס נפח {tech.get('volume_ratio_20')}x ({reason}).",
            "expiration_forecast": prev_stock.get("expiration_forecast") if prev_stock else {
                "expiration_date": exp_date,
                "category": "דשדוש",
                "confidence": 60,
                "expected_range": f"${tech.get('support_20bar')} – ${tech.get('resistance_20bar')}",
                "catalysts": [f"Max Pain: {mkt['options'].get('maxPain')}", f"טווח אופציות: {mkt['options'].get('implied')}"],
                "reasoning": f"תחזית כמותית עד פקיעת {exp_date} על בסיס Max Pain ורמות טכניות.",
            },
        }
        live_prices_for_eval[sym] = mkt["price"]
        calib_fb = build_calibration_feedback(forecast_history, sym)
        if not dry_run and gemini_key and (invoke_llm or force_llm):
            try:
                price_move = {
                    "price": mkt["price"],
                    "daily_change_pct": mkt["changePct"],
                    "extended_hours_price": mkt.get("extPrice", mkt["price"]),
                    "extended_hours_pct": mkt.get("extPct", 0.0),
                }
                forecast = call_gemini_forecast(
                    gemini_key,
                    sym,
                    price_move,
                    tech,
                    mkt["hourly_ctx"],
                    mkt["swing"],
                    mkt["options"],
                    news,
                    sec_filings,
                    macro_data,
                    market_indices,
                    mkt["earnings_date"],
                    prev_stock,
                    calib_fb,
                    high_stakes=bool(tech.get("triggers") or mkt["options"].get("unusual")),
                )
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                err_code = f"HTTP {status}" if status else type(exc).__name__
                base_reason = re.sub(r"\s*\(עומס זמני ב[־-]Gemini:[^)]*\)", "", str(forecast.get("reasoning", ""))).strip()
                forecast["reasoning"] = f"{base_reason} (עומס זמני ב־Gemini: {err_code})".strip()
            time.sleep(2)

        trend_brief = run_chief_trend_verifier_agent(
            gemini_key,
            sym,
            {
                "price": mkt["price"],
                "daily_change_pct": mkt["changePct"],
                "extended_hours_price": mkt.get("extPrice", mkt["price"]),
                "extended_hours_pct": mkt.get("extPct", 0.0),
            },
            tech,
            mkt["hourly_ctx"],
            mkt["swing"],
            mkt["options"],
            news,
            sec_filings,
            market_brief,
            forecast,
            prev_stock,
            paper_lessons=build_paper_lessons_for_symbol(paper_trades, sym),
            dry_run=dry_run,
            force=force_llm,
        )
        if trend_brief.get("_invalidation_broken"):
            forecast["_invalidation_broken"] = True
        forecast = apply_trend_hysteresis(forecast, prev_stock, tech.get("triggers", []), change_pct=mkt["changePct"], ext_pct=mkt.get("extPct", 0.0))
        per_exp = forecast.get("per_expiration_forecasts") or {}
        top_exp = forecast.get("expiration_forecast") or {}
        for idx_wk, wk_item in enumerate(mkt["options"].get("weekly_expirations", [])):
            edate = wk_item.get("expiration")
            ai_exp = per_exp.get(edate) if isinstance(per_exp, dict) else None
            if isinstance(ai_exp, dict) and ai_exp.get("category"):
                wk_item["bias"] = ai_exp["category"]
                wk_item["ai_confidence"] = ai_exp.get("confidence", 65)
                wk_item["ai_range"] = ai_exp.get("expected_range", "")
                wk_item["ai_catalysts"] = ai_exp.get("catalysts", [])
                wk_item["ai_reasoning"] = ai_exp.get("reasoning", "")
            elif idx_wk == 0 and top_exp.get("category"):
                wk_item["bias"] = top_exp["category"]
                wk_item["ai_confidence"] = top_exp.get("confidence", 65)
                wk_item["ai_range"] = top_exp.get("expected_range", "")
                wk_item["ai_catalysts"] = top_exp.get("catalysts", [])
                wk_item["ai_reasoning"] = top_exp.get("reasoning", "")
            else:
                # Blend AI expiration outlook + FOMC event risk + options implied range (never dry Max Pain alone)
                base_cat = top_exp.get("category") or forecast.get("category", "דשדוש")
                if edate and today_str <= next_fomc <= edate and days_to_fomc <= 4 and base_cat == "דשדוש":
                    base_cat = "תנודתי"
                low_r = round(mkt["price"] * (1 - wk_item.get("implied_pct", 3.0) / 100), 2)
                high_r = round(mkt["price"] * (1 + wk_item.get("implied_pct", 3.0) / 100), 2)
                wk_item["bias"] = base_cat
                wk_item["ai_confidence"] = top_exp.get("confidence", 62)
                wk_item["ai_range"] = f"${low_r} – ${high_r} (±{wk_item.get('implied_pct', 0)}%)"
                wk_item["ai_catalysts"] = top_exp.get("catalysts") or [f"Max Pain: ${wk_item.get('max_pain')}", f"P/C: {wk_item.get('pc')}"]
                wk_item["ai_reasoning"] = (
                    f"{top_exp.get('reasoning', '')} (מותאם לפקיעת {edate}: טווח אופציות ±{wk_item.get('implied_pct', 0)}%, P/C {wk_item.get('pc')})."
                ).strip()
        record_forecast_if_new(forecast_history, sym, mkt["price"], forecast)
        vix_now = float((market_indices.get("VIX") or {}).get("price", 16.0))
        active_paper_trades = open_paper_trades_multi_horizon(
            gemini_key, paper_trades, sym, mkt["price"], forecast, tech, mkt["options"], vix_now,
            paper_lessons=build_paper_lessons_for_symbol(paper_trades, sym), dry_run=dry_run
        )

        if mkt["options"].get("unusual"):
            alerts_out.append(
                create_in_app_alert(
                    symbol=sym,
                    alert_type="options",
                    title_he="פעילות אופציות חריגה (Vol >= 2x OI)",
                    detail_he=", ".join(mkt["options"]["unusual"]),
                    severity="high",
                )
            )
        if tech.get("triggers"):
            alerts_out.append(
                create_in_app_alert(
                    symbol=sym,
                    alert_type="breakout",
                    title_he=f"טריגר כמותי: {', '.join(tech['triggers'])}",
                    detail_he=f"{sym} במחיר ${mkt['price']} | יחס נפח {tech.get('volume_ratio_20')}x",
                    severity="high",
                )
            )

        facts = [
            {
                "fact": n.get("headline_he") or n["headline"],
                "sentiment": n.get("sentiment", "ניטרלי"),
                "source": n.get("source") or "Finnhub",
                "url": n.get("url") or "https://finnhub.io",
                "time": n.get("published_utc") or "",
            }
            for n in news
        ]
        for sf in sec_filings:
            facts.append(
                {
                    "fact": f"דיווח SEC {sf['form']}: {sf['description']}",
                    "source": "SEC EDGAR",
                    "url": sf["url"],
                    "time": sf["date"],
                }
            )
        if not facts:
            facts = [
                {
                    "fact": f"מחיר אחרון ${mkt['price']} | RSI(14): {tech.get('rsi_14')} | תמיכה: ${tech.get('support_20bar')}",
                    "source": "Quant Engine",
                    "url": "https://finance.yahoo.com",
                    "time": tech.get("last_timestamp_utc", ""),
                }
            ]

        opt_entry_item = screen_options_entry(
            sym,
            mkt["price"],
            tech,
            mkt["hourly_ctx"],
            mkt["options"],
            (forecast.get("expiration_forecast") or {}).get("category") or forecast.get("category", "דשדוש"),
            finnhub_key=finnhub_key,
            dry_run=dry_run,
        )
        options_entry_items.append(opt_entry_item)

        stocks_out.append(
            {
                "symbol": sym,
                "name": mkt["name"],
                "price": mkt["price"],
                "changePct": mkt["changePct"],
                "extPct": mkt.get("extPct", 0.0),
                "extPrice": mkt.get("extPrice", mkt["price"]),
                "volRatio": f"{tech.get('volume_ratio_20', 1.0)}x",
                "category": forecast.get("category", "דשדוש"),
                "confidence": forecast.get("confidence", 60),
                "locked_since_utc": forecast.get("locked_since_utc"),
                "support": tech.get("support_20bar", mkt["price"]),
                "resistance": tech.get("resistance_20bar", mkt["price"]),
                "target": forecast.get("target", ""),
                "rsi": tech.get("rsi_14", 50.0),
                "ema20": tech.get("ema_20", mkt["price"]),
                "vwap": tech.get("vwap"),
                "earnings_date": mkt.get("earnings_date"),
                "sector_etf": mkt.get("sector_etf"),
                "ema50_daily": (mkt.get("swing") or {}).get("ema50_daily"),
                "probs": forecast.get("probs", {}),
                "model_used": forecast.get("model_used", "quant-only"),
                "reasoning": forecast.get("reasoning", ""),
                "expiration_forecast": forecast.get("expiration_forecast", {}),
                "trend_brief": trend_brief,
                "active_paper_trade": active_paper_trades[0] if active_paper_trades else None,
                "active_paper_trades": active_paper_trades,
                "risk_manager": compute_risk_manager(
                    sym,
                    mkt["price"],
                    tech,
                    mkt["options"],
                    next_fomc,
                    days_to_fomc,
                    mkt.get("earnings_date"),
                    float((market_indices.get("VIX") or {}).get("price", 16.0)),
                ),
                "event_risk": (
                    f"⚠️ שים לב: החלטת ריבית הפד ({next_fomc}) מתקיימת לפני פקיעת {exp_date} ועלולה לייצר תנודתיות חדה."
                    if (exp_date and exp_date != "קרובה" and today_str <= next_fomc <= exp_date)
                    else None
                ),
                "options": mkt["options"],
                "facts": facts,
                "series": mkt["series"],
                "series_labels": mkt.get("series_labels", {}),
            }
        )

    token_usage = load_today_token_usage()
    _, backtest_summary = evaluate_forecast_history(forecast_history, live_prices_for_eval)
    paper_trades, paper_summary = evaluate_paper_trades(
        paper_trades, live_prices_for_eval, gemini_key, dry_run=dry_run
    )


    prov_mode, prov_label = get_provider_mode()
    options_entry_items = run_options_entry_gemini_batch(
        gemini_key, options_entry_items, agent_cache, dry_run=dry_run, force=force_llm
    )
    save_agent_cache(agent_cache)
    state = {
        "options_entry": {
            "mode": prov_mode,
            "provider_label": prov_label,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "items": options_entry_items,
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "session_policy": policy.session_name,
        "token_usage": token_usage,
        "backtest": backtest_summary,
        "paper_trading": paper_summary,
        "_paper_trades_raw": paper_trades[-150:],
        "market_context": market_indices,
        "market_brief": market_brief,
        "weekly_market_outlook": weekly_outlook,
        "_agent_cache": agent_cache,
        "sector_performance": sector_perf,
        "scheduler_logs": scheduler_logs,
        "next_fomc": {"date": next_fomc, "days_remaining": days_to_fomc},
        "macro": macro_data,
        "stocks": stocks_out,
        "alerts": alerts_out,
    }
    raw_json = json.dumps(_sanitize_json_obj(state), ensure_ascii=False, indent=2, allow_nan=False)
    raw_json = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[REDACTED]", raw_json)
    raw_json = re.sub(r'([?&](?:key|token|api_key)=)[^&\s"\x27]+', r'\1[REDACTED]', raw_json)
    with _STATE_LOCK:
        Path(output_file).write_text(raw_json, encoding="utf-8")
    return state


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            if not DASHBOARD_HTML.exists():
                self.send_error(404, "stock_agent_dashboard.html not found")
                return
            html = DASHBOARD_HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if self.path == "/api/state":
            with _STATE_LOCK:
                if STATE_FILE.exists():
                    data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                else:
                    data = {"stocks": [], "alerts": []}
            self._send_json(200, data)
            return

        self.send_error(404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "invalid_json"})
            return

        if self.path == "/api/watchlist":
            sym = str(body.get("symbol", "")).strip().upper()
            if not sym or len(sym) > 8:
                self._send_json(400, {"error": "invalid_symbol"})
                return
            wl = load_watchlist()
            if sym not in wl:
                wl.insert(0, sym)
                save_watchlist(wl)
            state = run_cycle(dry_run=False, force_llm=True)
            self._send_json(200, state)
            return

        if self.path == "/api/refresh":
            state = run_cycle(dry_run=False, force_llm=True)
            self._send_json(200, state)
            return

        if self.path == "/api/ask":
            question = str(body.get("question", "")).strip()
            stock_ctx = body.get("stock_context") or {}
            if not question:
                self._send_json(400, {"error": "empty_question"})
                return
            load_dotenv()
            gem_key = os.getenv("GEMINI_API_KEY", "").strip()
            if not gem_key:
                self._send_json(400, {"error": "GEMINI_API_KEY missing in .env"})
                return
            try:
                url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-lite-latest:generateContent"
                sys_prompt = (
                    "You are QuantPulse AI & Risk Manager. Answer the user's question in clear, concise Hebrew "
                    "based ONLY on the live stock/options/risk context provided. Never invent numbers or guarantee profits. "
                    "Include risk caveats if relevant.\nContext:\n"
                    + json.dumps(stock_ctx, ensure_ascii=False)
                    + f"\nQuestion: {question}"
                )
                r = requests.post(
                    url,
                    headers={"x-goog-api-key": gem_key, "Content-Type": "application/json"},
                    json={"contents": [{"parts": [{"text": sys_prompt}]}], "generationConfig": {"temperature": 0.2}},
                    timeout=30,
                )
                r.raise_for_status()
                pl = r.json()
                if "usageMetadata" in pl:
                    record_token_usage(pl["usageMetadata"])
                ans = pl["candidates"][0]["content"]["parts"][0]["text"]
                self._send_json(200, {"answer": ans})
            except Exception as exc:
                self._send_json(500, {"error": type(exc).__name__})
            return

        self.send_error(404)


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def background_loop() -> None:
    last_llm_ts = 0.0
    while True:
        policy = get_schedule_policy()
        if not policy.poll_prices:
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] Market closed ({policy.session_name}) — "
                f"0 tokens / idle standby. Next check in {policy.quant_interval_min}m."
            )
            time.sleep(policy.quant_interval_min * 60)
            continue

        now = time.time()
        llm_due = policy.run_llm and ((now - last_llm_ts) >= (policy.llm_interval_min * 60))
        try:
            state = run_cycle(dry_run=False, force_llm=llm_due)
            if llm_due:
                last_llm_ts = now
            tu = state.get("token_usage", {})
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] Updated {len(state['stocks'])} stocks "
                f"| Today Tokens: {tu.get('total_tokens', 0):,} ({tu.get('calls', 0)} calls) "
                f"| session={policy.session_name}, next in {policy.quant_interval_min}m"
            )
        except Exception as exc:
            print(f"[Loop Error] {exc}")
        time.sleep(policy.quant_interval_min * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Test pipeline offline without API keys")
    parser.add_argument("--serve", action="store_true", help="Run local web server + 24/5 adaptive loop")
    parser.add_argument("--lan", action="store_true", help="Allow phone access on the same Wi-Fi (0.0.0.0)")
    parser.add_argument("--port", type=int, default=8765, help="Server port (default: 8765)")
    parser.add_argument("--respect-schedule", action="store_true", help="Exit cleanly with 0 tokens if US market is closed")
    parser.add_argument("--out", default=str(STATE_FILE), help="Output JSON path for dashboard")
    args = parser.parse_args()

    if args.serve:
        print("Starting QuantPulse AI local server...")
        init_policy = get_schedule_policy()
        if init_policy.poll_prices or not STATE_FILE.exists():
            run_cycle(dry_run=False, force_llm=True)
        else:
            print(
                "Market is currently closed (weekend/overnight/holiday) — "
                "serving saved dashboard_state.json with 0 tokens until market opens."
            )
        threading.Thread(target=background_loop, daemon=True).start()
        host = "0.0.0.0" if args.lan else "127.0.0.1"
        local_url = f"http://127.0.0.1:{args.port}"
        print(f"Desktop Dashboard: {local_url}")
        if args.lan:
            print(f"Phone Dashboard (same Wi-Fi): http://{get_lan_ip()}:{args.port}")
        print("(Press Ctrl+C to stop)")
        webbrowser.open(local_url)
        ThreadingHTTPServer((host, args.port), DashboardHandler).serve_forever()
    else:
        if args.respect_schedule:
            pol = get_schedule_policy()
            if not pol.poll_prices:
                print(f"Market closed ({pol.session_name}) - skipping run with 0 tokens.")
                raise SystemExit(0)
        result = run_cycle(dry_run=args.dry_run, output_file=args.out, force_llm=True)
        print(f"Saved {len(result['stocks'])} stocks and {len(result['alerts'])} alerts to {args.out}")