"""Paper ledger: realize last night's cards against the next session's bar.

Not a broker. Three HKD books (shared / sector / stock) plus a buy-and-hold
VOO book, each starting at the same capital.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from trendline.config import (
    ARTIFACT_DIR,
    CARDS_SECTOR_PATH,
    CARDS_SHARED_PATH,
    CARDS_STOCK_PATH,
    LEDGER_PATH,
    PAPER_BROKER,
    PAPER_DAILY_RISK_FRAC,
    PAPER_FAMILY,
    PAPER_FX_HKD_PER_USD,
    PAPER_GROSS_FRAC,
    PAPER_MAX_NAME_FRAC,
    PAPER_MAX_NAME_RISK,
    PAPER_MAX_POSITIONS,
    PAPER_BENCHMARK_START,
    PAPER_BENCHMARK_TICKER,
    PAPER_MIN_NOTIONAL_USD,
    PAPER_MAX_MAE_RANK,
    PAPER_PLAN_HISTORY_DAYS,
    PAPER_STARTING_HKD,
)
from trendline.data.intraday import fetch_rth_5m
from trendline.data.store import load_ohlcv
from trendline.ibkr_fees import roundtrip_fees
from trendline.range_touch import FillResult, fill_fade_bars

FAMILY_PATHS = {
    "shared": CARDS_SHARED_PATH,
    "sector": CARDS_SECTOR_PATH,
    "stock": CARDS_STOCK_PATH,
}


def _empty_family() -> dict:
    return {
        "n_signals": 0,
        "n_fills": 0,
        "n_miss": 0,
        "n_wins": 0,
        "n_forecast": 0,
        "abs_high": 0.0,
        "abs_low": 0.0,
        "abs_close": 0.0,
        "starting_equity_hkd": PAPER_STARTING_HKD,
        "equity_hkd": PAPER_STARTING_HKD,
        "cash_hkd": PAPER_STARTING_HKD,
        "pnl_hkd": 0.0,
    }


def _empty_benchmark() -> dict:
    return {
        "ticker": PAPER_BENCHMARK_TICKER,
        "starting_equity_hkd": PAPER_STARTING_HKD,
        "equity_hkd": PAPER_STARTING_HKD,
        "pnl_hkd": 0.0,
        "shares": 0,
        "cash_usd": 0.0,
        "entry_px": None,
        "entry_session": None,
        "entry_kind": "open",
        "start_session": PAPER_BENCHMARK_START,
        "last_px": None,
        "last_session": None,
        "missing_sessions": 0,
    }


def new_ledger() -> dict:
    return {
        "account": {
            "name": "Kk paper",
            "started": "2026-09-13",
            "disclaimer": "模擬戶口。按當日權益分倉（唔係開戶本金）；支出不可超過當日權益。即日平倉。",
            "starting_equity_hkd": PAPER_STARTING_HKD,
            "fx_hkd_per_usd": PAPER_FX_HKD_PER_USD,
            "broker": PAPER_BROKER,
            "traded_families": list(FAMILY_PATHS),
            "max_positions": PAPER_MAX_POSITIONS,
            "daily_risk_frac": PAPER_DAILY_RISK_FRAC,
            "max_name_risk": PAPER_MAX_NAME_RISK,
            "max_name_frac": PAPER_MAX_NAME_FRAC,
            "min_notional_usd": PAPER_MIN_NOTIONAL_USD,
            "max_mae_rank": PAPER_MAX_MAE_RANK,
        },
        "realized_asofs": [],
        "families": {fam: _empty_family() for fam in FAMILY_PATHS},
        "benchmark": _empty_benchmark(),
        "fills": [],
        "days": [],
        "updated_at_utc": None,
    }


def _ensure_books(ledger: dict) -> dict:
    """Upgrade a single-book ledger to three equal-start books (no fills yet / reset books)."""
    if not ledger.get("families"):
        ledger["families"] = {fam: _empty_family() for fam in FAMILY_PATHS}
    for fam in FAMILY_PATHS:
        book = ledger["families"].setdefault(fam, _empty_family())
        for k, v in _empty_family().items():
            book.setdefault(k, v)
        # Same starting line: if this book never traded, pin equity to the shared start.
        if not ledger.get("fills"):
            book["starting_equity_hkd"] = PAPER_STARTING_HKD
            book["equity_hkd"] = PAPER_STARTING_HKD
            book["cash_hkd"] = PAPER_STARTING_HKD
            book["pnl_hkd"] = 0.0
    acct = ledger.setdefault("account", {})
    acct["traded_families"] = list(FAMILY_PATHS)
    acct["starting_equity_hkd"] = PAPER_STARTING_HKD
    acct["broker"] = PAPER_BROKER
    acct["daily_risk_frac"] = PAPER_DAILY_RISK_FRAC
    acct["max_name_risk"] = PAPER_MAX_NAME_RISK
    acct["max_mae_rank"] = PAPER_MAX_MAE_RANK
    acct.pop("min_dvol_rank", None)
    acct["min_notional_usd"] = PAPER_MIN_NOTIONAL_USD
    acct.pop("traded_family", None)
    acct.pop("equity_hkd", None)
    acct.pop("cash_hkd", None)
    acct.pop("fee_usd_per_order", None)
    acct.pop("orders_per_roundtrip", None)
    bench = ledger.setdefault("benchmark", _empty_benchmark())
    for k, v in _empty_benchmark().items():
        bench.setdefault(k, v)
    bench["ticker"] = PAPER_BENCHMARK_TICKER
    if not bench.get("shares") and not ledger.get("fills"):
        bench["starting_equity_hkd"] = PAPER_STARTING_HKD
        bench["equity_hkd"] = PAPER_STARTING_HKD
        bench["pnl_hkd"] = 0.0
    return ledger


def load_ledger(path: Path | None = None) -> dict:
    path = Path(path or LEDGER_PATH)
    if not path.exists():
        return new_ledger()
    return _ensure_books(json.loads(path.read_text(encoding="utf-8")))


def _prune_plan_history(ledger: dict) -> dict:
    """Keep planned snapshots only on the last N realized days."""
    days = ledger.get("days") or []
    keep = set(id(d) for d in days[-int(PAPER_PLAN_HISTORY_DAYS) :])
    for day in days:
        if id(day) in keep:
            continue
        for rec in (day.get("families") or {}).values():
            if isinstance(rec, dict):
                rec.pop("planned", None)
    return ledger


def save_ledger(ledger: dict, path: Path | None = None) -> Path:
    path = Path(path or LEDGER_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    _prune_plan_history(ledger)
    path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _read_cards(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _session_px(ohlcv: pd.DataFrame, ticker: str, session: str, field: str = "close") -> float | None:
    sess = pd.Timestamp(session).tz_localize(None).normalize()
    g = ohlcv[(ohlcv["ticker"] == ticker) & (pd.to_datetime(ohlcv["date"]).dt.tz_localize(None).dt.normalize() == sess)]
    if g.empty:
        return None
    px = g.sort_values("date").iloc[-1].get(field)
    if px is None or (isinstance(px, float) and pd.isna(px)):
        return None
    px = float(px)
    return px if px > 0 else None


def _session_close(ohlcv: pd.DataFrame, ticker: str, session: str) -> float | None:
    return _session_px(ohlcv, ticker, session, "close")


def _px_on_or_after(ohlcv: pd.DataFrame, ticker: str, start: str, field: str) -> tuple[str, float] | None:
    """First daily ``field`` on or after ``start`` (inclusive)."""
    start_ts = pd.Timestamp(start).tz_localize(None).normalize()
    g = ohlcv[ohlcv["ticker"] == ticker].copy()
    if g.empty:
        return None
    g["date"] = pd.to_datetime(g["date"]).dt.tz_localize(None).dt.normalize()
    g = g[g["date"] >= start_ts]
    if field not in g.columns:
        return None
    g = g.dropna(subset=[field])
    if g.empty:
        return None
    row = g.sort_values("date").iloc[0]
    px = float(row[field])
    if px <= 0:
        return None
    return str(pd.Timestamp(row["date"]).date()), px


def _latest_session(ohlcv: pd.DataFrame, ticker: str, start: str) -> str | None:
    start_ts = pd.Timestamp(start).tz_localize(None).normalize()
    g = ohlcv[ohlcv["ticker"] == ticker].copy()
    if g.empty:
        return None
    g["date"] = pd.to_datetime(g["date"]).dt.tz_localize(None).dt.normalize()
    g = g[(g["date"] >= start_ts) & g["close"].notna()]
    if g.empty:
        return None
    return str(g["date"].max().date())


def _mark_benchmark(ledger: dict, ohlcv: pd.DataFrame, session: str, fx: float) -> dict:
    """One VOO buy at PAPER_BENCHMARK_START open; later sessions only mark to close."""
    b = ledger.setdefault("benchmark", _empty_benchmark())
    ticker = b.get("ticker") or PAPER_BENCHMARK_TICKER
    start = b.get("start_session") or PAPER_BENCHMARK_START
    if pd.Timestamp(session) < pd.Timestamp(start):
        return b
    mark_px = _session_close(ohlcv, ticker, session)
    if mark_px is None:
        b["missing_sessions"] = int(b.get("missing_sessions") or 0) + 1
        return b
    if not b.get("shares"):
        bought = _px_on_or_after(ohlcv, ticker, start, "open") or _px_on_or_after(ohlcv, ticker, start, "close")
        if bought is None:
            b["missing_sessions"] = int(b.get("missing_sessions") or 0) + 1
            return b
        entry_session, entry_px = bought
        usd = float(b.get("starting_equity_hkd") or PAPER_STARTING_HKD) / fx
        shares = math.floor(usd / entry_px)
        if shares < 1:
            return b
        b["shares"] = int(shares)
        b["cash_usd"] = usd - shares * entry_px
        b["entry_px"] = entry_px
        b["entry_session"] = entry_session
        b["entry_kind"] = "open"
        b["start_session"] = start
    nav_usd = float(b["shares"]) * mark_px + float(b.get("cash_usd") or 0)
    b["last_px"] = mark_px
    b["last_session"] = session
    b["equity_hkd"] = nav_usd * fx
    b["pnl_hkd"] = float(b["equity_hkd"]) - float(b.get("starting_equity_hkd") or PAPER_STARTING_HKD)
    return b


def sync_benchmark(ledger: dict, ohlcv: pd.DataFrame | None = None, fx: float | None = None) -> dict:
    """Fill VOO even when fade realize is skipped (already-realized asof / no next bar)."""
    ledger = _ensure_books(ledger)
    ohlcv = load_ohlcv() if ohlcv is None else ohlcv
    if ohlcv is None or ohlcv.empty:
        return ledger
    ohlcv = ohlcv.copy()
    ohlcv["date"] = pd.to_datetime(ohlcv["date"])
    fx = float(fx if fx is not None else ledger["account"].get("fx_hkd_per_usd") or PAPER_FX_HKD_PER_USD)
    ticker = (ledger.get("benchmark") or {}).get("ticker") or PAPER_BENCHMARK_TICKER
    start = (ledger.get("benchmark") or {}).get("start_session") or PAPER_BENCHMARK_START
    latest = _latest_session(ohlcv, ticker, start)
    if latest is None:
        return ledger
    _mark_benchmark(ledger, ohlcv, latest, fx)
    b = ledger["benchmark"]
    if b.get("shares"):
        for day in ledger.get("days") or []:
            sess = day.get("session")
            if not sess:
                continue
            px = _session_close(ohlcv, ticker, sess)
            if px is None:
                continue
            nav = float(b["shares"]) * px + float(b.get("cash_usd") or 0)
            eq = nav * fx
            day.setdefault("equity_hkd", {})["voo"] = eq
            day["benchmark"] = {
                "ticker": ticker,
                "equity_hkd": eq,
                "pnl_hkd": eq - float(b.get("starting_equity_hkd") or PAPER_STARTING_HKD),
                "shares": b.get("shares"),
                "px": px,
            }
    ledger.setdefault("headlines", {})
    ledger["headlines"]["voo"] = _benchmark_headline(b)
    return ledger


def _benchmark_headline(b: dict) -> dict:
    start = float(b.get("starting_equity_hkd") or PAPER_STARTING_HKD)
    eq = float(b.get("equity_hkd") or start)
    return {
        "ticker": b.get("ticker") or PAPER_BENCHMARK_TICKER,
        "equity_hkd": eq,
        "pnl_hkd": float(b.get("pnl_hkd") or (eq - start)),
        "ret": (eq / start - 1.0) if start else None,
        "shares": int(b.get("shares") or 0),
        "entry_px": b.get("entry_px"),
        "last_px": b.get("last_px"),
    }


def _next_bar(ohlcv: pd.DataFrame, ticker: str, asof: pd.Timestamp) -> pd.Series | None:
    g = ohlcv[(ohlcv["ticker"] == ticker) & (pd.to_datetime(ohlcv["date"]) > asof)]
    if g.empty:
        return None
    return g.sort_values("date").iloc[0]


def _bar_on_session(ohlcv: pd.DataFrame, ticker: str, session: pd.Timestamp | str) -> pd.Series | None:
    """Exact session lookup — never roll forward to a later day."""
    sess = pd.Timestamp(session).normalize()
    g = ohlcv[
        (ohlcv["ticker"] == ticker)
        & (pd.to_datetime(ohlcv["date"]).dt.normalize() == sess)
    ]
    if g.empty:
        return None
    return g.sort_values("date").iloc[0]


def _resolve_exchange_session(
    ohlcv: pd.DataFrame,
    asof: pd.Timestamp,
    tickers: list[str],
) -> str | None:
    """One shared next session for the book.

    Prefer the modal next-bar date across signal tickers (then SPY), so a single
    name listing a holiday make-up day cannot drag the whole book off-session.
    """
    from collections import Counter

    dates: list[str] = []
    for t in tickers:
        if not t:
            continue
        bar = _next_bar(ohlcv, t, asof)
        if bar is not None:
            dates.append(str(pd.Timestamp(bar["date"]).date()))
    if not dates:
        for probe in ("SPY", "VOO"):
            bar = _next_bar(ohlcv, probe, asof)
            if bar is not None:
                return str(pd.Timestamp(bar["date"]).date())
        return None
    return Counter(dates).most_common(1)[0][0]


def _normalize_fx_close(close) -> "pd.Series":
    """Yahoo may return MultiIndex columns → DataFrame; squeeze to a 1-d Series."""
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    if not isinstance(close, pd.Series):
        close = pd.Series(close)
    return close.dropna()


def _refresh_fx(default: float) -> float:
    try:
        import yfinance as yf

        raw = yf.download("HKD=X", period="5d", progress=False, timeout=20)
        if raw is None or raw.empty:
            print(f"WARNING: FX refresh empty; keeping {default}", flush=True)
            return default
        close = _normalize_fx_close(raw["Close"])
        if close.empty:
            print(f"WARNING: FX Close empty after normalize; keeping {default}", flush=True)
            return default
        px = float(close.iloc[-1])
        # Yahoo HKD=X is USD per HKD (~0.13) or HKD per USD depending on symbol.
        # HKD=X is typically HKD per 1 USD ≈ 7.8
        if 6.5 <= px <= 8.5:
            return px
        if 0.10 <= px <= 0.16:
            return 1.0 / px
        print(
            f"WARNING: FX rate {px} out of expected range; keeping {default}",
            flush=True,
        )
    except Exception as exc:
        print(f"WARNING: FX refresh failed ({type(exc).__name__}: {exc}); keeping {default}", flush=True)
        return default
    return default


def _family_headline(fam: dict) -> dict:
    n = int(fam.get("n_forecast") or 0)
    fills = int(fam.get("n_fills") or 0)
    wins = int(fam.get("n_wins") or 0)
    start = float(fam.get("starting_equity_hkd") or PAPER_STARTING_HKD)
    eq = float(fam.get("equity_hkd") or start)
    return {
        "n_signals": fam.get("n_signals", 0),
        "n_fills": fills,
        "n_miss": fam.get("n_miss", 0),
        "hit_rate": (wins / fills) if fills else None,
        "mae_high": (fam["abs_high"] / n) if n else None,
        "mae_low": (fam["abs_low"] / n) if n else None,
        "mae_close": (fam["abs_close"] / n) if n else None,
        "n_forecast": n,
        "equity_hkd": eq,
        "pnl_hkd": eq - start,
        "ret": (eq / start - 1.0) if start else None,
    }


def fade_score(card: dict) -> float:
    """Confidence = fade room back to prior close, in ATR units."""
    try:
        entry = float(card.get("entry_px") or 0)
        prior = float(card.get("prior_close") or 0)
        atr = float(card.get("atr") or 0)
        side = int(card.get("side") or 0)
    except (TypeError, ValueError):
        return 0.0
    if entry <= 0 or prior <= 0 or atr <= 0 or side == 0:
        return 0.0
    room = (prior - entry) if side == 1 else (entry - prior)
    if room <= 0:
        return 0.0
    return room / atr


def _sl_distance(card: dict) -> float:
    try:
        entry = float(card.get("entry_px") or 0)
        sl = float(card.get("sl") or 0)
    except (TypeError, ValueError):
        return 0.0
    if entry <= 0 or sl <= 0:
        return 0.0
    return abs(entry - sl)


def _size_book(ranked: list, equity_usd: float) -> list[dict]:
    """Risk-first: fade-score shares a 5% daily SL budget; name cap = 5% / N."""
    if not ranked or equity_usd <= 0:
        return []
    score_sum = sum(s for s, _ in ranked)
    if score_sum <= 0:
        return []
    viable = []
    for s, c in ranked:
        dist = _sl_distance(c)
        entry = float(c["entry_px"])
        if dist <= 1e-9 or entry <= 0:
            continue
        viable.append((s, c, entry, dist))
    n = len(viable)
    if n < 1:
        return []
    name_cap = float(PAPER_DAILY_RISK_FRAC) / n
    raw = []
    for s, c, entry, dist in viable:
        risk_frac = min(name_cap, PAPER_DAILY_RISK_FRAC * (s / score_sum))
        raw.append((s, c, entry, dist, risk_frac))
    tot = sum(r[-1] for r in raw)
    if tot > PAPER_DAILY_RISK_FRAC + 1e-12 and tot > 0:
        scale = PAPER_DAILY_RISK_FRAC / tot
        raw = [(s, c, e, d, rf * scale) for s, c, e, d, rf in raw]
    out = []
    for s, c, entry, dist, risk_frac in raw:
        risk_usd = equity_usd * risk_frac
        shares = int(math.floor(risk_usd / dist))
        cap_shares = int(math.floor(equity_usd * PAPER_MAX_NAME_FRAC / entry))
        shares = min(shares, cap_shares)
        if shares < 1:
            continue
        notional = shares * entry
        if notional < PAPER_MIN_NOTIONAL_USD:
            continue
        out.append(
            {
                "ticker": c["ticker"],
                "side": int(c["side"]),
                "action": c.get("action"),
                "entry": entry,
                "tp": c.get("tp"),
                "sl": c.get("sl"),
                "shares": shares,
                "notional_usd": notional,
                "weight": notional / equity_usd,
                "risk_frac": shares * dist / equity_usd,
                "score": s,
                "dvol_rank": c.get("dvol_rank"),
                "mae_rank": c.get("mae_rank"),
                "fee_usd": roundtrip_fees(int(c["side"]), shares, entry, float(c.get("tp") or entry))["total"],
            }
        )
    def _spend(rows):
        return sum(float(r["notional_usd"]) + float(r["fee_usd"]) for r in rows)

    # Today's equity only — not the opening HK$500k.
    while len(out) > 1 and _spend(out) > equity_usd + 1e-6:
        out = out[:-1]
    if out and _spend(out) > equity_usd + 1e-6:
        row = out[0]
        entry = float(row["entry"])
        dist = abs(entry - float(row["sl"] or entry))
        budget = max(0.0, equity_usd - float(row["fee_usd"]))
        cap_shares = int(math.floor(budget / entry)) if entry else 0
        row["shares"] = max(0, min(int(row["shares"]), cap_shares))
        if row["shares"] < 1 or row["shares"] * entry < PAPER_MIN_NOTIONAL_USD:
            return []
        row["notional_usd"] = row["shares"] * entry
        row["weight"] = row["notional_usd"] / equity_usd
        row["risk_frac"] = (row["shares"] * dist / equity_usd) if dist else 0.0
        row["fee_usd"] = roundtrip_fees(int(row["side"]), row["shares"], entry, float(row.get("tp") or entry))["total"]
        if _spend(out) > equity_usd + 1e-6:
            return []
    return out


def _plan_snapshot(rows: list[dict] | None) -> list[dict]:
    keep = (
        "ticker",
        "side",
        "action",
        "shares",
        "entry",
        "tp",
        "sl",
        "notional_usd",
        "weight",
        "score",
        "dvol_rank",
        "mae_rank",
    )
    out = []
    for row in rows or []:
        out.append({k: row.get(k) for k in keep})
    return out


def _locked_plan_rows(ledger: dict, family: str, payload: dict | None, equity_hkd: float, fx: float) -> list[dict]:
    """Prefer the nightly open_plan snapshot when it matches this card asof."""
    asof = str((payload or {}).get("asof") or "")
    snap = ledger.get("open_plan") or {}
    snap_asof = str((snap.get("asofs") or {}).get(family) or snap.get("asof") or "")
    rows = ((snap.get("families") or {}).get(family)) or []
    if asof and snap_asof == asof and rows:
        return list(rows)
    return planned_orders(payload, equity_hkd, fx)


def snapshot_open_plan(ledger: dict | None = None) -> dict:
    """Persist the current cards' sized book so the UI can show it after cards rotate."""
    ledger = _ensure_books(ledger or load_ledger())
    fx = float(ledger["account"]["fx_hkd_per_usd"])
    families: dict[str, list] = {}
    asofs: dict[str, str | None] = {}
    for fam, path in FAMILY_PATHS.items():
        cards = _read_cards(path)
        asofs[fam] = cards.get("asof") if cards else None
        eq = float(ledger["families"][fam]["equity_hkd"])
        families[fam] = _plan_snapshot(planned_orders(cards, eq, fx))
    ledger["open_plan"] = {
        "asof": asofs.get("shared") or asofs.get("sector") or asofs.get("stock"),
        "asofs": asofs,
        "families": families,
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    return ledger


def _mae_bookable(card: dict) -> bool:
    """True if MAE rank is unknown (tests) or in the full-S&P MAE top N."""
    raw = card.get("mae_rank")
    if raw in (None, "", 0, "0"):
        return True
    try:
        rank = int(raw)
    except (TypeError, ValueError):
        return True
    if rank < 1:
        return True
    return rank <= int(PAPER_MAX_MAE_RANK)


def planned_orders(cards_payload: dict | None, equity_hkd: float, fx: float) -> list[dict]:
    """Size so a stop costs ~score-weighted share of a 5% daily risk budget."""
    if not cards_payload or fx <= 0:
        return []
    ranked = []
    for c in cards_payload.get("cards") or []:
        if not c.get("side") or not c.get("entry_px"):
            continue
        if not _mae_bookable(c):
            continue
        s = fade_score(c)
        if s > 0 and _sl_distance(c) > 0:
            ranked.append((s, c))
    ranked.sort(key=lambda x: x[0], reverse=True)
    ranked = ranked[:PAPER_MAX_POSITIONS]
    equity_usd = float(equity_hkd) / float(fx)
    while ranked:
        out = _size_book(ranked, equity_usd)
        kept = {r["ticker"] for r in out}
        if kept == {c["ticker"] for _, c in ranked} or (out and len(out) < len(ranked) and sum(r["weight"] for r in out) <= PAPER_GROSS_FRAC + 1e-9):
            return out
        ranked = ranked[:-1]
    return []


def _bars_usable(bars) -> bool:
    if bars is None:
        return False
    try:
        return len(bars) > 0
    except TypeError:
        return False


def _score_card(card: dict, bar: pd.Series, bars=None) -> dict:
    prior = float(card["prior_close"])
    pred = card.get("pred") or {}
    rec = {
        "ticker": card["ticker"],
        "session": str(pd.Timestamp(bar["date"]).date()),
        "actual_high": float(bar["high"]),
        "actual_low": float(bar["low"]),
        "actual_close": float(bar["close"]),
        "err_high": abs(float(bar["high"]) - float((pred.get("high") or {}).get("q50") or prior)),
        "err_low": abs(float(bar["low"]) - float((pred.get("low") or {}).get("q50") or prior)),
        "err_close": abs(float(bar["close"]) - float((pred.get("close") or {}).get("q50") or prior)),
    }
    side = int(card.get("side") or 0)
    rec["side"] = side
    rec["fill"] = None
    rec["fill_source"] = None
    if side and card.get("entry_px"):
        entry = float(card["entry_px"])
        tp = float(card["tp"])
        sl = float(card["sl"])
        if _bars_usable(bars):
            filled = fill_fade_bars(side, entry, tp, sl, bars)
            rec["fill_source"] = "5m"
        else:
            # No 5m: miss. Daily OHLC cannot enforce the 10:00 ET entry cutoff.
            filled = None
            rec["fill_source"] = None
        if filled is None:
            rec["fill"] = "miss"
            rec["entry_ts"] = None
            rec["exit_ts"] = None
        else:
            if not isinstance(filled, FillResult):
                ret, exit_px, reason = filled
                filled = FillResult(float(ret), float(exit_px), str(reason))
            rec["fill"] = filled.reason
            rec["ret"] = float(filled.ret)
            rec["exit"] = float(filled.exit_px)
            # Gap-open fill: resting limit already marketable → use the open.
            if filled.fill_px is not None:
                rec["theoretical_entry"] = entry
                rec["entry"] = float(filled.fill_px)
                rec["gap_open_entry"] = True
            else:
                rec["entry"] = entry
            rec["entry_ts"] = filled.entry_ts
            rec["exit_ts"] = filled.exit_ts
    return rec


def realize_once(
    ledger: dict | None = None,
    ohlcv: pd.DataFrame | None = None,
    bars_by_ticker: dict | None = None,
) -> dict:
    """Score current on-disk cards against the next session in ohlcv. Idempotent per asof.

    Paper fills use America/New_York RTH 5-minute bars only (entry must print
    before 10:00 ET / first 30 minutes). Missing 5m is a miss — no daily OHLC
    fallback. No take-profit; stop-loss kept; gap-open fills at the open.
    Pass ``bars_by_ticker`` to inject bars (tests) and skip Yahoo.
    """
    ledger = ledger or load_ledger()
    ohlcv = load_ohlcv() if ohlcv is None else ohlcv
    ohlcv = ohlcv.copy()
    ohlcv["date"] = pd.to_datetime(ohlcv["date"])

    shared_cards = _read_cards(FAMILY_PATHS["shared"])
    if not shared_cards:
        return ledger
    asof = pd.Timestamp(shared_cards["asof"])
    asof_s = str(asof.date())
    if asof_s in ledger.get("realized_asofs", []):
        return ledger

    # Family cards must share the same asof (one exchange decision date).
    for fam, path in FAMILY_PATHS.items():
        payload = _read_cards(path)
        if not payload:
            continue
        fam_asof = str(pd.Timestamp(payload.get("asof")).date()) if payload.get("asof") else None
        if fam_asof and fam_asof != asof_s:
            print(
                f"WARNING: cards_{fam} asof={fam_asof} != shared asof={asof_s}; "
                "skip realize until families align",
                flush=True,
            )
            return ledger

    probe_tickers: list[str] = []
    for card in shared_cards.get("cards") or []:
        t = card.get("ticker")
        if t:
            probe_tickers.append(t)
        if len(probe_tickers) >= 25:
            break
    session = _resolve_exchange_session(ohlcv, asof, probe_tickers)
    if session is None:
        return ledger

    fx = _refresh_fx(float(ledger["account"].get("fx_hkd_per_usd") or PAPER_FX_HKD_PER_USD))
    ledger["account"]["fx_hkd_per_usd"] = fx
    ledger["account"]["broker"] = PAPER_BROKER
    ledger = _ensure_books(ledger)

    # Collect signal tickers once; fetch 5m for the session (or use inject).
    side_tickers: set[str] = set()
    payloads: dict[str, dict] = {}
    for fam, path in FAMILY_PATHS.items():
        payload = _read_cards(path)
        if not payload:
            continue
        payloads[fam] = payload
        for card in payload.get("cards") or []:
            if int(card.get("side") or 0) and card.get("entry_px"):
                side_tickers.add(card["ticker"])
    if bars_by_ticker is None:
        try:
            bars_by_ticker = fetch_rth_5m(sorted(side_tickers), session) if side_tickers else {}
        except Exception:
            bars_by_ticker = {}

    day = {
        "asof": asof_s,
        "session": session,
        "families": {},
        "equity_hkd": {},
        # Realized daily bar for miss-vs-entry on plan history (no Streamlit OHLCV needed).
        "actuals": {},
    }

    for fam, path in FAMILY_PATHS.items():
        payload = payloads.get(fam) or _read_cards(path)
        if not payload:
            continue
        fam_state = ledger["families"].setdefault(fam, _empty_family())
        equity = float(fam_state.get("equity_hkd") or PAPER_STARTING_HKD)
        plan_rows = _locked_plan_rows(ledger, fam, payload, equity, fx)
        plan = {p["ticker"]: p for p in plan_rows}
        n_sig = n_fill = n_miss = n_win = 0
        abs_h = abs_l = abs_c = 0.0
        n_fc = 0
        book_pnl = 0.0
        book_fills = 0
        for i, card in enumerate(payload.get("cards") or []):
            bar = _bar_on_session(ohlcv, card["ticker"], session)
            if bar is None:
                continue
            bars = (bars_by_ticker or {}).get(card["ticker"])
            scored = _score_card(card, bar, bars=bars)
            day["actuals"].setdefault(
                card["ticker"],
                {
                    "high": scored["actual_high"],
                    "low": scored["actual_low"],
                    "close": scored["actual_close"],
                },
            )
            n_fc += 1
            abs_h += scored["err_high"]
            abs_l += scored["err_low"]
            abs_c += scored["err_close"]
            if scored["side"]:
                n_sig += 1
                if scored.get("fill") == "miss":
                    n_miss += 1
                elif scored.get("fill"):
                    n_fill += 1
                    if scored.get("ret", 0) > 0:
                        n_win += 1

            if card["ticker"] in plan and scored.get("fill") not in (None, "miss"):
                entry = float(scored["entry"])
                shares = int(plan[card["ticker"]]["shares"])
                if shares < 1:
                    continue
                side = scored["side"]
                exit_px = float(scored["exit"])
                fees = roundtrip_fees(side, shares, entry, exit_px)
                fee_rt = float(fees["total"])
                pnl_usd = shares * (exit_px - entry) * side - fee_rt
                pnl_hkd = pnl_usd * fx
                book_pnl += pnl_hkd
                book_fills += 1
                ledger["fills"].append(
                    {
                        "asof": asof_s,
                        "session": session,
                        "family": fam,
                        "ticker": card["ticker"],
                        "side": side,
                        "shares": shares,
                        "entry": entry,
                        "exit": exit_px,
                        "entry_ts": scored.get("entry_ts"),
                        "exit_ts": scored.get("exit_ts"),
                        "reason": scored["fill"],
                        "fill_source": scored.get("fill_source") or "daily",
                        "ret": scored.get("ret"),
                        "fee_usd": fee_rt,
                        "commission_usd": fees["commission"],
                        "regulatory_usd": fees["regulatory"],
                        "pnl_usd": pnl_usd,
                        "pnl_hkd": pnl_hkd,
                        "fx": fx,
                    }
                )

        fam_state["n_signals"] += n_sig
        fam_state["n_fills"] += n_fill
        fam_state["n_miss"] += n_miss
        fam_state["n_wins"] += n_win
        fam_state["n_forecast"] += n_fc
        fam_state["abs_high"] += abs_h
        fam_state["abs_low"] += abs_l
        fam_state["abs_close"] += abs_c
        fam_state["equity_hkd"] = equity + book_pnl
        fam_state["cash_hkd"] = fam_state["equity_hkd"]
        fam_state["pnl_hkd"] = float(fam_state["equity_hkd"]) - float(fam_state.get("starting_equity_hkd") or PAPER_STARTING_HKD)
        day["families"][fam] = {
            "n_signals": n_sig,
            "n_fills": n_fill,
            "n_miss": n_miss,
            "n_wins": n_win,
            "n_forecast": n_fc,
            "paper_fills": book_fills,
            "paper_pnl_hkd": book_pnl,
            "equity_hkd": fam_state["equity_hkd"],
            "mae_high": (abs_h / n_fc) if n_fc else None,
            "mae_low": (abs_l / n_fc) if n_fc else None,
            "mae_close": (abs_c / n_fc) if n_fc else None,
            "planned": _plan_snapshot(plan_rows),
        }
        day["equity_hkd"][fam] = fam_state["equity_hkd"]

    bench = _mark_benchmark(ledger, ohlcv, session, fx)
    day["benchmark"] = {
        "ticker": bench.get("ticker"),
        "equity_hkd": bench.get("equity_hkd"),
        "pnl_hkd": bench.get("pnl_hkd"),
        "shares": bench.get("shares"),
        "px": bench.get("last_px"),
    }
    day["equity_hkd"]["voo"] = bench.get("equity_hkd")

    ledger["days"].append(day)
    ledger["realized_asofs"].append(asof_s)
    ledger["updated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ledger["headlines"] = {fam: _family_headline(ledger["families"][fam]) for fam in FAMILY_PATHS}
    ledger["headlines"]["voo"] = _benchmark_headline(bench)
    return ledger


def update_ledger() -> dict:
    ohlcv = load_ohlcv()
    ledger = realize_once(ohlcv=ohlcv)
    ledger = sync_benchmark(ledger, ohlcv)
    save_ledger(ledger)
    eq = {fam: ledger["families"][fam]["equity_hkd"] for fam in FAMILY_PATHS}
    voo = ledger.get("benchmark") or {}
    print(
        f"ledger equities={eq} voo={voo.get('equity_hkd')} "
        f"voo_shares={voo.get('shares')} voo_entry={voo.get('entry_px')} "
        f"voo_last={voo.get('last_session')} asofs={ledger.get('realized_asofs')} "
        f"fills={len(ledger.get('fills') or [])}"
    )
    return ledger


def index_fills_for_plan(
    fills: list[dict] | None,
    *,
    family: str,
    session: str | None = None,
    asof: str | None = None,
) -> dict[str, dict]:
    """Map ticker → fill for one family+session (fallback: family+asof)."""
    out: dict[str, dict] = {}
    sess_s = str(session) if session not in (None, "") else None
    asof_s = str(asof) if asof not in (None, "") else None
    for f in fills or []:
        if f.get("family") != family:
            continue
        if sess_s is not None:
            if str(f.get("session") or "") != sess_s:
                continue
        elif asof_s is not None:
            if str(f.get("asof") or "") != asof_s:
                continue
        else:
            continue
        ticker = f.get("ticker")
        if ticker:
            out[str(ticker)] = f
    return out


def index_session_actuals(
    stored: dict | None,
    *,
    tickers: list[str] | None = None,
    session: str | None = None,
    ohlcv: pd.DataFrame | None = None,
) -> dict[str, dict]:
    """Ticker → {high, low, close} for one session.

    Prefer ``stored`` extras from ``ledger.days[*].actuals``. Fill gaps from
    ``ohlcv`` when provided. Does not load parquet itself.
    """
    out: dict[str, dict] = {}
    for key, rec in (stored or {}).items():
        if not key:
            continue
        if isinstance(rec, dict):
            out[str(key)] = rec
        else:
            try:
                out[str(key)] = {"close": float(rec)}
            except (TypeError, ValueError):
                continue
    if ohlcv is None or ohlcv.empty or not session:
        return out
    wanted = {str(t) for t in (tickers or []) if t} or None
    try:
        sess = pd.Timestamp(session).tz_localize(None).normalize()
        g = ohlcv.copy()
        g["date"] = pd.to_datetime(g["date"]).dt.tz_localize(None).dt.normalize()
        g = g[g["date"] == sess]
        if wanted is not None:
            g = g[g["ticker"].astype(str).isin(wanted)]
        for rec in g.itertuples(index=False):
            ticker = str(getattr(rec, "ticker"))
            if ticker in out and out[ticker].get("close") not in (None, ""):
                continue
            out[ticker] = {
                "high": getattr(rec, "high", None),
                "low": getattr(rec, "low", None),
                "close": getattr(rec, "close", None),
            }
    except (TypeError, ValueError, AttributeError):
        return out
    return out


def enrich_plan_vs_actual(
    rows: list[dict] | None,
    fills_by_ticker: dict[str, dict] | None,
    actuals_by_ticker: dict[str, dict] | None = None,
) -> list[dict]:
    """Add signed USD distances only for unfinished plan outcomes (2dp).

    Formulas (documented choice):
    - Miss (no fill): ``entry_vs_actual`` = session close − planned entry.
      Session close comes from realize extras / injected OHLC. Blank if missing.
      (Close vs entry, not closest excursion / high-low.)
    - Filled + reason == close: ``tp_vs_actual`` = exit − planned TP,
      ``sl_vs_actual`` = exit − planned SL. Entry distance stays blank
      (they did enter).
    - Filled + reason in {tp, sl} (or any other reason): all three blank.
    """
    out: list[dict] = []
    fills_index = fills_by_ticker or {}
    actuals_index = actuals_by_ticker or {}
    for r in rows or []:
        row = dict(r)
        row["entry_vs_actual"] = None
        row["tp_vs_actual"] = None
        row["sl_vs_actual"] = None
        ticker = str(row.get("ticker") or "")
        fill = fills_index.get(ticker)
        if not fill:
            actual = actuals_index.get(ticker) or {}
            close = actual.get("close") if isinstance(actual, dict) else actual
            try:
                row["entry_vs_actual"] = round(float(close) - float(row["entry"]), 2)
            except (TypeError, ValueError, KeyError):
                pass
            out.append(row)
            continue
        if str(fill.get("reason") or "").lower() != "close":
            out.append(row)
            continue
        try:
            exit_px = float(fill["exit"])
            tp = float(row["tp"])
            sl = float(row["sl"])
        except (TypeError, ValueError, KeyError):
            out.append(row)
            continue
        row["tp_vs_actual"] = round(exit_px - tp, 2)
        row["sl_vs_actual"] = round(exit_px - sl, 2)
        out.append(row)
    return out


def format_plan_distance(distance, reference) -> str | None:
    """Format plan-vs-actual distance as ``+2.90 (+0.72%)`` / ``-15.01 (−3.05%)``.

    Display helper only: ``enrich_plan_vs_actual`` keeps floats for tests.
    Percentage = distance / planned reference * 100 (2dp). Blank when distance
    is None/NaN. If reference is missing/zero/NaN, show signed absolute only.
    """
    if distance is None:
        return None
    try:
        dist = float(distance)
    except (TypeError, ValueError):
        return None
    if dist != dist:  # NaN
        return None
    abs_part = f"{dist:+.2f}"
    try:
        ref = float(reference)
    except (TypeError, ValueError):
        return abs_part
    if ref != ref or ref == 0:
        return abs_part
    pct = dist / ref * 100.0
    if pct >= 0:
        return f"{abs_part} (+{pct:.2f}%)"
    # U+2212 MINUS SIGN matches the UI examples for negative percentages.
    return f"{abs_part} (−{abs(pct):.2f}%)"


def ledger_view(ledger: dict | None = None) -> dict:
    ledger = _ensure_books(ledger or load_ledger())
    fx = float(ledger["account"]["fx_hkd_per_usd"])
    planned = {}
    asofs = {}
    for fam, path in FAMILY_PATHS.items():
        cards = _read_cards(path)
        asofs[fam] = cards.get("asof") if cards else None
        eq = float(ledger["families"][fam]["equity_hkd"])
        planned[fam] = _locked_plan_rows(ledger, fam, cards, eq, fx)
    headlines = {fam: _family_headline(ledger["families"][fam]) for fam in FAMILY_PATHS}
    headlines["voo"] = _benchmark_headline(ledger.get("benchmark") or _empty_benchmark())
    history = []
    for day in ledger.get("days") or []:
        fams = day.get("families") or {}
        if not any((fams.get(fam) or {}).get("planned") for fam in FAMILY_PATHS):
            continue
        history.append(
            {
                "asof": day.get("asof"),
                "session": day.get("session"),
                "families": {fam: (fams.get(fam) or {}).get("planned") or [] for fam in FAMILY_PATHS},
                "actuals": day.get("actuals") or {},
            }
        )
    return {
        "ledger": ledger,
        "headlines": headlines,
        "planned": planned,
        "cards_asof": asofs,
        "open_plan": ledger.get("open_plan"),
        "plan_history": history[-int(PAPER_PLAN_HISTORY_DAYS) :],
    }
