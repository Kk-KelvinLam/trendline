"""Purged walk-forward backtest and next-open trading simulation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from trendline.config import (
    CLOSE_GATE_FAMILIES,
    FEATURE_COLS,
    MAX_POSITIONS,
    MODEL_FAMILIES,
    QUANTILES,
    TARGETS,
    WF_MIN_TRAIN_DAYS,
    WF_PURGE_DAYS,
    WF_TEST_DAYS,
)
from trendline.metrics import directional_accuracy, forecast_block, trade_stats
from trendline.models.baseline import BaselineModel
from trendline.models.families import SectorBundle, SharedBundle, StockBundle, pred_col, rename_preds
from trendline.universe import is_sp500


@dataclass
class Fold:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_train: int
    n_test: int


def walk_forward_folds(dates: pd.Series) -> list[Fold]:
    uniq = pd.DatetimeIndex(sorted(pd.to_datetime(dates).unique()))
    folds: list[Fold] = []
    i = WF_MIN_TRAIN_DAYS
    fold_id = 1
    while i + WF_TEST_DAYS <= len(uniq):
        train_end_idx = i - WF_PURGE_DAYS
        if train_end_idx < WF_MIN_TRAIN_DAYS // 2:
            i += WF_TEST_DAYS
            continue
        test_start_idx = i
        test_end_idx = i + WF_TEST_DAYS - 1
        folds.append(
            Fold(
                fold_id=fold_id,
                train_start=uniq[0],
                train_end=uniq[train_end_idx],
                test_start=uniq[test_start_idx],
                test_end=uniq[test_end_idx],
                n_train=train_end_idx + 1,
                n_test=WF_TEST_DAYS,
            )
        )
        fold_id += 1
        i += WF_TEST_DAYS
    return folds


def _ready(df: pd.DataFrame) -> pd.DataFrame:
    need = FEATURE_COLS + ["y_high", "y_low", "y_close", "close", "atr"]
    return df.dropna(subset=need).copy()


def run_walk_forward(featured: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Train shared / sector / stock on the same calendar folds; return OOS + fold log."""
    df = _ready(featured)
    df = df[df["ticker"].map(is_sp500)].copy()
    if df.empty:
        raise RuntimeError("no S&P rows with complete features/targets")

    folds = walk_forward_folds(df["date"])
    if not folds:
        raise RuntimeError(
            "not enough history for walk-forward "
            f"(need ~{WF_MIN_TRAIN_DAYS + WF_TEST_DAYS} sessions)"
        )

    parts: list[pd.DataFrame] = []
    fold_logs: list[dict] = []
    baseline = BaselineModel()

    for fold in folds:
        train = df[(df["date"] >= fold.train_start) & (df["date"] <= fold.train_end)]
        test = df[(df["date"] >= fold.test_start) & (df["date"] <= fold.test_end)]
        if len(train) < 500 or test.empty:
            continue

        cut = train["date"].quantile(0.88)
        tr = train[train["date"] <= cut]
        va = train[train["date"] > cut]
        va_use = va if len(va) > 50 else None

        print(
            f"fold {fold.fold_id}: train={len(train)} test={len(test)} "
            f"tickers_train={train['ticker'].nunique()}",
            flush=True,
        )

        shared = SharedBundle().fit(tr, va_use)
        pred_shared = shared.predict(test)

        # Sector/stock use the full fold train window and split internally so
        # STOCK_MIN_TRAIN_ROWS is measured on complete history, not the ES cut.
        sector = SectorBundle().fit(train)
        pred_sector = sector.predict(test, fallback=pred_shared)

        stock = StockBundle().fit(train)
        pred_stock = stock.predict(test, fallback=pred_shared)
        print(
            f"  sector_models={len(sector.models)} stock_models={len(stock.models)}",
            flush=True,
        )

        base = baseline.predict(test)
        block = pd.concat(
            [
                test.reset_index(drop=True),
                rename_preds(pred_shared, "shared").reset_index(drop=True),
                rename_preds(pred_sector, "sector").reset_index(drop=True),
                rename_preds(pred_stock, "stock").reset_index(drop=True),
                base.reset_index(drop=True),
            ],
            axis=1,
        )
        # Unsuffixed aliases = shared (backward compat for trade sim / cards helpers)
        for target in TARGETS:
            for q in QUANTILES:
                src = pred_col(target, q, "shared")
                dst = pred_col(target, q)
                if src in block.columns:
                    block[dst] = block[src]
        block["fold_id"] = fold.fold_id
        parts.append(block)
        fold_logs.append(
            {
                "fold_id": fold.fold_id,
                "train_start": str(fold.train_start.date()),
                "train_end": str(fold.train_end.date()),
                "test_start": str(fold.test_start.date()),
                "test_end": str(fold.test_end.date()),
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "n_sector_models": int(len(sector.models)),
                "n_stock_models": int(len(stock.models)),
            }
        )

    if not parts:
        raise RuntimeError("walk-forward produced no OOS predictions")
    oos = pd.concat(parts, ignore_index=True)
    return oos, fold_logs


def _px(close: np.ndarray, ret: np.ndarray) -> np.ndarray:
    return close * (1.0 + ret)


def _family_pred_col(target: str, q: float, family: str) -> str:
    col = pred_col(target, q, family)
    # fall back to unsuffixed (shared alias)
    return col


def evaluate_family(oos: pd.DataFrame, family: str) -> dict:
    """MAE/RMSE/MAPE, coverage — one model family vs the same ATR baseline."""
    close = oos["close"].to_numpy(dtype=float)
    report: dict = {
        "family": family,
        "n_rows": int(len(oos)),
        "n_tickers": int(oos["ticker"].nunique()),
    }

    for target in TARGETS:
        q50_c = _family_pred_col(target, 0.50, family)
        q10_c = _family_pred_col(target, 0.10, family)
        q90_c = _family_pred_col(target, 0.90, family)
        if q50_c not in oos.columns:
            q50_c = pred_col(target, 0.50)
            q10_c = pred_col(target, 0.10)
            q90_c = pred_col(target, 0.90)
        yt = oos[f"y_{target}"].to_numpy(dtype=float)
        q50 = oos[q50_c].to_numpy(dtype=float)
        q10 = oos[q10_c].to_numpy(dtype=float)
        q90 = oos[q90_c].to_numpy(dtype=float)
        b50 = oos[f"base_{target}_q50"].to_numpy(dtype=float)
        b10 = oos[f"base_{target}_q10"].to_numpy(dtype=float)
        b90 = oos[f"base_{target}_q90"].to_numpy(dtype=float)
        actual_px = _px(close, yt)
        pred_px = _px(close, q50)
        base_px = _px(close, b50)
        report[f"model_{target}"] = forecast_block(yt, q50, q10, q90, actual_px, pred_px)
        report[f"baseline_{target}"] = forecast_block(yt, b50, b10, b90, actual_px, base_px)

    q50_close = _family_pred_col("close", 0.50, family)
    if q50_close not in oos.columns:
        q50_close = pred_col("close", 0.50)
    report["dir_acc_vs_prior_close"] = directional_accuracy(
        oos["y_close"].to_numpy(), oos[q50_close].to_numpy()
    )
    report["dir_acc_vs_prior_close_baseline"] = directional_accuracy(
        oos["y_close"].to_numpy(), oos["base_close_q50"].to_numpy()
    )
    if "next_open" in oos.columns:
        pred_c_px = _px(close, oos[q50_close].to_numpy())
        act_from_open = oos["next_close"].to_numpy(dtype=float) - oos["next_open"].to_numpy(dtype=float)
        pred_from_open = pred_c_px - oos["next_open"].to_numpy(dtype=float)
        report["dir_acc_vs_next_open"] = directional_accuracy(act_from_open, pred_from_open)
        base_c_px = _px(close, oos["base_close_q50"].to_numpy())
        base_from_open = base_c_px - oos["next_open"].to_numpy(dtype=float)
        report["dir_acc_vs_next_open_baseline"] = directional_accuracy(act_from_open, base_from_open)

    q50_high = _family_pred_col("high", 0.50, family)
    if q50_high not in oos.columns:
        q50_high = pred_col("high", 0.50)
    q50_low = _family_pred_col("low", 0.50, family)
    if q50_low not in oos.columns:
        q50_low = pred_col("low", 0.50)
    rows = []
    for ticker, g in oos.groupby("ticker"):
        rows.append(
            {
                "ticker": ticker,
                "n": int(len(g)),
                "model_mae_close": float(np.mean(np.abs(g["y_close"] - g[q50_close]))),
                "base_mae_close": float(np.mean(np.abs(g["y_close"] - g["base_close_q50"]))),
                "model_mae_high": float(np.mean(np.abs(g["y_high"] - g[q50_high]))),
                "base_mae_high": float(np.mean(np.abs(g["y_high"] - g["base_high_q50"]))),
                "model_mae_low": float(np.mean(np.abs(g["y_low"] - g[q50_low]))),
                "base_mae_low": float(np.mean(np.abs(g["y_low"] - g["base_low_q50"]))),
            }
        )
    per = pd.DataFrame(rows)
    per["beats_baseline"] = per["model_mae_close"] < per["base_mae_close"]
    per["beats_range"] = (per["model_mae_high"] < per["base_mae_high"]) & (
        per["model_mae_low"] < per["base_mae_low"]
    )
    report["per_ticker"] = per
    report["overall_beats_baseline"] = bool(
        report["model_close"]["mae_ret"] < report["baseline_close"]["mae_ret"]
    )
    report["overall_beats_range"] = bool(
        report["model_high"]["mae_ret"] < report["baseline_high"]["mae_ret"]
        and report["model_low"]["mae_ret"] < report["baseline_low"]["mae_ret"]
    )
    return report


def evaluate_forecasts(oos: pd.DataFrame, family: str = "shared") -> dict:
    """Backward-compatible entry: evaluate one family (default shared)."""
    return evaluate_family(oos, family)


def _fold_target_block(g: pd.DataFrame, family: str, target: str) -> dict:
    close = g["close"].to_numpy(dtype=float)
    yt = g[f"y_{target}"].to_numpy(dtype=float)
    q50_c = _family_pred_col(target, 0.50, family)
    q10_c = _family_pred_col(target, 0.10, family)
    q90_c = _family_pred_col(target, 0.90, family)
    if q50_c not in g.columns:
        q50_c, q10_c, q90_c = pred_col(target, 0.50), pred_col(target, 0.10), pred_col(target, 0.90)
    q50 = g[q50_c].to_numpy(dtype=float)
    q10 = g[q10_c].to_numpy(dtype=float)
    q90 = g[q90_c].to_numpy(dtype=float)
    actual_px = _px(close, yt)
    pred_px = _px(close, q50)
    block = forecast_block(yt, q50, q10, q90, actual_px, pred_px)
    return {
        "mae_px": block.get("mae_px"),
        "mape_px": block.get("mape_px"),
        "mae_ret": block.get("mae_ret"),
        "coverage": block.get("coverage_q10_q90"),
        "n": block.get("n"),
    }


def build_scoreboard(oos: pd.DataFrame, fold_logs: list[dict]) -> dict:
    """Horse race: per family × target × fold MAE$/MAPE/coverage + overall."""
    families: dict = {}
    for family in MODEL_FAMILIES:
        overall = evaluate_family(oos, family)
        fold_rows = []
        for fold_id, g in oos.groupby("fold_id"):
            row = {"fold_id": int(fold_id)}
            for target in TARGETS:
                row[target] = _fold_target_block(g, family, target)
            fold_rows.append(row)
        fold_rows.sort(key=lambda r: r["fold_id"])
        families[family] = {
            "overall": {t: overall[f"model_{t}"] for t in TARGETS},
            "overall_beats_baseline": overall["overall_beats_baseline"],
            "dir_acc_vs_prior_close": overall.get("dir_acc_vs_prior_close"),
            "n_rows": overall["n_rows"],
            "n_tickers": overall["n_tickers"],
            "folds": fold_rows,
        }

    # Baseline once (same for all families)
    base_overall = {}
    for target in TARGETS:
        close = oos["close"].to_numpy(dtype=float)
        yt = oos[f"y_{target}"].to_numpy(dtype=float)
        b50 = oos[f"base_{target}_q50"].to_numpy(dtype=float)
        b10 = oos[f"base_{target}_q10"].to_numpy(dtype=float)
        b90 = oos[f"base_{target}_q90"].to_numpy(dtype=float)
        base_overall[target] = forecast_block(yt, b50, b10, b90, _px(close, yt), _px(close, b50))
    base_folds = []
    for fold_id, g in oos.groupby("fold_id"):
        row = {"fold_id": int(fold_id)}
        for target in TARGETS:
            close = g["close"].to_numpy(dtype=float)
            yt = g[f"y_{target}"].to_numpy(dtype=float)
            b50 = g[f"base_{target}_q50"].to_numpy(dtype=float)
            b10 = g[f"base_{target}_q10"].to_numpy(dtype=float)
            b90 = g[f"base_{target}_q90"].to_numpy(dtype=float)
            block = forecast_block(yt, b50, b10, b90, _px(close, yt), _px(close, b50))
            row[target] = {
                "mae_px": block.get("mae_px"),
                "mape_px": block.get("mape_px"),
                "mae_ret": block.get("mae_ret"),
                "coverage": block.get("coverage_q10_q90"),
                "n": block.get("n"),
            }
        base_folds.append(row)
    base_folds.sort(key=lambda r: r["fold_id"])

    return {
        "families": families,
        "baseline": {"overall": base_overall, "folds": base_folds},
        "fold_logs": fold_logs,
    }


def _expanding_beats_range(
    hist: pd.DataFrame,
    family: str,
    *,
    min_overall: int = 40,
    min_ticker: int = 5,
) -> tuple[dict[str, bool], bool]:
    """Ticker / overall High+Low-vs-ATR gate from *already labeled* rows only.

    ``hist`` must exclude the decision date and later — otherwise the gate
    peeks at outcomes realized in the same OOS window being traded.
    """
    if hist is None or hist.empty or len(hist) < min_overall:
        return {}, False
    q50_high = pred_col("high", 0.50, family)
    q50_low = pred_col("low", 0.50, family)
    if q50_high not in hist.columns:
        q50_high = pred_col("high", 0.50)
    if q50_low not in hist.columns:
        q50_low = pred_col("low", 0.50)
    need = ["y_high", "y_low", q50_high, q50_low, "base_high_q50", "base_low_q50"]
    if any(c not in hist.columns for c in need):
        return {}, False
    h = hist.dropna(subset=need)
    if len(h) < min_overall:
        return {}, False
    model_h = float(np.mean(np.abs(h["y_high"] - h[q50_high])))
    base_h = float(np.mean(np.abs(h["y_high"] - h["base_high_q50"])))
    model_l = float(np.mean(np.abs(h["y_low"] - h[q50_low])))
    base_l = float(np.mean(np.abs(h["y_low"] - h["base_low_q50"])))
    overall = bool(model_h < base_h and model_l < base_l)
    beat: dict[str, bool] = {}
    for ticker, g in h.groupby("ticker"):
        if len(g) < min_ticker:
            continue
        mh = float(np.mean(np.abs(g["y_high"] - g[q50_high])))
        bh = float(np.mean(np.abs(g["y_high"] - g["base_high_q50"])))
        ml = float(np.mean(np.abs(g["y_low"] - g[q50_low])))
        bl = float(np.mean(np.abs(g["y_low"] - g["base_low_q50"])))
        beat[str(ticker)] = bool(mh < bh and ml < bl)
    return beat, overall


def simulate_trades(
    oos: pd.DataFrame,
    per_ticker: pd.DataFrame | None = None,
    overall_beats: bool | None = None,
    family: str = "shared",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fade: touch predicted High/Low; no TP; SL kept. Conservative OHLC fill.

    Gate on High/Low beating ATR (beats_range), not Close direction.

    Eligibility for each decision date uses only *previously* labeled OOS
    predictions (expanding window). The static ``per_ticker`` /
    ``overall_beats`` args are ignored for gating (kept for call-site compat).
    """
    from trendline.range_touch import choose_setup, fill_fade

    _ = per_ticker, overall_beats  # gating is point-in-time; see _expanding_beats_range

    def _col(target: str, q: float) -> str:
        c = pred_col(target, q, family)
        return c if c in oos.columns else pred_col(target, q)

    work = oos.dropna(subset=["next_open", "next_high", "next_low", "next_close", "atr"]).copy()
    if work.empty:
        return pd.DataFrame(), pd.DataFrame(columns=["date", "ret"])
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values(["date", "ticker"]).reset_index(drop=True)
    recs: list[dict] = []

    for date, day in work.groupby("date", sort=True):
        hist = work[work["date"] < date]
        beat, overall = _expanding_beats_range(hist, family)
        scored = []
        for row in day.itertuples(index=False):
            ticker = row.ticker
            allowed = bool(beat.get(ticker, False) or overall)
            q50h = float(getattr(row, _col("high", 0.50)))
            q50l = float(getattr(row, _col("low", 0.50)))
            q10l = float(getattr(row, _col("low", 0.10)))
            q90h = float(getattr(row, _col("high", 0.90)))
            q50c = float(getattr(row, _col("close", 0.50)))
            q50c_gate = q50c if family in CLOSE_GATE_FAMILIES else None
            setup = choose_setup(
                float(row.close), float(row.atr), q50h, q50l, q10l, q90h, allowed, q50c=q50c_gate
            )
            scored.append((setup.room, setup, row))

        scored.sort(key=lambda x: x[0], reverse=True)
        taken = 0
        for _, setup, row in scored:
            if setup.side == 0 or taken >= MAX_POSITIONS:
                continue
            filled = fill_fade(
                setup.side,
                setup.entry,
                setup.tp,
                setup.sl,
                float(row.next_open),
                float(row.next_high),
                float(row.next_low),
                float(row.next_close),
            )
            if filled is None:
                continue
            ret, exit_px, reason = filled.ret, filled.exit_px, filled.reason
            entry = float(filled.fill_px) if filled.fill_px is not None else setup.entry
            tp, sl, side = setup.tp, setup.sl, setup.side
            recs.append(
                {
                    "date": pd.Timestamp(date),
                    "next_date": row.next_date,
                    "ticker": row.ticker,
                    "side": side,
                    "entry": entry,
                    "tp": tp,
                    "sl": sl,
                    "exit": exit_px,
                    "ret": ret,
                    "reason": reason,
                    "fold_id": getattr(row, "fold_id", None),
                    "family": family,
                }
            )
            taken += 1

    trades = pd.DataFrame(recs)
    if trades.empty:
        daily = pd.DataFrame(columns=["date", "ret"])
        return trades, daily
    daily = trades.groupby("date", as_index=False)["ret"].mean()
    daily = daily.sort_values("date")
    return trades, daily



def _fill_long(entry: float, high: float, low: float, close: float, tp: float, sl: float) -> tuple[float, float, str]:
    """If both TP and SL print, assume stop first (conservative)."""
    hit_sl = low <= sl
    hit_tp = high >= tp
    if hit_sl:
        return sl / entry - 1.0, sl, "sl"
    if hit_tp:
        return tp / entry - 1.0, tp, "tp"
    return close / entry - 1.0, close, "close"


def _fill_short(entry: float, high: float, low: float, close: float, tp: float, sl: float) -> tuple[float, float, str]:
    hit_sl = high >= sl
    hit_tp = low <= tp
    if hit_sl:
        return (entry - sl) / entry, sl, "sl"
    if hit_tp:
        return (entry - tp) / entry, tp, "tp"
    return (entry - close) / entry, close, "close"


def summarize_backtest(forecast: dict, trades: pd.DataFrame, daily: pd.DataFrame, fold_logs: list[dict]) -> dict:
    ts = trade_stats(trades, daily)
    out = {
        "n_rows": forecast["n_rows"],
        "n_tickers": forecast["n_tickers"],
        "overall_beats_baseline": forecast["overall_beats_baseline"],
        "folds": fold_logs,
        "model": {t: forecast[f"model_{t}"] for t in TARGETS},
        "baseline": {t: forecast[f"baseline_{t}"] for t in TARGETS},
        "dir_acc_vs_prior_close": forecast.get("dir_acc_vs_prior_close"),
        "dir_acc_vs_prior_close_baseline": forecast.get("dir_acc_vs_prior_close_baseline"),
        "dir_acc_vs_next_open": forecast.get("dir_acc_vs_next_open"),
        "dir_acc_vs_next_open_baseline": forecast.get("dir_acc_vs_next_open_baseline"),
        "trading": ts,
        "tickers_beating_baseline": int(forecast["per_ticker"]["beats_baseline"].sum()),
        "tickers_evaluated": int(len(forecast["per_ticker"])),
        "primary_family": forecast.get("family", "shared"),
    }
    return out
