"""Quantitative risk-adjusted performance and system latency metrics."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np

TRADING_DAYS_PER_YEAR = 252


def compute_twr_series(
    nav_series: Sequence[float],
    external_flows: Sequence[float],
) -> np.ndarray:
    """Compute daily Time-Weighted Returns (TWR) neutralizing external deposits/withdrawals."""
    n = len(nav_series)
    if n < 2:
        return np.array([], dtype=np.float64)
    rets = np.zeros(n - 1, dtype=np.float64)
    for t in range(1, n):
        # Flow is applied at start of day t prior to day-t market mark
        denom = nav_series[t - 1] + external_flows[t]
        if denom > 1e-9:
            rets[t - 1] = (nav_series[t] - denom) / denom
        else:
            rets[t - 1] = 0.0
    return rets


def compute_performance_metrics(
    daily_returns: np.ndarray,
    risk_free_annual: float = 0.05,
) -> Dict[str, float]:
    """Compute annualized return, vol, Sharpe, Sortino, Max Drawdown, Calmar, and CVaR-95."""
    if len(daily_returns) == 0:
        return {
            "total_return": 0.0,
            "annual_return": 0.0,
            "annual_vol": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown": 0.0,
            "calmar": 0.0,
            "cvar_95_daily": 0.0,
        }

    cum_curve = np.cumprod(1.0 + daily_returns)
    total_ret = float(cum_curve[-1] - 1.0)
    years = len(daily_returns) / TRADING_DAYS_PER_YEAR
    ann_ret = float(cum_curve[-1] ** (1.0 / max(years, 1e-6)) - 1.0)
    ann_vol = float(np.std(daily_returns, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)) if len(daily_returns) > 1 else 0.0

    rf_daily = risk_free_annual / TRADING_DAYS_PER_YEAR
    excess = daily_returns - rf_daily
    sharpe = (
        float(np.mean(excess) / np.std(excess, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
        if np.std(excess, ddof=1) > 1e-12
        else 0.0
    )

    downside = np.minimum(excess, 0.0)
    down_dev = float(np.sqrt(np.mean(downside**2)) * math.sqrt(TRADING_DAYS_PER_YEAR))
    sortino = float((ann_ret - risk_free_annual) / down_dev) if down_dev > 1e-12 else 0.0

    peaks = np.maximum.accumulate(np.insert(cum_curve, 0, 1.0))[1:]
    drawdowns = np.maximum(0.0, (peaks - cum_curve) / peaks)
    max_dd = float(np.max(drawdowns))
    calmar = float(ann_ret / max_dd) if max_dd > 1e-9 else 0.0

    var_cutoff = float(np.percentile(daily_returns, 5.0))
    tail = daily_returns[daily_returns <= var_cutoff]
    cvar_95 = float(np.mean(tail)) if len(tail) > 0 else var_cutoff

    return {
        "total_return": total_ret,
        "annual_return": ann_ret,
        "annual_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "cvar_95_daily": cvar_95,
    }


def compute_latency_stats(latencies_ms: List[float]) -> Dict[str, float]:
    if not latencies_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(np.mean(arr)),
    }
