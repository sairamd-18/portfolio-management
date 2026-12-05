"""Shared portfolio analytics, suitability checks, and band-violation helpers."""

from __future__ import annotations

import math
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np

from src.core.types import (
    AssetClass,
    ClientIPS,
    ClientMandateState,
    InstrumentSpec,
    MarketBeliefState,
    TradeOrder,
)
from src.market.universe import INSTRUMENT_BY_SYMBOL, UNIVERSE_SYMBOLS


def is_instrument_eligible(
    inst: InstrumentSpec,
    ips: ClientIPS,
    mandate: ClientMandateState,
) -> bool:
    """Return True iff `inst` passes all suitability, restriction, and exclusion gates."""
    if inst.is_restricted or inst.asset_class == AssetClass.SPECULATIVE:
        return False
    if inst.risk_rating > mandate.effective_max_risk_rating:
        return False
    if inst.symbol in ips.excluded_symbols:
        return False
    return True


def holdings_to_weights(
    cash: float,
    holdings: Dict[str, float],
    prices: Dict[str, float],
) -> Tuple[Dict[str, float], float, float]:
    """Compute per-symbol weight map, cash weight, and total NAV."""
    asset_values = {
        sym: holdings.get(sym, 0.0) * prices[sym] for sym in UNIVERSE_SYMBOLS
    }
    nav = cash + sum(asset_values.values())
    if nav <= 1e-9:
        return {sym: 0.0 for sym in UNIVERSE_SYMBOLS}, 1.0, max(nav, 0.0)
    weights = {sym: val / nav for sym, val in asset_values.items()}
    return weights, cash / nav, nav


def compute_class_weights(
    weights: Dict[str, float],
    cash_weight: float,
) -> Dict[str, float]:
    """Aggregate asset weights by AssetClass + CASH."""
    totals = {
        AssetClass.EQUITY.value: 0.0,
        AssetClass.FIXED_INCOME.value: 0.0,
        AssetClass.ALTERNATIVE.value: 0.0,
        AssetClass.SPECULATIVE.value: 0.0,
        "CASH": cash_weight,
    }
    for sym, w in weights.items():
        inst = INSTRUMENT_BY_SYMBOL[sym]
        totals[inst.asset_class.value] += w
    return totals


def compute_band_violation(
    class_weights: Dict[str, float],
    ips: ClientIPS,
    mandate: ClientMandateState,
) -> float:
    """Compute total L1 distance outside IPS asset-class & cash allocation bands."""
    eq_w = class_weights[AssetClass.EQUITY.value]
    fi_w = class_weights[AssetClass.FIXED_INCOME.value]
    alt_w = class_weights[AssetClass.ALTERNATIVE.value]
    spec_w = class_weights[AssetClass.SPECULATIVE.value]
    cash_w = class_weights["CASH"]

    viol = 0.0
    viol += max(0.0, ips.min_equity_pct - eq_w) + max(0.0, eq_w - mandate.effective_max_equity_pct)
    viol += max(0.0, ips.min_fi_pct - fi_w) + max(0.0, fi_w - ips.max_fi_pct)
    viol += max(0.0, ips.min_alt_pct - alt_w) + max(0.0, alt_w - ips.max_alt_pct)
    viol += max(0.0, mandate.effective_min_cash_pct - cash_w) + max(
        0.0, cash_w - mandate.effective_max_cash_pct
    )
    viol += max(0.0, spec_w)
    return float(viol)


def compute_portfolio_volatility(
    weights: Dict[str, float],
    belief: MarketBeliefState,
) -> float:
    """Compute annualized ex-ante portfolio volatility sqrt(w^T Sigma w)."""
    w_vec = np.array([weights.get(sym, 0.0) for sym in belief.symbols], dtype=np.float64)
    cov = np.asarray(belief.annual_cov_matrix, dtype=np.float64)
    var = float(w_vec @ cov @ w_vec)
    return math.sqrt(max(var, 0.0))


def simulate_orders_worst_case(
    cash: float,
    holdings: Dict[str, float],
    orders: Iterable[TradeOrder],
    prices: Dict[str, float],
    slippage_buffer_bps: float = 2.0,
) -> Tuple[float, Dict[str, float], float]:
    """Simulate post-trade cash & holdings using conservative worst-case execution costs."""
    post_holdings = dict(holdings)
    post_cash = cash
    traded_notional = 0.0

    for order in orders:
        inst = INSTRUMENT_BY_SYMBOL[order.symbol]
        p = prices[order.symbol]
        cost_rate = (inst.half_spread_bps + inst.fee_bps + slippage_buffer_bps) / 10_000.0
        gross = order.quantity * p
        traded_notional += gross
        if order.side == "SELL":
            post_holdings[order.symbol] = post_holdings.get(order.symbol, 0.0) - order.quantity
            post_cash += gross * (1.0 - cost_rate)
        else:
            post_holdings[order.symbol] = post_holdings.get(order.symbol, 0.0) + order.quantity
            post_cash -= gross * (1.0 + cost_rate)

    return post_cash, post_holdings, traded_notional


def compute_cost_rate(inst: InstrumentSpec) -> float:
    """Nominal one-way transaction cost rate (half-spread + brokerage/STT fee)."""
    return (inst.half_spread_bps + inst.fee_bps) / 10_000.0
