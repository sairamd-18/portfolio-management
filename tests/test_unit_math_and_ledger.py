"""Unit tests for market simulator, tick sanitization, client generator, TWR, and ledger."""

from __future__ import annotations

import math

import numpy as np

from src.agents.execution import ExecutionLedgerAgent
from src.agents.market_regime import MarketRegimeAgent
from src.clients.generator import generate_client_accounts
from src.core.bus import MessageBus
from src.core.types import MarketRegime, MarketTick
from src.engine.metrics import compute_twr_series
from src.market.simulator import MarketSimulator, _build_regime_corr
from src.market.universe import UNIVERSE_SYMBOLS


def test_regime_correlation_matrices_are_psd() -> None:
    for reg in MarketRegime:
        corr = _build_regime_corr(reg)
        eigvals = np.linalg.eigvalsh(corr)
        assert np.all(eigvals > 0.0), f"Non-PSD correlation matrix for {reg}"
        assert np.allclose(np.diag(corr), 1.0)


def test_market_simulator_determinism_and_horizon() -> None:
    s1 = MarketSimulator(seed=77, horizon_days=60).generate_series()
    s2 = MarketSimulator(seed=77, horizon_days=60).generate_series()
    assert len(s1) == 61
    assert s1[60].prices == s2[60].prices


def test_market_regime_agent_sanitizes_corrupt_ticks() -> None:
    bus = MessageBus()
    agent = MarketRegimeAgent(bus)
    ticks = MarketSimulator(seed=42, horizon_days=10, inject_corrupt_ticks=False).generate_series()
    clean_belief = agent.process_tick(ticks[0])
    prev_eq = clean_belief.sanitized_prices["EQ_LC"]

    corrupt = MarketTick(
        day=1,
        regime=MarketRegime.SIDEWAYS_NORMAL,
        prices={
            **ticks[1].prices,
            "EQ_LC": float("nan"),
            "FI_AAA": -50.0,
            "EQ_MC": ticks[0].prices["EQ_MC"] * 3.0,
        },
        returns=ticks[1].returns,
        dividend_yield_daily=ticks[1].dividend_yield_daily,
    )
    sanitized = agent.process_tick(corrupt)
    assert math.isfinite(sanitized.sanitized_prices["EQ_LC"])
    assert sanitized.sanitized_prices["EQ_LC"] == prev_eq
    assert sanitized.sanitized_prices["FI_AAA"] > 0.0
    assert sanitized.sanitized_prices["EQ_MC"] == ticks[0].prices["EQ_MC"]
    assert len(sanitized.sanitized_anomalies) == 3


def test_50_clients_generated_with_feasible_ips() -> None:
    clients = generate_client_accounts(num_accounts=50, seed=101, horizon_days=504)
    assert len(clients) == 50
    assert len({c.account_id for c in clients}) == 50
    tiers = {c.risk_tier for c in clients}
    assert len(tiers) == 5


def test_twr_neutralizes_external_cashflows() -> None:
    # 10% market return on Day 1, plus a huge $1000 deposit at start of Day 1
    navs = [1000.0, 2200.0]
    flows = [0.0, 1000.0]
    twr = compute_twr_series(navs, flows)
    assert abs(twr[0] - 0.10) < 1e-9


def test_execution_redemption_liquidates_holdings_without_overdraft() -> None:
    bus = MessageBus()
    clients = generate_client_accounts(num_accounts=1, seed=101, horizon_days=10)
    ips = clients[0]
    ledger = ExecutionLedgerAgent(bus)
    ledger.register_accounts([ips])

    ticks = MarketSimulator(seed=42, horizon_days=2).generate_series()
    market_agent = MarketRegimeAgent(bus)
    b0 = market_agent.process_tick(ticks[0])
    # Manually seed holdings & low cash to simulate large unexpected redemption
    acct = ledger._ledgers[ips.account_id]
    acct.cash = 1_000.0
    acct.holdings["FI_TBILL"] = 1_000.0  # ~$100,000 value

    b1 = market_agent.process_tick(ticks[1])
    snap = ledger.apply_daily_mark_and_flows(
        account_id=ips.account_id,
        day=1,
        tick=ticks[1],
        belief=b1,
        external_cashflow=-50_000.0,
    )
    assert snap.cash >= 0.0
    assert snap.holdings["FI_TBILL"] < 1_000.0
