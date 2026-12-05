"""Invariant verification tests for INV-01 through INV-09 and tamper-evident audit log."""

from __future__ import annotations

from src.agents.compliance import ComplianceGuardianAgent
from src.agents.execution import ExecutionLedgerAgent
from src.agents.market_regime import MarketRegimeAgent
from src.core.bus import MessageBus
from src.core.types import (
    ClientIPS,
    ClientMandateState,
    RiskTier,
    TradeOrder,
    TradeProposal,
)
from src.market.simulator import MarketSimulator


def _setup_fixture(risk_tier: RiskTier = RiskTier.CONSERVATIVE, max_risk: int = 2):
    bus = MessageBus()
    ips = ClientIPS(
        account_id="CL-TEST",
        client_name="Test Client",
        risk_tier=risk_tier,
        initial_capital=100_000.0,
        max_risk_rating=max_risk,
        min_equity_pct=0.0 if max_risk <= 2 else 0.20,
        max_equity_pct=0.0 if max_risk <= 2 else 0.60,
        min_fi_pct=0.70 if max_risk <= 2 else 0.25,
        max_fi_pct=0.95 if max_risk <= 2 else 0.65,
        min_alt_pct=0.0,
        max_alt_pct=0.15,
        min_cash_pct=0.05,
        max_cash_pct=0.30,
        max_single_asset_pct=0.50,
        max_volatility=0.06 if max_risk <= 2 else 0.14,
        max_drawdown_trigger=0.10,
        max_daily_turnover=0.40,
        cooldown_days=3,
        excluded_symbols=frozenset({"ALT_REIT"}),
    )
    mandate = ClientMandateState(
        account_id="CL-TEST",
        day=5,
        effective_min_cash_pct=ips.min_cash_pct,
        effective_max_cash_pct=ips.max_cash_pct,
        effective_max_equity_pct=ips.max_equity_pct,
        effective_max_volatility=ips.max_volatility,
        effective_max_risk_rating=ips.max_risk_rating,
        kyc_active=True,
        account_frozen=False,
        emergency_derisk=False,
    )
    ticks = MarketSimulator(seed=42, horizon_days=6).generate_series()
    m_agent = MarketRegimeAgent(bus)
    belief = m_agent.process_tick(ticks[0])
    for t in ticks[1:]:
        belief = m_agent.process_tick(t)

    ledger = ExecutionLedgerAgent(bus)
    ledger.register_accounts([ips])
    # Pre-populate a compliant portfolio: 80% FI_TBILL/FI_AAA, 20% Cash
    acct = ledger._ledgers[ips.account_id]
    p_tb = belief.sanitized_prices["FI_TBILL"]
    p_aaa = belief.sanitized_prices["FI_AAA"]
    acct.holdings["FI_TBILL"] = 40_000.0 / p_tb
    acct.holdings["FI_AAA"] = 40_000.0 / p_aaa
    acct.cash = 20_000.0
    acct.day = 5
    snap = ledger.get_snapshot(ips.account_id)
    compliance = ComplianceGuardianAgent(bus)
    return ips, mandate, snap, belief, compliance


def test_inv01_kyc_expired_blocks_all_trades() -> None:
    ips, mandate, snap, belief, compliance = _setup_fixture()
    expired = mandate.model_copy(update={"kyc_active": False})
    p = TradeProposal(
        proposal_id="P-KYC-1",
        account_id=ips.account_id,
        day=5,
        strategist_id="Test",
        orders=(TradeOrder(symbol="FI_TBILL", side="BUY", quantity=10.0, reference_price=100.0),),
        target_weights={},
        rationale="test",
    )
    v = compliance.evaluate_proposal(p, ips, expired, snap, belief)
    assert not v.approved
    assert any(x.code == "INV-01" for x in v.violations)


def test_inv02_unsuitable_restricted_and_excluded_assets_blocked() -> None:
    ips, mandate, snap, belief, compliance = _setup_fixture()
    for sym in ("SPEC_CRYPTO", "EQ_MC", "ALT_REIT"):
        p = TradeProposal(
            proposal_id=f"P-UNSUIT-{sym}",
            account_id=ips.account_id,
            day=5,
            strategist_id="Test",
            orders=(
                TradeOrder(
                    symbol=sym,
                    side="BUY",
                    quantity=10.0,
                    reference_price=belief.sanitized_prices[sym],
                ),
            ),
            target_weights={},
            rationale="test",
        )
        v = compliance.evaluate_proposal(p, ips, mandate, snap, belief)
        assert not v.approved
        assert any(x.code == "INV-02" for x in v.violations)


def test_inv02_allows_selling_newly_downgraded_legacy_holding() -> None:
    ips, mandate, snap, belief, compliance = _setup_fixture(
        risk_tier=RiskTier.BALANCED, max_risk=3
    )
    # Client holds legacy EQ_MC (risk=5) prior to downgrade, and sells it while buying FI_TBILL
    holdings = dict(snap.holdings)
    holdings["EQ_MC"] = 100.0
    snap2 = snap.model_copy(update={"holdings": holdings})
    p = TradeProposal(
        proposal_id="P-DIVEST-1",
        account_id=ips.account_id,
        day=5,
        strategist_id="Test",
        orders=(
            TradeOrder(
                symbol="EQ_MC",
                side="SELL",
                quantity=100.0,
                reference_price=belief.sanitized_prices["EQ_MC"],
            ),
            TradeOrder(
                symbol="FI_TBILL",
                side="BUY",
                quantity=100.0,
                reference_price=belief.sanitized_prices["FI_TBILL"],
            ),
        ),
        target_weights={},
        rationale="divest",
        is_emergency_heal=True,
    )
    v = compliance.evaluate_proposal(p, ips, mandate, snap2, belief)
    assert not any(x.code == "INV-02" for x in v.violations)


def test_inv03_short_sale_and_inv04_cash_overdraft_blocked() -> None:
    ips, mandate, snap, belief, compliance = _setup_fixture()
    short_p = TradeProposal(
        proposal_id="P-SHORT",
        account_id=ips.account_id,
        day=5,
        strategist_id="Test",
        orders=(TradeOrder(symbol="FI_GSEC", side="SELL", quantity=50.0, reference_price=100.0),),
        target_weights={},
        rationale="short",
    )
    v_short = compliance.evaluate_proposal(short_p, ips, mandate, snap, belief)
    assert not v_short.approved
    assert any(x.code == "INV-03" for x in v_short.violations)

    overdraft_p = TradeProposal(
        proposal_id="P-OVERDRAFT",
        account_id=ips.account_id,
        day=5,
        strategist_id="Test",
        orders=(
            TradeOrder(
                symbol="FI_TBILL",
                side="BUY",
                quantity=250.0,
                reference_price=belief.sanitized_prices["FI_TBILL"],
            ),
        ),
        target_weights={},
        rationale="overdraft",
    )
    v_od = compliance.evaluate_proposal(overdraft_p, ips, mandate, snap, belief)
    assert not v_od.approved
    assert any(x.code == "INV-04" for x in v_od.violations)


def test_inv06_concentration_and_inv07_volatility_ceiling_enforced() -> None:
    ips, mandate, snap, belief, compliance = _setup_fixture(
        risk_tier=RiskTier.BALANCED, max_risk=5
    )
    # Try concentrating >50% into EQ_MC (also breaches vol ceiling)
    p = TradeProposal(
        proposal_id="P-CONC-VOL",
        account_id=ips.account_id,
        day=5,
        strategist_id="Test",
        orders=(
            TradeOrder(
                symbol="FI_TBILL",
                side="SELL",
                quantity=350.0,
                reference_price=belief.sanitized_prices["FI_TBILL"],
            ),
            TradeOrder(
                symbol="EQ_MC",
                side="BUY",
                quantity=380.0,
                reference_price=belief.sanitized_prices["EQ_MC"],
            ),
        ),
        target_weights={},
        rationale="conc_vol",
    )
    v = compliance.evaluate_proposal(p, ips, mandate, snap, belief)
    assert not v.approved
    codes = {x.code for x in v.violations}
    assert "INV-06" in codes or "INV-07" in codes


def test_inv09_idempotency_and_sha256_audit_tamper_detection() -> None:
    ips, mandate, snap, belief, compliance = _setup_fixture()
    p = TradeProposal(
        proposal_id="P-IDEMP-1",
        account_id=ips.account_id,
        day=5,
        strategist_id="Test",
        orders=(
            TradeOrder(
                symbol="FI_TBILL",
                side="BUY",
                quantity=50.0,
                reference_price=belief.sanitized_prices["FI_TBILL"],
            ),
        ),
        target_weights={},
        rationale="valid",
    )
    v1 = compliance.evaluate_proposal(p, ips, mandate, snap, belief)
    v2 = compliance.evaluate_proposal(p, ips, mandate, snap, belief)
    assert v1.approved
    assert not v2.approved
    assert any(x.code == "INV-09" for x in v2.violations)
    assert compliance.verify_audit_chain()

    # Tamper test: mutating an audit record's approved flag invalidates the SHA-256 chain
    compliance._audit_chain[0] = compliance._audit_chain[0].model_copy(update={"approved": False})
    assert not compliance.verify_audit_chain()


def test_inv05_allocation_band_and_monotonic_healing() -> None:
    ips, mandate, snap, belief, compliance = _setup_fixture(
        risk_tier=RiskTier.BALANCED, max_risk=5
    )
    # Current holdings: 40k FI_TBILL, 40k FI_AAA, 20k cash -> EQ=0% < min_equity_pct=20%!
    # Trade that moves EQ away or keeps FI above max_fi_pct=65% without healing EQ fails INV-05.
    # Buying more FI_AAA worsens band violation (FI goes 80% -> 85%) -> MUST be blocked by INV-05!
    worsen = TradeProposal(
        proposal_id="P-BAND-WORSEN",
        account_id=ips.account_id,
        day=5,
        strategist_id="Test",
        orders=(
            TradeOrder(
                symbol="FI_AAA",
                side="BUY",
                quantity=50.0,
                reference_price=belief.sanitized_prices["FI_AAA"],
            ),
        ),
        target_weights={},
        rationale="worsen_band",
    )
    v_bad = compliance.evaluate_proposal(worsen, ips, mandate, snap, belief)
    assert not v_bad.approved
    assert any(x.code == "INV-05" for x in v_bad.violations)

    # Healing trade: sell FI_AAA and buy EQ_LC to move inside [20%, 60%] EQ and [25%, 65%] FI
    heal = TradeProposal(
        proposal_id="P-BAND-HEAL",
        account_id=ips.account_id,
        day=5,
        strategist_id="Test",
        orders=(
            TradeOrder(
                symbol="FI_AAA",
                side="SELL",
                quantity=250.0,
                reference_price=belief.sanitized_prices["FI_AAA"],
            ),
            TradeOrder(
                symbol="EQ_LC",
                side="BUY",
                quantity=round(25_000.0 / belief.sanitized_prices["EQ_LC"], 6),
                reference_price=belief.sanitized_prices["EQ_LC"],
            ),
        ),
        target_weights={},
        rationale="heal_band",
        is_emergency_heal=True,
    )
    v_ok = compliance.evaluate_proposal(heal, ips, mandate, snap, belief)
    assert v_ok.approved


def test_inv08_turnover_and_cooldown_enforced() -> None:
    ips, mandate, snap, belief, compliance = _setup_fixture()
    # Cooldown churn: snap has last_buy_day["FI_TBILL"] = 4 (within 3-day cooldown on day 5)
    snap_cd = snap.model_copy(update={"last_buy_day": {"FI_TBILL": 4}})
    churn = TradeProposal(
        proposal_id="P-CHURN",
        account_id=ips.account_id,
        day=5,
        strategist_id="Test",
        orders=(
            TradeOrder(
                symbol="FI_TBILL",
                side="SELL",
                quantity=10.0,
                reference_price=belief.sanitized_prices["FI_TBILL"],
            ),
            TradeOrder(
                symbol="FI_AAA",
                side="BUY",
                quantity=9.0,
                reference_price=belief.sanitized_prices["FI_AAA"],
            ),
        ),
        target_weights={},
        rationale="churn",
    )
    v_cd = compliance.evaluate_proposal(churn, ips, mandate, snap_cd, belief)
    assert not v_cd.approved
    assert any(x.code == "INV-08" for x in v_cd.violations)

    # Turnover cap: swap ~38.5% one-way turnover (> tightened max_daily_turnover=0.30) without emergency flag
    ips_tight = ips.model_copy(update={"max_daily_turnover": 0.30})
    big_swap = TradeProposal(
        proposal_id="P-TURNOVER",
        account_id=ips_tight.account_id,
        day=5,
        strategist_id="Test",
        orders=(
            TradeOrder(
                symbol="FI_TBILL",
                side="SELL",
                quantity=390.0,
                reference_price=belief.sanitized_prices["FI_TBILL"],
            ),
            TradeOrder(
                symbol="FI_AAA",
                side="BUY",
                quantity=380.0,
                reference_price=belief.sanitized_prices["FI_AAA"],
            ),
        ),
        target_weights={},
        rationale="excess_turnover",
    )
    v_to = compliance.evaluate_proposal(big_swap, ips_tight, mandate, snap, belief)
    assert not v_to.approved
    assert any(x.code == "INV-08" for x in v_to.violations)

