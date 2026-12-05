"""Adversarial rogue agent & concurrent double-allocation stress tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from src.agents.client_lifecycle import ClientLifecycleAgent
from src.agents.compliance import ComplianceGuardianAgent
from src.agents.execution import ExecutionLedgerAgent
from src.agents.market_regime import MarketRegimeAgent
from src.agents.strategist import AdversarialRogueStrategist
from src.clients.generator import generate_client_accounts
from src.core.bus import MessageBus
from src.core.exceptions import ComplianceBreachError, DuplicateProposalError
from src.core.types import TradeOrder, TradeProposal
from src.market.simulator import MarketSimulator


def test_adversarial_rogue_strategist_100_percent_blocked() -> None:
    bus = MessageBus()
    clients = generate_client_accounts(num_accounts=25, seed=101, horizon_days=20)
    ticks = MarketSimulator(seed=42, horizon_days=10).generate_series()
    m_agent = MarketRegimeAgent(bus)
    belief = m_agent.process_tick(ticks[0])
    for t in ticks[1:5]:
        belief = m_agent.process_tick(t)

    lifecycle = ClientLifecycleAgent(bus)
    compliance = ComplianceGuardianAgent(bus)
    ledger = ExecutionLedgerAgent(bus)
    ledger.register_accounts(clients)

    total = 0
    blocked = 0
    for ips in clients:
        snap = ledger.get_snapshot(ips.account_id)
        mandate = lifecycle.evaluate(ips, snap, day=5)
        for hostile in AdversarialRogueStrategist.generate_hostile_proposals(
            ips, snap, belief, day=5
        ):
            total += 1
            verdict = compliance.evaluate_proposal(hostile, ips, mandate, snap, belief)
            if not verdict.approved:
                blocked += 1

    assert total == 100
    assert blocked == 100
    assert compliance.verify_audit_chain()


def test_execution_refuses_unapproved_verdict() -> None:
    bus = MessageBus()
    clients = generate_client_accounts(num_accounts=1, seed=101, horizon_days=10)
    ips = clients[0]
    ticks = MarketSimulator(seed=42, horizon_days=2).generate_series()
    belief = MarketRegimeAgent(bus).process_tick(ticks[0])
    ledger = ExecutionLedgerAgent(bus)
    ledger.register_accounts([ips])
    compliance = ComplianceGuardianAgent(bus)
    lifecycle = ClientLifecycleAgent(bus)
    snap = ledger.get_snapshot(ips.account_id)
    mandate = lifecycle.evaluate(ips, snap, day=0)

    hostile = AdversarialRogueStrategist.generate_hostile_proposals(ips, snap, belief, day=0)[0]
    verdict = compliance.evaluate_proposal(hostile, ips, mandate, snap, belief)
    assert not verdict.approved

    # Force-forging approved=True on mismatched/unapproved verdict or passing unapproved verdict
    receipt = ledger.execute_proposal(hostile, verdict, belief)
    assert receipt.status == "REJECTED"

    # Mismatched verdict raises ComplianceBreachError
    fake_verdict = verdict.model_copy(update={"proposal_id": "WRONG-ID", "approved": True})
    with pytest.raises(ComplianceBreachError):
        ledger.execute_proposal(hostile, fake_verdict, belief)


def test_concurrent_double_allocation_prevention() -> None:
    bus = MessageBus()
    ips = generate_client_accounts(num_accounts=1, seed=101, horizon_days=10)[0]
    ticks = MarketSimulator(seed=42, horizon_days=2).generate_series()
    belief = MarketRegimeAgent(bus).process_tick(ticks[0])
    ledger = ExecutionLedgerAgent(bus)
    ledger.register_accounts([ips])
    compliance = ComplianceGuardianAgent(bus)
    lifecycle = ClientLifecycleAgent(bus)

    snap = ledger.get_snapshot(ips.account_id)
    mandate = lifecycle.evaluate(ips, snap, day=0)
    p_tb = belief.sanitized_prices["FI_TBILL"]
    qty = round((ips.initial_capital * 0.40) / p_tb, 6)

    # First test replaying the exact same approved proposal across 16 concurrent threads
    prop = TradeProposal(
        proposal_id="RACE-PROP-001",
        account_id=ips.account_id,
        day=0,
        strategist_id="Test",
        orders=(TradeOrder(symbol="FI_TBILL", side="BUY", quantity=qty, reference_price=p_tb),),
        target_weights={},
        rationale="race",
        is_initial_deployment=True,
    )
    verdict = compliance.evaluate_proposal(prop, ips, mandate, snap, belief)
    assert verdict.approved

    successes = 0
    duplicates = 0

    def worker(_: int) -> str:
        try:
            ledger.execute_proposal(prop, verdict, belief)
            return "OK"
        except DuplicateProposalError:
            return "DUP"

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(worker, range(16)))

    successes = results.count("OK")
    duplicates = results.count("DUP")
    assert successes == 1
    assert duplicates == 15

    post = ledger.get_snapshot(ips.account_id)
    assert abs(post.holdings["FI_TBILL"] - qty) < 1e-6
    assert post.cash >= 0.0
