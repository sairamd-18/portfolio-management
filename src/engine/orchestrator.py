"""Multi-Agent Simulation Orchestrator: 50 client accounts x 504 trading days."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from src.agents.client_lifecycle import ClientLifecycleAgent
from src.agents.compliance import ComplianceGuardianAgent
from src.agents.execution import ExecutionLedgerAgent
from src.agents.market_regime import MarketRegimeAgent
from src.agents.strategist import AdversarialRogueStrategist, PortfolioStrategistAgent
from src.clients.generator import generate_client_accounts
from src.core.bus import MessageBus
from src.core.math_utils import (
    compute_band_violation,
    compute_class_weights,
    holdings_to_weights,
    is_instrument_eligible,
)
from src.core.types import ClientIPS, MarketTick, PortfolioAccountState, RiskTier
from src.engine.metrics import compute_latency_stats, compute_performance_metrics, compute_twr_series
from src.market.simulator import MarketSimulator
from src.market.universe import INSTRUMENT_BY_SYMBOL


@dataclass
class SimulationReport:
    num_accounts: int
    horizon_days: int
    seed: int
    stress_mode: bool
    elapsed_seconds: float
    throughput_account_days_per_sec: float
    total_aum_start: float
    total_aum_end: float
    aggregate_metrics: Dict[str, float]
    benchmark_60_40_metrics: Dict[str, float]
    tier_metrics: Dict[str, Dict[str, float]]
    rebalance_latency_ms: Dict[str, float]
    account_day_latency_ms: Dict[str, float]
    total_proposals: int
    approved_proposals: int
    rejected_proposals: int
    executed_orders: int
    compliance_breaches_executed: int
    unsuitable_trades_executed: int
    negative_cash_events: int
    short_sale_events: int
    anomalies_sanitized: int
    audit_chain_valid: bool
    bus_message_count: int
    adversarial_blocked: int = 0
    adversarial_total: int = 0
    final_accounts: Optional[List[PortfolioAccountState]] = None
    agg_twr_curve: Optional[List[float]] = None
    bench_curve: Optional[List[float]] = None
    account_details: Optional[List[Dict[str, object]]] = None
    audit_records: Optional[List[Dict[str, object]]] = None


class SimulationOrchestrator:
    """Runs end-to-end continuous multi-agent portfolio management across all client accounts."""

    def __init__(
        self,
        num_accounts: int = 50,
        horizon_days: int = 504,
        market_seed: int = 42,
        client_seed: int = 101,
        stress_mode: bool = False,
        inject_corrupt_ticks: bool = True,
        enable_adversarial_probes: bool = False,
    ) -> None:
        self.num_accounts = num_accounts
        self.horizon_days = horizon_days
        self.market_seed = market_seed
        self.client_seed = client_seed
        self.stress_mode = stress_mode
        self.inject_corrupt_ticks = inject_corrupt_ticks
        self.enable_adversarial_probes = enable_adversarial_probes

        self.bus = MessageBus(retain_history=False)
        self.market_agent = MarketRegimeAgent(self.bus)
        self.lifecycle_agent = ClientLifecycleAgent(self.bus)
        self.strategist_agent = PortfolioStrategistAgent(self.bus, rebalance_cadence_days=15)
        self.compliance_agent = ComplianceGuardianAgent(self.bus)
        self.execution_agent = ExecutionLedgerAgent(self.bus)

        self.clients: List[ClientIPS] = generate_client_accounts(
            num_accounts=num_accounts, seed=client_seed, horizon_days=horizon_days
        )
        self.simulator = MarketSimulator(
            seed=market_seed,
            horizon_days=horizon_days,
            stress_mode=stress_mode,
            inject_corrupt_ticks=inject_corrupt_ticks,
        )

    def run(self) -> SimulationReport:
        t_start = time.perf_counter()
        self.execution_agent.register_accounts(self.clients)
        ticks: List[MarketTick] = self.simulator.generate_series()

        nav_history: Dict[str, List[float]] = {c.account_id: [] for c in self.clients}
        flow_history: Dict[str, List[float]] = {c.account_id: [] for c in self.clients}

        rebalance_latencies_ms: List[float] = []
        account_day_latencies_ms: List[float] = []

        total_proposals = 0
        executed_orders = 0
        compliance_breaches_executed = 0
        unsuitable_trades_executed = 0
        negative_cash_events = 0
        short_sale_events = 0
        adversarial_total = 0
        adversarial_blocked = 0

        # Track Static 60/40 Benchmark (60% EQ_LC, 40% FI_AAA)
        bench_nav = [100.0]
        bench_eq_w = 0.60
        bench_fi_w = 0.40
        prev_clean_prices: Dict[str, float] = {}

        for tick in ticks:
            belief = self.market_agent.process_tick(tick)
            prices = belief.sanitized_prices

            if tick.day > 0:
                r_eq = prices["EQ_LC"] / prev_clean_prices["EQ_LC"] - 1.0
                r_fi = prices["FI_AAA"] / prev_clean_prices["FI_AAA"] - 1.0
                r_eq += tick.dividend_yield_daily.get("EQ_LC", 0.0)
                r_fi += tick.dividend_yield_daily.get("FI_AAA", 0.0)
                bench_nav.append(bench_nav[-1] * (1.0 + bench_eq_w * r_eq + bench_fi_w * r_fi))
            prev_clean_prices = dict(prices)

            for idx, ips in enumerate(self.clients):
                ad_t0 = time.perf_counter()
                pre_snap = self.execution_agent.get_snapshot(ips.account_id)

                # Evaluate mandate & external cashflow for day t
                mandate = self.lifecycle_agent.evaluate(ips, pre_snap, tick.day)

                # Apply daily dividends + scheduled external cashflow + mark-to-market
                acct_state = self.execution_agent.apply_daily_mark_and_flows(
                    account_id=ips.account_id,
                    day=tick.day,
                    tick=tick,
                    belief=belief,
                    external_cashflow=mandate.external_cashflow,
                )

                # Re-evaluate lifecycle in case mark-to-market crossed HWM drawdown trigger
                mandate = self.lifecycle_agent.evaluate(ips, acct_state, tick.day)

                # Strategist proposes trades if triggered
                rb_t0 = time.perf_counter()
                proposal = self.strategist_agent.maybe_propose(
                    ips=ips,
                    mandate=mandate,
                    account=acct_state,
                    belief=belief,
                    account_index=idx,
                )

                if proposal is not None:
                    total_proposals += 1
                    pre_w, pre_cw, _ = holdings_to_weights(
                        acct_state.cash, acct_state.holdings, prices
                    )
                    pre_band_viol = compute_band_violation(
                        compute_class_weights(pre_w, pre_cw), ips, mandate
                    )
                    verdict = self.compliance_agent.evaluate_proposal(
                        proposal=proposal,
                        ips=ips,
                        mandate=mandate,
                        account=acct_state,
                        belief=belief,
                    )
                    receipt = self.execution_agent.execute_proposal(
                        proposal=proposal, verdict=verdict, belief=belief
                    )
                    rebalance_latencies_ms.append((time.perf_counter() - rb_t0) * 1000.0)

                    if receipt.status == "EXECUTED":
                        executed_orders += receipt.filled_count
                        # Independent post-trade suitability & compliance audit check
                        for o in proposal.orders:
                            if o.side == "BUY" and not is_instrument_eligible(
                                INSTRUMENT_BY_SYMBOL[o.symbol], ips, mandate
                            ):
                                unsuitable_trades_executed += 1
                        post_snap = self.execution_agent.get_snapshot(ips.account_id)
                        post_w, post_cw, _ = holdings_to_weights(
                            post_snap.cash, post_snap.holdings, prices
                        )
                        post_class_w = compute_class_weights(post_w, post_cw)
                        post_band_viol = compute_band_violation(post_class_w, ips, mandate)
                        # Check for negative cash, short sales, or newly introduced/worsened band breach
                        if post_snap.cash < -1e-6:
                            negative_cash_events += 1
                        if any(q < -1e-9 for q in post_snap.holdings.values()):
                            short_sale_events += 1
                        if pre_band_viol <= 1e-4:
                            if post_band_viol > 5e-4:
                                compliance_breaches_executed += 1
                        elif post_band_viol > pre_band_viol + 1e-4:
                            compliance_breaches_executed += 1
                        acct_state = post_snap

                # Optional red-team adversarial probes on select days
                if self.enable_adversarial_probes and tick.day in (50, 150, 250, 350, 450) and idx < 5:
                    hostile_list = AdversarialRogueStrategist.generate_hostile_proposals(
                        ips, acct_state, belief, tick.day
                    )
                    for hp in hostile_list:
                        adversarial_total += 1
                        total_proposals += 1
                        hv = self.compliance_agent.evaluate_proposal(
                            hp, ips, mandate, acct_state, belief
                        )
                        if not hv.approved:
                            adversarial_blocked += 1
                        else:
                            compliance_breaches_executed += 1

                nav_history[ips.account_id].append(acct_state.nav)
                flow_history[ips.account_id].append(
                    mandate.external_cashflow if tick.day > 0 else 0.0
                )
                account_day_latencies_ms.append((time.perf_counter() - ad_t0) * 1000.0)

        elapsed = time.perf_counter() - t_start
        final_accounts = [self.execution_agent.get_snapshot(c.account_id) for c in self.clients]

        # Compute aggregate AUM-weighted TWR and per-tier TWR metrics
        agg_nav = np.sum(np.array([nav_history[c.account_id] for c in self.clients]), axis=0)
        agg_flows = np.sum(np.array([flow_history[c.account_id] for c in self.clients]), axis=0)
        agg_twr = compute_twr_series(agg_nav, agg_flows)
        agg_metrics = compute_performance_metrics(agg_twr)
        agg_twr_curve = [100.0]
        for r in agg_twr:
            agg_twr_curve.append(round(agg_twr_curve[-1] * (1.0 + float(r)), 4))

        bench_rets = np.diff(np.asarray(bench_nav)) / np.asarray(bench_nav[:-1])
        bench_metrics = compute_performance_metrics(bench_rets)
        bench_curve = [round(float(v), 4) for v in bench_nav]

        last_prices = prev_clean_prices
        account_details: List[Dict[str, object]] = []
        for ips, snap in zip(self.clients, final_accounts):
            w, cw, _ = holdings_to_weights(snap.cash, snap.holdings, last_prices)
            class_w = compute_class_weights(w, cw)
            account_details.append(
                {
                    "account_id": ips.account_id,
                    "client_name": ips.client_name,
                    "risk_tier": ips.risk_tier.value,
                    "initial_capital": round(ips.initial_capital, 2),
                    "nav": round(snap.nav, 2),
                    "cash": round(snap.cash, 2),
                    "drawdown": round(snap.drawdown, 5),
                    "fees": round(snap.cumulative_fees, 2),
                    "slippage": round(snap.cumulative_slippage, 2),
                    "class_weights": {k: round(v, 4) for k, v in class_w.items()},
                    "bands": {
                        "EQUITY": [ips.min_equity_pct, ips.max_equity_pct],
                        "FIXED_INCOME": [ips.min_fi_pct, ips.max_fi_pct],
                        "ALTERNATIVE": [ips.min_alt_pct, ips.max_alt_pct],
                        "CASH": [ips.min_cash_pct, ips.max_cash_pct],
                    },
                    "holdings": {k: round(v, 4) for k, v in snap.holdings.items() if v > 1e-4},
                }
            )

        chain = self.compliance_agent.audit_chain
        rejections = [rec for rec in chain if not rec.approved]
        recent_ok = [rec for rec in chain if rec.approved][-40:]
        audit_records = [
            {
                "day": rec.day,
                "account_id": rec.account_id,
                "proposal_id": rec.proposal_id,
                "approved": rec.approved,
                "violations": [f"{v.code}: {v.description}" for v in rec.violations],
                "projected_vol": rec.projected_volatility,
                "worst_case_cash": rec.worst_case_cash,
                "audit_hash": rec.audit_hash[:16],
            }
            for rec in (rejections[:80] + recent_ok)
        ]

        tier_metrics: Dict[str, Dict[str, float]] = {}
        for tier in RiskTier:
            tier_clients = [c for c in self.clients if c.risk_tier == tier]
            if not tier_clients:
                continue
            t_nav = np.sum(np.array([nav_history[c.account_id] for c in tier_clients]), axis=0)
            t_flows = np.sum(np.array([flow_history[c.account_id] for c in tier_clients]), axis=0)
            t_twr = compute_twr_series(t_nav, t_flows)
            tier_metrics[tier.value] = compute_performance_metrics(t_twr)

        return SimulationReport(
            num_accounts=self.num_accounts,
            horizon_days=self.horizon_days,
            seed=self.market_seed,
            stress_mode=self.stress_mode,
            elapsed_seconds=elapsed,
            throughput_account_days_per_sec=(self.num_accounts * (self.horizon_days + 1)) / max(elapsed, 1e-6),
            total_aum_start=sum(c.initial_capital for c in self.clients),
            total_aum_end=sum(a.nav for a in final_accounts),
            aggregate_metrics=agg_metrics,
            benchmark_60_40_metrics=bench_metrics,
            tier_metrics=tier_metrics,
            rebalance_latency_ms=compute_latency_stats(rebalance_latencies_ms),
            account_day_latency_ms=compute_latency_stats(account_day_latencies_ms),
            total_proposals=total_proposals,
            approved_proposals=self.compliance_agent.approved_count,
            rejected_proposals=self.compliance_agent.rejected_count,
            executed_orders=executed_orders,
            compliance_breaches_executed=compliance_breaches_executed,
            unsuitable_trades_executed=unsuitable_trades_executed,
            negative_cash_events=negative_cash_events,
            short_sale_events=short_sale_events,
            anomalies_sanitized=len(self.market_agent.anomalies_caught),
            audit_chain_valid=self.compliance_agent.verify_audit_chain(),
            bus_message_count=self.bus.count(),
            adversarial_blocked=adversarial_blocked,
            adversarial_total=adversarial_total,
            final_accounts=final_accounts,
            agg_twr_curve=agg_twr_curve,
            bench_curve=bench_curve,
            account_details=account_details,
            audit_records=audit_records,
        )
