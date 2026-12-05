"""Execution & Double-Entry Ledger Settlement Agent with atomic per-account locking."""

from __future__ import annotations

import threading
from typing import Dict, List, Set

from src.core.bus import MessageBus
from src.core.exceptions import (
    ComplianceBreachError,
    DuplicateProposalError,
    InvariantViolationError,
)
from src.core.types import (
    AgentMessage,
    ClientIPS,
    ExecutionReceipt,
    MarketBeliefState,
    MarketTick,
    PortfolioAccountState,
    TradeProposal,
    ComplianceVerdict,
)
from src.market.universe import INSTRUMENT_BY_SYMBOL, UNIVERSE_SYMBOLS


class _MutableAccountLedger:
    def __init__(self, ips: ClientIPS) -> None:
        self.account_id = ips.account_id
        self.day = 0
        self.cash = float(ips.initial_capital)
        self.holdings: Dict[str, float] = {sym: 0.0 for sym in UNIVERSE_SYMBOLS}
        self.nav = float(ips.initial_capital)
        self.high_water_mark = float(ips.initial_capital)
        self.drawdown = 0.0
        self.last_buy_day: Dict[str, int] = {}
        self.last_sell_day: Dict[str, int] = {}
        self.cumulative_fees = 0.0
        self.cumulative_slippage = 0.0
        self.cumulative_external_flows = 0.0
        self.cumulative_dividends = 0.0
        self.cumulative_turnover = 0.0

    def snapshot(self) -> PortfolioAccountState:
        return PortfolioAccountState(
            account_id=self.account_id,
            day=self.day,
            cash=self.cash,
            holdings=dict(self.holdings),
            nav=self.nav,
            high_water_mark=self.high_water_mark,
            drawdown=self.drawdown,
            last_buy_day=dict(self.last_buy_day),
            last_sell_day=dict(self.last_sell_day),
            cumulative_fees=self.cumulative_fees,
            cumulative_slippage=self.cumulative_slippage,
            cumulative_external_flows=self.cumulative_external_flows,
            cumulative_dividends=self.cumulative_dividends,
            cumulative_turnover=self.cumulative_turnover,
        )


class ExecutionLedgerAgent:
    """Thread-safe atomic settlement engine enforcing double-entry cash & share invariants."""

    def __init__(self, bus: MessageBus) -> None:
        self.bus = bus
        self._ledgers: Dict[str, _MutableAccountLedger] = {}
        self._locks: Dict[str, threading.RLock] = {}
        self._executed_proposals: Set[str] = set()
        self._global_lock = threading.Lock()

    def register_accounts(self, accounts: List[ClientIPS]) -> None:
        with self._global_lock:
            for ips in accounts:
                self._ledgers[ips.account_id] = _MutableAccountLedger(ips)
                self._locks[ips.account_id] = threading.RLock()

    def get_snapshot(self, account_id: str) -> PortfolioAccountState:
        with self._locks[account_id]:
            return self._ledgers[account_id].snapshot()

    def apply_daily_mark_and_flows(
        self,
        account_id: str,
        day: int,
        tick: MarketTick,
        belief: MarketBeliefState,
        external_cashflow: float,
    ) -> PortfolioAccountState:
        prices = belief.sanitized_prices
        with self._locks[account_id]:
            acct = self._ledgers[account_id]
            acct.day = day

            # 1. Accrue daily dividends/coupons on Day >= 1
            if day > 0:
                div_cash = 0.0
                for sym, qty in acct.holdings.items():
                    if qty > 0.0:
                        y_daily = tick.dividend_yield_daily.get(sym, 0.0)
                        div_cash += qty * prices[sym] * y_daily
                acct.cash += div_cash
                acct.cumulative_dividends += div_cash

            # 2. Apply scheduled external deposit / withdrawal
            if external_cashflow != 0.0:
                if external_cashflow < 0.0 and acct.cash + external_cashflow < 0.0:
                    # Liquidate holdings orderly to fund redemption without ever overdrafting
                    shortfall = -(acct.cash + external_cashflow)
                    self._raise_cash_for_redemption(acct, shortfall, prices, day)
                acct.cash += external_cashflow
                acct.cumulative_external_flows += external_cashflow

            if acct.cash < -1e-6:
                raise InvariantViolationError(
                    f"Negative cash after daily flows on {account_id} day={day}: {acct.cash}"
                )
            acct.cash = max(acct.cash, 0.0)

            self._recompute_nav_and_assert(acct, prices)
            return acct.snapshot()

    def execute_proposal(
        self,
        proposal: TradeProposal,
        verdict: ComplianceVerdict,
        belief: MarketBeliefState,
    ) -> ExecutionReceipt:
        if verdict.proposal_id != proposal.proposal_id or verdict.account_id != proposal.account_id:
            raise ComplianceBreachError("Mismatched verdict for proposal")

        if not verdict.approved:
            reasons = tuple(f"{v.code}: {v.description}" for v in verdict.violations)
            return ExecutionReceipt(
                proposal_id=proposal.proposal_id,
                account_id=proposal.account_id,
                day=proposal.day,
                status="REJECTED",
                filled_count=0,
                total_fees=0.0,
                total_slippage=0.0,
                post_cash=self.get_snapshot(proposal.account_id).cash,
                post_nav=self.get_snapshot(proposal.account_id).nav,
                rejection_reasons=reasons,
            )

        if not proposal.orders:
            snap = self.get_snapshot(proposal.account_id)
            return ExecutionReceipt(
                proposal_id=proposal.proposal_id,
                account_id=proposal.account_id,
                day=proposal.day,
                status="NOOP",
                filled_count=0,
                total_fees=0.0,
                total_slippage=0.0,
                post_cash=snap.cash,
                post_nav=snap.nav,
            )

        prices = belief.sanitized_prices
        lock = self._locks[proposal.account_id]
        with lock:
            if proposal.proposal_id in self._executed_proposals:
                raise DuplicateProposalError(
                    f"Double-allocation blocked: proposal {proposal.proposal_id} already executed"
                )
            self._executed_proposals.add(proposal.proposal_id)

            acct = self._ledgers[proposal.account_id]
            pre_nav = acct.cash + sum(acct.holdings[s] * prices[s] for s in UNIVERSE_SYMBOLS)

            sells = [o for o in proposal.orders if o.side == "SELL"]
            buys = [o for o in proposal.orders if o.side == "BUY"]

            total_fees = 0.0
            total_slippage = 0.0
            traded_notional = 0.0
            filled_count = 0

            # Execute SELLS first to settle cash proceeds deterministically
            for order in sells:
                inst = INSTRUMENT_BY_SYMBOL[order.symbol]
                mid_p = prices[order.symbol]
                available = acct.holdings.get(order.symbol, 0.0)
                if order.quantity > available + 1e-8:
                    raise InvariantViolationError(
                        f"Short sale attempted in execution on {proposal.account_id} {order.symbol}"
                    )
                qty = min(order.quantity, available)
                gross = qty * mid_p
                slippage = gross * (inst.half_spread_bps / 10_000.0)
                fee = gross * (inst.fee_bps / 10_000.0)
                net_proceeds = gross - slippage - fee

                acct.holdings[order.symbol] = max(0.0, available - qty)
                acct.cash += net_proceeds
                acct.last_sell_day[order.symbol] = proposal.day

                total_fees += fee
                total_slippage += slippage
                traded_notional += gross
                filled_count += 1

            # Execute BUYS after SELL settlement
            for order in buys:
                inst = INSTRUMENT_BY_SYMBOL[order.symbol]
                mid_p = prices[order.symbol]
                gross = order.quantity * mid_p
                slippage = gross * (inst.half_spread_bps / 10_000.0)
                fee = gross * (inst.fee_bps / 10_000.0)
                total_cost = gross + slippage + fee

                if total_cost > acct.cash + 1e-6:
                    raise InvariantViolationError(
                        f"Cash overdraft in execution on {proposal.account_id}: "
                        f"cost={total_cost:.2f} > cash={acct.cash:.2f}"
                    )

                acct.cash = max(0.0, acct.cash - total_cost)
                acct.holdings[order.symbol] = acct.holdings.get(order.symbol, 0.0) + order.quantity
                acct.last_buy_day[order.symbol] = proposal.day

                total_fees += fee
                total_slippage += slippage
                traded_notional += gross
                filled_count += 1

            acct.cumulative_fees += total_fees
            acct.cumulative_slippage += total_slippage
            acct.cumulative_turnover += traded_notional / (2.0 * max(pre_nav, 1.0))

            self._recompute_nav_and_assert(acct, prices)

            receipt = ExecutionReceipt(
                proposal_id=proposal.proposal_id,
                account_id=proposal.account_id,
                day=proposal.day,
                status="EXECUTED",
                filled_count=filled_count,
                total_fees=round(total_fees, 4),
                total_slippage=round(total_slippage, 4),
                post_cash=acct.cash,
                post_nav=acct.nav,
            )

        self.bus.publish(
            AgentMessage(
                topic="execution.receipt",
                sender="ExecutionLedgerAgent",
                day=proposal.day,
                payload_type="ExecutionReceipt",
                summary=f"{proposal.account_id} filled={filled_count} nav={receipt.post_nav:.2f}",
            )
        )
        return receipt

    def _raise_cash_for_redemption(
        self,
        acct: _MutableAccountLedger,
        needed_cash: float,
        prices: Dict[str, float],
        day: int,
    ) -> None:
        # Sell lowest-cost liquid instruments first (FI_TBILL, FI_AAA, then rest)
        priority = ["FI_TBILL", "FI_AAA", "FI_GSEC", "ALT_GOLD", "EQ_LC", "EQ_VAL"] + [
            s for s in UNIVERSE_SYMBOLS if s not in {"FI_TBILL", "FI_AAA", "FI_GSEC", "ALT_GOLD", "EQ_LC", "EQ_VAL"}
        ]
        remaining = needed_cash
        for sym in priority:
            if remaining <= 1e-6:
                break
            qty = acct.holdings.get(sym, 0.0)
            if qty <= 1e-9:
                continue
            inst = INSTRUMENT_BY_SYMBOL[sym]
            mid_p = prices[sym]
            net_factor = 1.0 - (inst.half_spread_bps + inst.fee_bps) / 10_000.0
            max_net_proceeds = qty * mid_p * net_factor
            if max_net_proceeds <= remaining:
                sell_qty = qty
                net_raised = max_net_proceeds
            else:
                sell_qty = remaining / (mid_p * net_factor)
                net_raised = remaining
            gross = sell_qty * mid_p
            acct.holdings[sym] = max(0.0, qty - sell_qty)
            acct.cash += net_raised
            acct.cumulative_fees += gross * (inst.fee_bps / 10_000.0)
            acct.cumulative_slippage += gross * (inst.half_spread_bps / 10_000.0)
            acct.last_sell_day[sym] = day
            remaining -= net_raised

    @staticmethod
    def _recompute_nav_and_assert(
        acct: _MutableAccountLedger,
        prices: Dict[str, float],
    ) -> None:
        if acct.cash < -1e-6:
            raise InvariantViolationError(f"Negative cash invariant failed: {acct.cash}")
        for sym, qty in acct.holdings.items():
            if qty < -1e-9:
                raise InvariantViolationError(f"Negative holding invariant failed: {sym}={qty}")

        holdings_val = sum(acct.holdings[s] * prices[s] for s in UNIVERSE_SYMBOLS)
        acct.nav = acct.cash + holdings_val
        if acct.nav > acct.high_water_mark:
            acct.high_water_mark = acct.nav
        if acct.high_water_mark > 1e-9:
            acct.drawdown = max(0.0, (acct.high_water_mark - acct.nav) / acct.high_water_mark)
        else:
            acct.drawdown = 0.0
