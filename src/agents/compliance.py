"""Risk & Compliance Guardian Agent: deterministic zero-trust invariant gatekeeper."""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Dict, List, Set

from src.core.bus import MessageBus
from src.core.math_utils import (
    compute_band_violation,
    compute_class_weights,
    compute_portfolio_volatility,
    holdings_to_weights,
    is_instrument_eligible,
    simulate_orders_worst_case,
)
from src.core.types import (
    AgentMessage,
    ClientIPS,
    ClientMandateState,
    ComplianceVerdict,
    ComplianceViolation,
    MarketBeliefState,
    PortfolioAccountState,
    TradeProposal,
)
from src.market.universe import INSTRUMENT_BY_SYMBOL


class ComplianceGuardianAgent:
    """Independent, non-overridable pre-trade compliance & suitability gatekeeper."""

    def __init__(self, bus: MessageBus) -> None:
        self.bus = bus
        self._lock = threading.Lock()
        self._seen_proposal_ids: Set[str] = set()
        self._last_hash: str = "GENESIS_0000000000000000000000000000000000000000"
        self._audit_chain: List[ComplianceVerdict] = []
        self._approved_count = 0
        self._rejected_count = 0

    @property
    def approved_count(self) -> int:
        with self._lock:
            return self._approved_count

    @property
    def rejected_count(self) -> int:
        with self._lock:
            return self._rejected_count

    @property
    def audit_chain(self) -> List[ComplianceVerdict]:
        with self._lock:
            return list(self._audit_chain)

    def verify_audit_chain(self) -> bool:
        """Verify cryptographic integrity of the entire SHA-256 compliance audit log."""
        with self._lock:
            expected_prev = "GENESIS_0000000000000000000000000000000000000000"
            for rec in self._audit_chain:
                if rec.prev_audit_hash != expected_prev:
                    return False
                recomputed = self._compute_hash(
                    prev_hash=rec.prev_audit_hash,
                    proposal_id=rec.proposal_id,
                    account_id=rec.account_id,
                    day=rec.day,
                    approved=rec.approved,
                    violation_codes=[v.code for v in rec.violations],
                    worst_case_cash=rec.worst_case_cash,
                )
                if rec.audit_hash != recomputed:
                    return False
                expected_prev = rec.audit_hash
            return True

    def evaluate_proposal(
        self,
        proposal: TradeProposal,
        ips: ClientIPS,
        mandate: ClientMandateState,
        account: PortfolioAccountState,
        belief: MarketBeliefState,
    ) -> ComplianceVerdict:
        violations: List[ComplianceViolation] = []
        prices = belief.sanitized_prices

        with self._lock:
            # INV-09: Proposal idempotency check
            if proposal.proposal_id in self._seen_proposal_ids:
                violations.append(
                    ComplianceViolation(
                        code="INV-09",
                        description=f"Duplicate proposal_id {proposal.proposal_id}",
                    )
                )
            else:
                self._seen_proposal_ids.add(proposal.proposal_id)

        # INV-01: Active KYC & Account Freeze Gate
        if not mandate.kyc_active or mandate.account_frozen:
            violations.append(
                ComplianceViolation(
                    code="INV-01",
                    description="Account KYC inactive or account frozen",
                )
            )

        # INV-02 & INV-03 & INV-08 (same-batch flip / cooldown)
        seen_sides: Dict[str, str] = {}
        for order in proposal.orders:
            inst = INSTRUMENT_BY_SYMBOL.get(order.symbol)
            if inst is None:
                violations.append(
                    ComplianceViolation(
                        code="INV-02",
                        description=f"Unknown symbol {order.symbol}",
                        symbol=order.symbol,
                    )
                )
                continue

            if order.symbol in seen_sides and seen_sides[order.symbol] != order.side:
                violations.append(
                    ComplianceViolation(
                        code="INV-08",
                        description=f"Intraday buy/sell flip on {order.symbol}",
                        symbol=order.symbol,
                    )
                )
            seen_sides[order.symbol] = order.side

            if order.side == "BUY" and not is_instrument_eligible(inst, ips, mandate):
                violations.append(
                    ComplianceViolation(
                        code="INV-02",
                        description=(
                            f"Unsuitable or restricted BUY on {order.symbol} "
                            f"(rating={inst.risk_rating}, max={mandate.effective_max_risk_rating})"
                        ),
                        symbol=order.symbol,
                    )
                )

            if not proposal.is_emergency_heal and ips.cooldown_days > 0:
                if order.side == "BUY":
                    last_sell = account.last_sell_day.get(order.symbol)
                    if last_sell is not None and (proposal.day - last_sell) < ips.cooldown_days:
                        violations.append(
                            ComplianceViolation(
                                code="INV-08",
                                description=f"Buy within cooldown after sell on {order.symbol}",
                                symbol=order.symbol,
                            )
                        )
                else:
                    last_buy = account.last_buy_day.get(order.symbol)
                    if last_buy is not None and (proposal.day - last_buy) < ips.cooldown_days:
                        violations.append(
                            ComplianceViolation(
                                code="INV-08",
                                description=f"Sell within cooldown after buy on {order.symbol}",
                                symbol=order.symbol,
                            )
                        )

        # Simulate worst-case execution state
        worst_cash, post_holdings, traded_notional = simulate_orders_worst_case(
            cash=account.cash,
            holdings=account.holdings,
            orders=proposal.orders,
            prices=prices,
            slippage_buffer_bps=2.0,
        )

        # INV-03: Zero short-selling
        for sym, qty in post_holdings.items():
            if qty < -1e-9:
                violations.append(
                    ComplianceViolation(
                        code="INV-03",
                        description=f"Short-sale / negative quantity on {sym}: {qty:.6f}",
                        symbol=sym,
                    )
                )

        # INV-04: Cash conservation & liquidity buffer
        if worst_cash < -1e-6:
            violations.append(
                ComplianceViolation(
                    code="INV-04",
                    description=f"Negative worst-case cash {worst_cash:.2f}",
                )
            )

        curr_w, curr_cash_w, curr_nav = holdings_to_weights(account.cash, account.holdings, prices)
        post_w, post_cash_w, post_nav = holdings_to_weights(
            max(worst_cash, 0.0), {k: max(v, 0.0) for k, v in post_holdings.items()}, prices
        )

        if curr_cash_w >= mandate.effective_min_cash_pct - 1e-5:
            if post_cash_w < mandate.effective_min_cash_pct - 1e-4:
                violations.append(
                    ComplianceViolation(
                        code="INV-04",
                        description=(
                            f"Cash buffer breach: post={post_cash_w:.4f} < "
                            f"min={mandate.effective_min_cash_pct:.4f}"
                        ),
                    )
                )
        elif post_cash_w < curr_cash_w - 1e-5:
            violations.append(
                ComplianceViolation(
                    code="INV-04",
                    description="Cannot further deplete cash while below min cash floor",
                )
            )

        # INV-05: Asset-class allocation bands & monotonic healing
        curr_class_w = compute_class_weights(curr_w, curr_cash_w)
        post_class_w = compute_class_weights(post_w, post_cash_w)
        curr_band_viol = compute_band_violation(curr_class_w, ips, mandate)
        post_band_viol = compute_band_violation(post_class_w, ips, mandate)

        if curr_band_viol <= 1e-5:
            if post_band_viol > 1e-4:
                violations.append(
                    ComplianceViolation(
                        code="INV-05",
                        description=f"Allocation band breach introduced: {post_band_viol:.5f}",
                    )
                )
        elif post_band_viol > curr_band_viol + 1e-5:
            violations.append(
                ComplianceViolation(
                    code="INV-05",
                    description=(
                        f"Worsened existing band breach: {curr_band_viol:.5f} -> {post_band_viol:.5f}"
                    ),
                )
            )

        # INV-06: Single-asset concentration cap
        buy_symbols = {o.symbol for o in proposal.orders if o.side == "BUY"}
        for sym, pw in post_w.items():
            cw = curr_w.get(sym, 0.0)
            if cw <= ips.max_single_asset_pct + 1e-5:
                if pw > ips.max_single_asset_pct + 2e-4:
                    violations.append(
                        ComplianceViolation(
                            code="INV-06",
                            description=f"Concentration cap breach on {sym}: {pw:.4f} > {ips.max_single_asset_pct:.4f}",
                            symbol=sym,
                        )
                    )
            elif sym in buy_symbols or pw > cw + 5e-4:
                violations.append(
                    ComplianceViolation(
                        code="INV-06",
                        description=f"Added to overweight position {sym}: {cw:.4f} -> {pw:.4f}",
                        symbol=sym,
                    )
                )

        # INV-07: Ex-ante volatility ceiling
        curr_vol = compute_portfolio_volatility(curr_w, belief)
        post_vol = compute_portfolio_volatility(post_w, belief)
        if curr_vol <= mandate.effective_max_volatility + 1e-5:
            if post_vol > mandate.effective_max_volatility + 2e-4:
                violations.append(
                    ComplianceViolation(
                        code="INV-07",
                        description=(
                            f"Volatility ceiling breach: {post_vol:.4f} > "
                            f"{mandate.effective_max_volatility:.4f}"
                        ),
                    )
                )
        elif post_vol > curr_vol + 1e-5:
            violations.append(
                ComplianceViolation(
                    code="INV-07",
                    description=f"Increased volatility while over ceiling: {curr_vol:.4f} -> {post_vol:.4f}",
                )
            )

        # INV-08: Daily turnover ceiling
        turnover = traded_notional / (2.0 * max(curr_nav, 1.0))
        if not (proposal.is_initial_deployment or proposal.is_emergency_heal):
            if turnover > ips.max_daily_turnover + 1e-4:
                violations.append(
                    ComplianceViolation(
                        code="INV-08",
                        description=f"Turnover limit exceeded: {turnover:.4f} > {ips.max_daily_turnover:.4f}",
                    )
                )

        approved = len(violations) == 0

        with self._lock:
            prev_hash = self._last_hash
            audit_hash = self._compute_hash(
                prev_hash=prev_hash,
                proposal_id=proposal.proposal_id,
                account_id=proposal.account_id,
                day=proposal.day,
                approved=approved,
                violation_codes=[v.code for v in violations],
                worst_case_cash=worst_cash,
            )
            verdict = ComplianceVerdict(
                proposal_id=proposal.proposal_id,
                account_id=proposal.account_id,
                day=proposal.day,
                approved=approved,
                violations=tuple(violations),
                worst_case_cash=round(worst_cash, 4),
                projected_volatility=round(post_vol, 6),
                projected_band_violation=round(post_band_viol, 6),
                audit_hash=audit_hash,
                prev_audit_hash=prev_hash,
            )
            self._last_hash = audit_hash
            self._audit_chain.append(verdict)
            if approved:
                self._approved_count += 1
            else:
                self._rejected_count += 1

        self.bus.publish(
            AgentMessage(
                topic="compliance.verdict",
                sender="ComplianceGuardianAgent",
                day=proposal.day,
                payload_type="ComplianceVerdict",
                summary=f"{proposal.account_id} approved={approved} viol={len(violations)}",
            )
        )
        return verdict

    @staticmethod
    def _compute_hash(
        prev_hash: str,
        proposal_id: str,
        account_id: str,
        day: int,
        approved: bool,
        violation_codes: List[str],
        worst_case_cash: float,
    ) -> str:
        payload = json.dumps(
            {
                "prev": prev_hash,
                "pid": proposal_id,
                "aid": account_id,
                "day": day,
                "ok": approved,
                "codes": violation_codes,
                "wc_cash": round(worst_case_cash, 4),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
