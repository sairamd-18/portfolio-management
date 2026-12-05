"""Client Lifecycle & Suitability Agent: cashflows, KYC gates, liquidity staging, HWM de-risking."""

from __future__ import annotations

from typing import List

from src.core.bus import MessageBus
from src.core.types import (
    AgentMessage,
    ClientIPS,
    ClientMandateState,
    PortfolioAccountState,
)


class ClientLifecycleAgent:
    """Evaluates dynamic client constraints, KYC status, liquidity staging, and drawdown triggers."""

    def __init__(self, bus: MessageBus) -> None:
        self.bus = bus

    def evaluate(
        self,
        ips: ClientIPS,
        account: PortfolioAccountState,
        day: int,
    ) -> ClientMandateState:
        reasons: List[str] = []

        # 1. Dynamic KYC gate
        kyc_active = ips.kyc_verified
        if ips.kyc_expiry_day is not None and day >= ips.kyc_expiry_day:
            if ips.kyc_renew_day is None or day < ips.kyc_renew_day:
                kyc_active = False
                reasons.append("KYC_EXPIRED")

        # 2. Scheduled external cashflow on this day
        ext_flow = ips.scheduled_cashflows.get(day, 0.0)
        if ext_flow != 0.0:
            reasons.append(f"CASHFLOW({ext_flow:+.0f})")

        eff_min_cash = ips.min_cash_pct
        eff_max_cash = ips.max_cash_pct
        eff_max_eq = ips.max_equity_pct
        eff_max_vol = ips.max_volatility
        eff_max_risk = ips.max_risk_rating
        emergency_derisk = False

        # 3. Risk-tier downgrade event (mid-horizon suitability tightening)
        if ips.downgrade_day is not None and day >= ips.downgrade_day:
            eff_max_risk = max(2, ips.max_risk_rating - 1)
            eff_max_eq = max(ips.min_equity_pct, round(ips.max_equity_pct * 0.75, 4))
            eff_max_vol = min(eff_max_vol, ips.max_volatility * 0.82)
            reasons.append("TIER_DOWNGRADE")

        # 4. Upcoming liquidity withdrawal staging (20-day lookahead)
        max_feasible_cash = 1.0 - (ips.min_equity_pct + ips.min_fi_pct + ips.min_alt_pct)
        for liq_day in ips.liquidity_event_days:
            if 0 < (liq_day - day) <= 20:
                needed = abs(ips.scheduled_cashflows.get(liq_day, 0.0))
                target_cash_pct = (needed / max(account.nav, 1.0)) + 0.02
                capped = min(eff_max_cash, max_feasible_cash, target_cash_pct)
                if capped > eff_min_cash:
                    eff_min_cash = round(capped, 4)
                    reasons.append(f"LIQUIDITY_STAGING(D{liq_day})")

        # 5. High-Water Mark drawdown circuit-breaker
        if account.drawdown >= ips.max_drawdown_trigger:
            emergency_derisk = True
            eff_max_vol = min(eff_max_vol, ips.max_volatility * 0.80)
            eff_max_eq = max(ips.min_equity_pct, round(eff_max_eq * 0.85, 4))
            reasons.append(f"HWM_DERISK(dd={account.drawdown:.2%})")

        state = ClientMandateState(
            account_id=ips.account_id,
            day=day,
            effective_min_cash_pct=eff_min_cash,
            effective_max_cash_pct=eff_max_cash,
            effective_max_equity_pct=eff_max_eq,
            effective_max_volatility=eff_max_vol,
            effective_max_risk_rating=eff_max_risk,
            kyc_active=kyc_active,
            account_frozen=ips.account_frozen,
            emergency_derisk=emergency_derisk,
            external_cashflow=ext_flow,
            reason="|".join(reasons) if reasons else "STANDARD",
        )

        if reasons:
            self.bus.publish(
                AgentMessage(
                    topic="client.mandate",
                    sender="ClientLifecycleAgent",
                    day=day,
                    payload_type="ClientMandateState",
                    summary=f"{ips.account_id}: {state.reason}",
                )
            )
        return state
