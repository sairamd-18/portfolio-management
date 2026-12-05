"""Deterministic generator for 50 heterogeneous client accounts & IPS mandates."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from src.core.types import AssetClass, ClientIPS, RiskTier
from src.market.universe import INVESTABLE_UNIVERSE

# Tier counts sum to 50 distinct client accounts
_TIER_TEMPLATES: Tuple[Tuple[RiskTier, int, dict], ...] = (
    (
        RiskTier.CONSERVATIVE,
        10,
        {
            "max_risk_rating": 2,
            "eq": (0.00, 0.00),
            "fi": (0.68, 0.92),
            "alt": (0.00, 0.15),
            "cash": (0.05, 0.30),
            "max_single": 0.50,
            "max_vol": 0.055,
            "max_dd": 0.06,
        },
    ),
    (
        RiskTier.MODERATE_INCOME,
        10,
        {
            "max_risk_rating": 3,
            "eq": (0.12, 0.38),
            "fi": (0.45, 0.78),
            "alt": (0.00, 0.20),
            "cash": (0.04, 0.25),
            "max_single": 0.30,
            "max_vol": 0.085,
            "max_dd": 0.10,
        },
    ),
    (
        RiskTier.BALANCED,
        12,
        {
            "max_risk_rating": 4,
            "eq": (0.30, 0.58),
            "fi": (0.25, 0.58),
            "alt": (0.00, 0.20),
            "cash": (0.03, 0.20),
            "max_single": 0.25,
            "max_vol": 0.120,
            "max_dd": 0.14,
        },
    ),
    (
        RiskTier.GROWTH,
        10,
        {
            "max_risk_rating": 5,
            "eq": (0.50, 0.78),
            "fi": (0.10, 0.42),
            "alt": (0.00, 0.20),
            "cash": (0.02, 0.15),
            "max_single": 0.25,
            "max_vol": 0.165,
            "max_dd": 0.18,
        },
    ),
    (
        RiskTier.AGGRESSIVE_HNI,
        8,
        {
            "max_risk_rating": 5,
            "eq": (0.60, 0.88),
            "fi": (0.05, 0.32),
            "alt": (0.00, 0.22),
            "cash": (0.02, 0.15),
            "max_single": 0.30,
            "max_vol": 0.210,
            "max_dd": 0.24,
        },
    ),
)


def _validate_ips_feasibility(ips: ClientIPS) -> None:
    """Verify mathematically that the client's IPS defines a non-empty feasible region."""
    min_sum = ips.min_equity_pct + ips.min_fi_pct + ips.min_alt_pct + ips.min_cash_pct
    max_sum = ips.max_equity_pct + ips.max_fi_pct + ips.max_alt_pct + ips.max_cash_pct
    if min_sum > 1.0 + 1e-9 or max_sum < 1.0 - 1e-9:
        raise ValueError(f"Infeasible IPS band sum for {ips.account_id}: [{min_sum}, {max_sum}]")

    eligible_by_class: Dict[AssetClass, int] = {c: 0 for c in AssetClass}
    for inst in INVESTABLE_UNIVERSE:
        if (
            not inst.is_restricted
            and inst.risk_rating <= ips.max_risk_rating
            and inst.symbol not in ips.excluded_symbols
        ):
            eligible_by_class[inst.asset_class] += 1

    # Ensure single-asset concentration cap still allows reaching min class weights
    if eligible_by_class[AssetClass.FIXED_INCOME] * ips.max_single_asset_pct < ips.min_fi_pct - 1e-9:
        raise ValueError(f"Insufficient eligible FI assets for {ips.account_id}")
    if eligible_by_class[AssetClass.EQUITY] * ips.max_single_asset_pct < ips.min_equity_pct - 1e-9:
        raise ValueError(f"Insufficient eligible Equity assets for {ips.account_id}")


def generate_client_accounts(num_accounts: int = 50, seed: int = 101, horizon_days: int = 504) -> List[ClientIPS]:
    """Create `num_accounts` diverse wealth client IPS configurations."""
    rng = np.random.default_rng(seed)
    accounts: List[ClientIPS] = []

    idx = 0
    for tier, count, tmpl in _TIER_TEMPLATES:
        for _ in range(count):
            if idx >= num_accounts:
                break
            idx += 1
            account_id = f"CL-{idx:03d}"

            # Capital between $150k and $4.5M depending on tier
            base_cap = float(rng.uniform(150_000, 1_500_000))
            if tier == RiskTier.AGGRESSIVE_HNI:
                base_cap *= 2.5
            initial_capital = round(base_cap, 2)

            # Mild client-specific IPS customization within feasible envelope
            eq_min = (
                0.0
                if tmpl["eq"][0] == 0.0
                else round(max(0.0, tmpl["eq"][0] + float(rng.uniform(-0.02, 0.02))), 3)
            )
            eq_max = (
                0.0
                if tmpl["eq"][1] == 0.0
                else round(min(0.90, tmpl["eq"][1] + float(rng.uniform(-0.02, 0.02))), 3)
            )
            if eq_min > eq_max:
                eq_min = eq_max

            fi_min = round(max(0.02, tmpl["fi"][0] + float(rng.uniform(-0.02, 0.02))), 3)
            fi_max = round(min(0.92, tmpl["fi"][1] + float(rng.uniform(-0.02, 0.02))), 3)
            if fi_min > fi_max:
                fi_min = fi_max

            min_cash = round(tmpl["cash"][0] + float(rng.uniform(0.0, 0.02)), 3)
            max_cash = tmpl["cash"][1]

            # Note: Conservative clients only have FI_TBILL & FI_AAA (2 FI assets),
            # so max_single must be >= min_fi_pct / 2 (~0.45) to remain feasible.
            max_single = tmpl["max_single"]
            if tier == RiskTier.CONSERVATIVE:
                max_single = max(max_single, round(fi_min / 2.0 + 0.08, 2))

            exclusions = set()
            if idx % 7 == 0 and tier != RiskTier.CONSERVATIVE:
                exclusions.add("FI_CREDIT")
            if idx % 11 == 0:
                exclusions.add("ALT_REIT")

            # Scheduled SIP inflows and occasional planned redemptions
            cashflows: Dict[int, float] = {}
            liquidity_days: List[int] = []
            if idx % 2 == 0:
                # Monthly SIP deposit
                sip_amt = round(initial_capital * float(rng.uniform(0.006, 0.015)), 2)
                for d in range(21, horizon_days, 21):
                    cashflows[d] = sip_amt
            if idx % 4 == 0:
                # Planned liquidity withdrawal around Day 180 and Day 380
                w_day = 180 + (idx % 20)
                if w_day < horizon_days - 5:
                    w_amt = -round(initial_capital * float(rng.uniform(0.04, 0.09)), 2)
                    cashflows[w_day] = cashflows.get(w_day, 0.0) + w_amt
                    liquidity_days.append(w_day)

            # Inject deterministic compliance lifecycle events on select accounts
            kyc_expiry_day = 150 if idx == 15 else None
            kyc_renew_day = 165 if idx == 15 else None
            downgrade_day = 240 if idx == 28 else None

            ips = ClientIPS(
                account_id=account_id,
                client_name=f"Client {idx:03d} ({tier.value.title()})",
                risk_tier=tier,
                initial_capital=initial_capital,
                max_risk_rating=tmpl["max_risk_rating"],
                min_equity_pct=eq_min,
                max_equity_pct=eq_max,
                min_fi_pct=fi_min,
                max_fi_pct=fi_max,
                min_alt_pct=tmpl["alt"][0],
                max_alt_pct=tmpl["alt"][1],
                min_cash_pct=min_cash,
                max_cash_pct=max_cash,
                max_single_asset_pct=max_single,
                max_volatility=tmpl["max_vol"],
                max_drawdown_trigger=tmpl["max_dd"],
                max_daily_turnover=0.45,
                cooldown_days=3,
                kyc_verified=True,
                account_frozen=False,
                excluded_symbols=frozenset(exclusions),
                scheduled_cashflows=cashflows,
                liquidity_event_days=tuple(liquidity_days),
                downgrade_day=downgrade_day,
                kyc_expiry_day=kyc_expiry_day,
                kyc_renew_day=kyc_renew_day,
            )
            _validate_ips_feasibility(ips)
            accounts.append(ips)

    # If num_accounts > 50 (e.g. 10x scalability benchmark with 500 accounts), cycle templates
    while len(accounts) < num_accounts:
        template = accounts[len(accounts) % 50]
        next_idx = len(accounts) + 1
        accounts.append(
            template.model_copy(
                update={
                    "account_id": f"CL-{next_idx:03d}",
                    "client_name": f"Client {next_idx:03d} ({template.risk_tier.value.title()})",
                }
            )
        )

    return accounts
