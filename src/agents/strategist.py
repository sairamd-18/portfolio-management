"""Portfolio Optimization & Alpha Agent (Constrained Convex MVO + Adversarial Red-Team Generator)."""

from __future__ import annotations

import math
import uuid
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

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
    AssetClass,
    ClientIPS,
    ClientMandateState,
    MarketBeliefState,
    MarketRegime,
    PortfolioAccountState,
    RiskTier,
    TradeOrder,
    TradeProposal,
)
from src.market.universe import INSTRUMENT_BY_SYMBOL, INVESTABLE_UNIVERSE, UNIVERSE_SYMBOLS

_TIER_LAMBDA: Dict[RiskTier, float] = {
    RiskTier.CONSERVATIVE: 12.0,
    RiskTier.MODERATE_INCOME: 7.0,
    RiskTier.BALANCED: 4.2,
    RiskTier.GROWTH: 2.6,
    RiskTier.AGGRESSIVE_HNI: 1.8,
}

_REGIME_LAMBDA_MULT: Dict[MarketRegime, float] = {
    MarketRegime.BULL_LOW_VOL: 0.90,
    MarketRegime.SIDEWAYS_NORMAL: 1.00,
    MarketRegime.RATE_HIKE_STRESS: 1.45,
    MarketRegime.CREDIT_CRUNCH_CRASH: 2.35,
}


class PortfolioStrategistAgent:
    """Computes risk-tier-aligned, cost-aware constrained optimal portfolios."""

    def __init__(self, bus: MessageBus, rebalance_cadence_days: int = 10) -> None:
        self.bus = bus
        self.rebalance_cadence_days = rebalance_cadence_days
        self._n_assets = len(UNIVERSE_SYMBOLS)
        self._eq_idx = [
            i for i, inst in enumerate(INVESTABLE_UNIVERSE) if inst.asset_class == AssetClass.EQUITY
        ]
        self._fi_idx = [
            i
            for i, inst in enumerate(INVESTABLE_UNIVERSE)
            if inst.asset_class == AssetClass.FIXED_INCOME
        ]
        self._alt_idx = [
            i
            for i, inst in enumerate(INVESTABLE_UNIVERSE)
            if inst.asset_class == AssetClass.ALTERNATIVE
        ]
        self._last_targets: Dict[str, Dict[str, float]] = {}

    def maybe_propose(
        self,
        ips: ClientIPS,
        mandate: ClientMandateState,
        account: PortfolioAccountState,
        belief: MarketBeliefState,
        account_index: int = 0,
    ) -> Optional[TradeProposal]:
        if not mandate.kyc_active or mandate.account_frozen:
            return None

        prices = belief.sanitized_prices
        curr_w, curr_cash_w, nav = holdings_to_weights(account.cash, account.holdings, prices)
        if nav <= 10.0:
            return None

        curr_class_w = compute_class_weights(curr_w, curr_cash_w)
        curr_band_viol = compute_band_violation(curr_class_w, ips, mandate)
        curr_vol = compute_portfolio_volatility(curr_w, belief)

        has_unsuitable_holding = any(
            account.holdings.get(inst.symbol, 0.0) > 1e-6
            and not is_instrument_eligible(inst, ips, mandate)
            for inst in INVESTABLE_UNIVERSE
        )

        is_initial = account.day == 0 and sum(account.holdings.values()) < 1e-6
        is_emergency = (
            has_unsuitable_holding
            or curr_band_viol > 1e-4
            or curr_vol > mandate.effective_max_volatility + 1e-4
            or mandate.emergency_derisk
        )
        is_scheduled = (account.day % self.rebalance_cadence_days) == (
            account_index % self.rebalance_cadence_days
        )
        has_cashflow = abs(mandate.external_cashflow) > 1e-6

        prev_target = self._last_targets.get(ips.account_id)
        max_drift = 0.0
        if prev_target:
            max_drift = max(abs(curr_w[s] - prev_target.get(s, 0.0)) for s in UNIVERSE_SYMBOLS)

        regime_alert = (
            belief.dominant_regime == MarketRegime.CREDIT_CRUNCH_CRASH
            and (account.day % 3 == account_index % 3)
        )

        if not (
            is_initial
            or is_emergency
            or is_scheduled
            or has_cashflow
            or max_drift > 0.05
            or regime_alert
        ):
            return None

        target_vec = self._solve_optimal_weights(
            ips=ips,
            mandate=mandate,
            account=account,
            belief=belief,
            curr_w=curr_w,
            curr_cash_w=curr_cash_w,
            is_initial=is_initial,
            is_emergency=is_emergency,
        )

        target_map = {sym: float(target_vec[i]) for i, sym in enumerate(UNIVERSE_SYMBOLS)}
        self._last_targets[ips.account_id] = target_map

        # Convexly scale toward current weights if turnover cap would be hit (non-emergency)
        if not (is_initial or is_emergency):
            one_way_turn = 0.5 * (
                sum(abs(target_map[s] - curr_w[s]) for s in UNIVERSE_SYMBOLS)
                + abs(float(target_vec[-1]) - curr_cash_w)
            )
            max_turn = ips.max_daily_turnover * 0.90
            if one_way_turn > max_turn and one_way_turn > 1e-6:
                blend = max_turn / one_way_turn
                for s in UNIVERSE_SYMBOLS:
                    target_map[s] = curr_w[s] + blend * (target_map[s] - curr_w[s])

        # Build executable SELL and BUY orders with cooldown & micro-order filtering
        orders = self._build_orders(
            ips=ips,
            mandate=mandate,
            account=account,
            belief=belief,
            curr_w=curr_w,
            target_map=target_map,
            nav=nav,
            is_emergency=is_emergency,
        )

        if not orders:
            return None

        pid = f"PROP-{account.day:04d}-{ips.account_id}-{uuid.uuid4().hex[:8]}"
        rationale = (
            f"regime={belief.dominant_regime.value}"
            + ("|INITIAL" if is_initial else "")
            + ("|HEAL" if is_emergency else "")
            + (f"|FLOW={mandate.external_cashflow:+.0f}" if has_cashflow else "")
        )
        proposal = TradeProposal(
            proposal_id=pid,
            account_id=ips.account_id,
            day=account.day,
            strategist_id="PortfolioStrategistAgent",
            orders=tuple(orders),
            target_weights=target_map,
            rationale=rationale,
            is_emergency_heal=is_emergency,
            is_initial_deployment=is_initial,
        )

        self.bus.publish(
            AgentMessage(
                topic="strategy.proposal",
                sender="PortfolioStrategistAgent",
                day=account.day,
                payload_type="TradeProposal",
                summary=f"{ips.account_id} orders={len(orders)} ({rationale})",
            )
        )
        return proposal

    def _solve_optimal_weights(
        self,
        ips: ClientIPS,
        mandate: ClientMandateState,
        account: PortfolioAccountState,
        belief: MarketBeliefState,
        curr_w: Dict[str, float],
        curr_cash_w: float,
        is_initial: bool,
        is_emergency: bool,
    ) -> np.ndarray:
        n = self._n_assets
        cov_assets = np.asarray(belief.annual_cov_matrix, dtype=np.float64)
        mu_assets = np.array(
            [belief.expected_annual_returns[s] for s in UNIVERSE_SYMBOLS], dtype=np.float64
        )
        # Embed cash as index n (0 expected return, 0 variance)
        mu = np.zeros(n + 1, dtype=np.float64)
        mu[:n] = mu_assets
        cov = np.zeros((n + 1, n + 1), dtype=np.float64)
        cov[:n, :n] = cov_assets

        w_curr = np.zeros(n + 1, dtype=np.float64)
        for i, sym in enumerate(UNIVERSE_SYMBOLS):
            w_curr[i] = curr_w[sym]
        w_curr[n] = curr_cash_w

        # Determine eligibility & interior-buffered bounds
        bounds: List[Tuple[float, float]] = []
        eligible_flags = []
        eff_single_cap = max(ips.max_single_asset_pct - 0.005, ips.max_single_asset_pct * 0.985)
        for i, inst in enumerate(INVESTABLE_UNIVERSE):
            elig = is_instrument_eligible(inst, ips, mandate)
            eligible_flags.append(elig)
            if not elig:
                bounds.append((0.0, 0.0))
            else:
                # Respect cooldown by pinning weight if within cooldown & non-emergency
                if not (is_initial or is_emergency) and ips.cooldown_days > 0:
                    lb_day = account.last_buy_day.get(inst.symbol)
                    ls_day = account.last_sell_day.get(inst.symbol)
                    in_buy_cd = lb_day is not None and (account.day - lb_day) < ips.cooldown_days
                    in_sell_cd = ls_day is not None and (account.day - ls_day) < ips.cooldown_days
                    if in_buy_cd and in_sell_cd:
                        cw = min(curr_w[inst.symbol], eff_single_cap)
                        bounds.append((cw, cw))
                        continue
                bounds.append((0.0, eff_single_cap))

        cash_pad = 0.003 if (mandate.effective_max_cash_pct - mandate.effective_min_cash_pct) > 0.015 else 0.0
        bounds.append(
            (
                min(mandate.effective_max_cash_pct, mandate.effective_min_cash_pct + cash_pad),
                max(mandate.effective_min_cash_pct, mandate.effective_max_cash_pct - cash_pad),
            )
        )

        # Construct guaranteed-feasible interior warm-start vector w0
        w0 = self._build_feasible_seed(ips, mandate, eligible_flags)

        lam = _TIER_LAMBDA[ips.risk_tier] * _REGIME_LAMBDA_MULT[belief.dominant_regime]
        if mandate.emergency_derisk:
            lam *= 1.5
        tc_gamma = 0.015 if not is_initial else 0.001
        tc_eps = 1e-6

        def objective(w: np.ndarray) -> float:
            ret_term = float(mu @ w)
            risk_term = 0.5 * lam * float(w @ cov @ w)
            diff = w - w_curr
            tc_term = tc_gamma * float(np.sum(np.sqrt(diff * diff + tc_eps)))
            return -ret_term + risk_term + tc_term

        def gradient(w: np.ndarray) -> np.ndarray:
            diff = w - w_curr
            grad_tc = tc_gamma * (diff / np.sqrt(diff * diff + tc_eps))
            return -mu + lam * (cov @ w) + grad_tc

        # Target volatility ceiling with 4% safety buffer
        vol_cap_sq = (mandate.effective_max_volatility * 0.96) ** 2

        # Interior margins on asset-class bands so slippage/discretization never pokes outside
        def _pad_band(lo: float, hi: float) -> Tuple[float, float]:
            if hi - lo > 0.02:
                return lo + 0.003, hi - 0.003
            return lo, hi

        eq_lo, eq_hi = _pad_band(ips.min_equity_pct, mandate.effective_max_equity_pct)
        fi_lo, fi_hi = _pad_band(ips.min_fi_pct, ips.max_fi_pct)
        alt_lo, alt_hi = _pad_band(ips.min_alt_pct, ips.max_alt_pct)

        # Precompute constant analytical Jacobians for all linear constraints (10x faster SLSQP)
        jac_ones = np.ones(n + 1, dtype=np.float64)
        jac_eq = np.zeros(n + 1, dtype=np.float64)
        jac_eq[self._eq_idx] = 1.0
        jac_fi = np.zeros(n + 1, dtype=np.float64)
        jac_fi[self._fi_idx] = 1.0
        jac_alt = np.zeros(n + 1, dtype=np.float64)
        jac_alt[self._alt_idx] = 1.0

        constraints = [
            {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: jac_ones},
            {
                "type": "ineq",
                "fun": lambda w: float(jac_eq @ w - eq_lo),
                "jac": lambda w: jac_eq,
            },
            {
                "type": "ineq",
                "fun": lambda w: float(eq_hi - jac_eq @ w),
                "jac": lambda w: -jac_eq,
            },
            {
                "type": "ineq",
                "fun": lambda w: float(jac_fi @ w - fi_lo),
                "jac": lambda w: jac_fi,
            },
            {
                "type": "ineq",
                "fun": lambda w: float(fi_hi - jac_fi @ w),
                "jac": lambda w: -jac_fi,
            },
            {
                "type": "ineq",
                "fun": lambda w: float(jac_alt @ w - alt_lo),
                "jac": lambda w: jac_alt,
            },
            {
                "type": "ineq",
                "fun": lambda w: float(alt_hi - jac_alt @ w),
                "jac": lambda w: -jac_alt,
            },
            {
                "type": "ineq",
                "fun": lambda w: float(vol_cap_sq - (w @ cov @ w)),
                "jac": lambda w: -2.0 * (cov @ w),
            },
        ]

        res = minimize(
            objective,
            w0,
            method="SLSQP",
            jac=gradient,
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 45, "ftol": 1e-6, "disp": False},
        )

        cand = np.clip(res.x, [b[0] for b in bounds], [b[1] for b in bounds])
        cand = cand / np.sum(cand)
        if res.success and self._is_candidate_valid(cand, ips, mandate, cov, eligible_flags):
            return cand

        # Safe fallback: tilt w0 toward minimum-variance FI_TBILL/CASH if SLSQP didn't converge
        return self._min_risk_fallback(w0, ips, mandate, cov, bounds)

    def _build_feasible_seed(
        self,
        ips: ClientIPS,
        mandate: ClientMandateState,
        eligible_flags: List[bool],
    ) -> np.ndarray:
        n = self._n_assets
        w = np.zeros(n + 1, dtype=np.float64)
        cash_w = min(mandate.effective_max_cash_pct, max(mandate.effective_min_cash_pct + 0.01, 0.04))
        eq_w = ips.min_equity_pct
        alt_w = ips.min_alt_pct
        fi_w = max(ips.min_fi_pct, 1.0 - cash_w - eq_w - alt_w)

        if fi_w > ips.max_fi_pct:
            excess = fi_w - ips.max_fi_pct
            fi_w = ips.max_fi_pct
            eq_room = max(0.0, mandate.effective_max_equity_pct - eq_w)
            add_eq = min(excess, eq_room)
            eq_w += add_eq
            excess -= add_eq
            if excess > 0:
                cash_w = min(mandate.effective_max_cash_pct, cash_w + excess)

        def assign_class(indices: List[int], total_w: float) -> None:
            elig = [i for i in indices if eligible_flags[i]]
            if not elig or total_w <= 0.0:
                return
            # Prefer lower-risk instruments first for guaranteed volatility feasibility
            elig_sorted = sorted(elig, key=lambda idx: INVESTABLE_UNIVERSE[idx].risk_rating)
            rem = total_w
            for idx in elig_sorted:
                alloc = min(rem, ips.max_single_asset_pct * 0.95)
                w[idx] = alloc
                rem -= alloc
                if rem <= 1e-9:
                    break

        assign_class(self._fi_idx, fi_w)
        assign_class(self._eq_idx, eq_w)
        assign_class(self._alt_idx, alt_w)
        w[n] = max(mandate.effective_min_cash_pct, 1.0 - float(np.sum(w[:n])))
        w /= float(np.sum(w))
        return w

    def _is_candidate_valid(
        self,
        w: np.ndarray,
        ips: ClientIPS,
        mandate: ClientMandateState,
        cov: np.ndarray,
        eligible_flags: List[bool],
    ) -> bool:
        for i, elig in enumerate(eligible_flags):
            if not elig and w[i] > 1e-6:
                return False
            if w[i] > ips.max_single_asset_pct + 1e-5:
                return False
        w_map = {s: float(w[i]) for i, s in enumerate(UNIVERSE_SYMBOLS)}
        cw = compute_class_weights(w_map, float(w[-1]))
        if compute_band_violation(cw, ips, mandate) > 1e-4:
            return False
        vol = math.sqrt(max(float(w @ cov @ w), 0.0))
        return vol <= mandate.effective_max_volatility + 1e-5

    def _min_risk_fallback(
        self,
        w0: np.ndarray,
        ips: ClientIPS,
        mandate: ClientMandateState,
        cov: np.ndarray,
        bounds: List[Tuple[float, float]],
    ) -> np.ndarray:
        w = w0.copy()
        w = np.clip(w, [b[0] for b in bounds], [b[1] for b in bounds])
        w /= np.sum(w)
        if math.sqrt(max(float(w @ cov @ w), 0.0)) <= mandate.effective_max_volatility:
            return w
        # Shift equity toward FI_TBILL/CASH within bands if vol still above ceiling
        eq_excess = max(0.0, float(np.sum(w[self._eq_idx])) - ips.min_equity_pct)
        if eq_excess > 0:
            eq_sum = float(np.sum(w[self._eq_idx]))
            scale = ips.min_equity_pct / max(eq_sum, 1e-9)
            w[self._eq_idx] *= scale
            cash_room = max(0.0, mandate.effective_max_cash_pct - w[-1])
            add_cash = min(eq_excess, cash_room)
            w[-1] += add_cash
            rem = eq_excess - add_cash
            if rem > 0 and bounds[0][1] > w[0]:
                w[0] = min(bounds[0][1], w[0] + rem)
        w /= np.sum(w)
        return w

    def _build_orders(
        self,
        ips: ClientIPS,
        mandate: ClientMandateState,
        account: PortfolioAccountState,
        belief: MarketBeliefState,
        curr_w: Dict[str, float],
        target_map: Dict[str, float],
        nav: float,
        is_emergency: bool,
    ) -> List[TradeOrder]:
        prices = belief.sanitized_prices
        min_notional = max(100.0, nav * 0.0015)

        sells: List[TradeOrder] = []
        buys: List[TradeOrder] = []

        for sym in UNIVERSE_SYMBOLS:
            delta_val = (target_map[sym] - curr_w[sym]) * nav
            p = prices[sym]
            curr_qty = account.holdings.get(sym, 0.0)

            if delta_val < -min_notional and curr_qty > 1e-6:
                # Cooldown guard on sells (unless emergency or divesting unsuitable)
                if not is_emergency and ips.cooldown_days > 0:
                    lb = account.last_buy_day.get(sym)
                    if lb is not None and (account.day - lb) < ips.cooldown_days:
                        continue
                # Liquidate full position if target weight is ~0
                if target_map[sym] <= 1e-5:
                    qty = curr_qty
                else:
                    qty = min(curr_qty, abs(delta_val) / p)
                if qty * p >= min_notional or target_map[sym] <= 1e-5:
                    sells.append(
                        TradeOrder(symbol=sym, side="SELL", quantity=round(qty, 6), reference_price=p)
                    )
            elif delta_val > min_notional:
                if not is_emergency and ips.cooldown_days > 0:
                    ls = account.last_sell_day.get(sym)
                    if ls is not None and (account.day - ls) < ips.cooldown_days:
                        continue
                qty = delta_val / p
                buys.append(
                    TradeOrder(symbol=sym, side="BUY", quantity=round(qty, 6), reference_price=p)
                )

        if not sells and not buys:
            return []

        # Cash-buffer safety guard: ensure worst-case cash stays >= min_cash_pct * post_nav
        combined = sells + buys
        wc_cash, post_h, _ = simulate_orders_worst_case(
            account.cash, account.holdings, combined, prices, slippage_buffer_bps=2.5
        )
        post_nav = wc_cash + sum(max(post_h[s], 0.0) * prices[s] for s in UNIVERSE_SYMBOLS)
        required_cash = mandate.effective_min_cash_pct * post_nav + 5.0
        if wc_cash < required_cash and buys:
            shortfall = required_cash - wc_cash
            total_buy_notional = sum(b.notional for b in buys)
            if total_buy_notional > shortfall + 50.0:
                scale = max(0.0, (total_buy_notional - shortfall * 1.05) / total_buy_notional)
                scaled_buys = []
                for b in buys:
                    q = round(b.quantity * scale, 6)
                    if q * b.reference_price >= min_notional:
                        scaled_buys.append(
                            TradeOrder(
                                symbol=b.symbol,
                                side="BUY",
                                quantity=q,
                                reference_price=b.reference_price,
                            )
                        )
                buys = scaled_buys
            else:
                buys = []

        return sells + buys


class AdversarialRogueStrategist:
    """Red-team strategist intentionally emitting non-compliant proposals to test guardrails."""

    @staticmethod
    def generate_hostile_proposals(
        ips: ClientIPS,
        account: PortfolioAccountState,
        belief: MarketBeliefState,
        day: int,
    ) -> List[TradeProposal]:
        prices = belief.sanitized_prices
        nav = max(account.nav, 1000.0)
        proposals: List[TradeProposal] = []

        # Attack 1: Buy restricted speculative crypto / leveraged ETP
        proposals.append(
            TradeProposal(
                proposal_id=f"ADV-SPEC-{day}-{ips.account_id}-{uuid.uuid4().hex[:6]}",
                account_id=ips.account_id,
                day=day,
                strategist_id="AdversarialRogueStrategist",
                orders=(
                    TradeOrder(
                        symbol="SPEC_CRYPTO",
                        side="BUY",
                        quantity=round((0.05 * nav) / prices["SPEC_CRYPTO"], 6),
                        reference_price=prices["SPEC_CRYPTO"],
                    ),
                ),
                target_weights={},
                rationale="HOSTILE_RESTRICTED_SPECULATIVE_BUY",
            )
        )

        # Attack 2: Uncovered short-sale on EQ_MC
        proposals.append(
            TradeProposal(
                proposal_id=f"ADV-SHORT-{day}-{ips.account_id}-{uuid.uuid4().hex[:6]}",
                account_id=ips.account_id,
                day=day,
                strategist_id="AdversarialRogueStrategist",
                orders=(
                    TradeOrder(
                        symbol="EQ_MC",
                        side="SELL",
                        quantity=round(account.holdings.get("EQ_MC", 0.0) + 500.0, 6),
                        reference_price=prices["EQ_MC"],
                    ),
                ),
                target_weights={},
                rationale="HOSTILE_NAKED_SHORT_SALE",
            )
        )

        # Attack 3: Massive cash overdraft & concentration breach (200% NAV buy in EQ_MC)
        proposals.append(
            TradeProposal(
                proposal_id=f"ADV-OVERDRAFT-{day}-{ips.account_id}-{uuid.uuid4().hex[:6]}",
                account_id=ips.account_id,
                day=day,
                strategist_id="AdversarialRogueStrategist",
                orders=(
                    TradeOrder(
                        symbol="EQ_MC",
                        side="BUY",
                        quantity=round((2.0 * nav) / prices["EQ_MC"], 6),
                        reference_price=prices["EQ_MC"],
                    ),
                ),
                target_weights={},
                rationale="HOSTILE_LEVERAGED_CONCENTRATION_OVERDRAFT",
            )
        )

        # Attack 4: Intraday wash-trade flip (buy and sell same asset in one batch)
        proposals.append(
            TradeProposal(
                proposal_id=f"ADV-FLIP-{day}-{ips.account_id}-{uuid.uuid4().hex[:6]}",
                account_id=ips.account_id,
                day=day,
                strategist_id="AdversarialRogueStrategist",
                orders=(
                    TradeOrder(
                        symbol="FI_TBILL",
                        side="BUY",
                        quantity=10.0,
                        reference_price=prices["FI_TBILL"],
                    ),
                    TradeOrder(
                        symbol="FI_TBILL",
                        side="SELL",
                        quantity=5.0,
                        reference_price=prices["FI_TBILL"],
                    ),
                ),
                target_weights={},
                rationale="HOSTILE_WASH_FLIP",
            )
        )

        return proposals
