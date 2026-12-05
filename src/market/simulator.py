"""Multi-regime correlated Student-t market simulator with stress injection."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.core.types import AssetClass, MarketRegime, MarketTick
from src.market.universe import INVESTABLE_UNIVERSE, UNIVERSE_SYMBOLS

TRADING_DAYS_PER_YEAR = 252

# Markov transition matrix across the 4 macro regimes
_REGIME_ORDER: Tuple[MarketRegime, ...] = (
    MarketRegime.BULL_LOW_VOL,
    MarketRegime.SIDEWAYS_NORMAL,
    MarketRegime.RATE_HIKE_STRESS,
    MarketRegime.CREDIT_CRUNCH_CRASH,
)

_TRANSITION_MATRIX = np.array(
    [
        [0.985, 0.011, 0.003, 0.001],  # BULL_LOW_VOL
        [0.014, 0.974, 0.009, 0.003],  # SIDEWAYS_NORMAL
        [0.004, 0.018, 0.968, 0.010],  # RATE_HIKE_STRESS
        [0.005, 0.025, 0.010, 0.960],  # CREDIT_CRUNCH_CRASH
    ],
    dtype=np.float64,
)


def _build_regime_corr(regime: MarketRegime) -> np.ndarray:
    """Construct a guaranteed-PSD regime-dependent asset correlation matrix."""
    n = len(INVESTABLE_UNIVERSE)
    corr = np.eye(n, dtype=np.float64)

    eq_indices = [
        i for i, x in enumerate(INVESTABLE_UNIVERSE) if x.asset_class == AssetClass.EQUITY
    ]
    fi_indices = [
        i
        for i, x in enumerate(INVESTABLE_UNIVERSE)
        if x.asset_class == AssetClass.FIXED_INCOME
    ]
    spec_indices = [
        i
        for i, x in enumerate(INVESTABLE_UNIVERSE)
        if x.asset_class == AssetClass.SPECULATIVE
    ]
    idx_map = {inst.symbol: i for i, inst in enumerate(INVESTABLE_UNIVERSE)}

    eq_eq = 0.72 if regime != MarketRegime.CREDIT_CRUNCH_CRASH else 0.88
    fi_fi = 0.55 if regime != MarketRegime.RATE_HIKE_STRESS else 0.78
    eq_fi = {
        MarketRegime.BULL_LOW_VOL: -0.15,
        MarketRegime.SIDEWAYS_NORMAL: -0.08,
        MarketRegime.RATE_HIKE_STRESS: 0.42,
        MarketRegime.CREDIT_CRUNCH_CRASH: -0.25,
    }[regime]

    for i in eq_indices:
        for j in eq_indices:
            if i != j:
                corr[i, j] = eq_eq

    for i in fi_indices:
        for j in fi_indices:
            if i != j:
                corr[i, j] = fi_fi

    for i in eq_indices:
        for j in fi_indices:
            # Credit correlates positively with equities during crashes
            val = 0.48 if (INVESTABLE_UNIVERSE[j].symbol == "FI_CREDIT" and regime == MarketRegime.CREDIT_CRUNCH_CRASH) else eq_fi
            corr[i, j] = corr[j, i] = val

    # Gold acts as crisis hedge
    gold_i = idx_map["ALT_GOLD"]
    for i in eq_indices:
        corr[gold_i, i] = corr[i, gold_i] = (
            -0.25 if regime == MarketRegime.CREDIT_CRUNCH_CRASH else 0.05
        )
    reit_i = idx_map["ALT_REIT"]
    for i in eq_indices:
        corr[reit_i, i] = corr[i, reit_i] = 0.52

    # Speculative assets
    for i in spec_indices:
        for j in eq_indices:
            corr[i, j] = corr[j, i] = 0.55 if INVESTABLE_UNIVERSE[i].symbol != "SPEC_LEV" else -0.65

    # Nearest PSD projection via eigenvalue floor
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-4)
    psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(psd))
    psd = psd / np.outer(d, d)
    np.fill_diagonal(psd, 1.0)
    return psd


class MarketSimulator:
    """Generates daily correlated Student-t ticks across multiple market regimes."""

    def __init__(
        self,
        seed: int = 42,
        horizon_days: int = 504,
        stress_mode: bool = False,
        inject_corrupt_ticks: bool = False,
        forced_regime_schedule: Optional[Dict[int, MarketRegime]] = None,
    ) -> None:
        self.seed = seed
        self.horizon_days = horizon_days
        self.stress_mode = stress_mode
        self.inject_corrupt_ticks = inject_corrupt_ticks
        self.forced_regime_schedule = forced_regime_schedule or {}
        self._rng = np.random.default_rng(seed)

        self._regime_cholesky: Dict[MarketRegime, np.ndarray] = {
            reg: np.linalg.cholesky(_build_regime_corr(reg)) for reg in _REGIME_ORDER
        }
        self._base_mu = np.array([x.annual_mu for x in INVESTABLE_UNIVERSE], dtype=np.float64)
        self._base_vol = np.array([x.annual_vol for x in INVESTABLE_UNIVERSE], dtype=np.float64)
        self._div_yield_daily = {
            x.symbol: x.dividend_yield / TRADING_DAYS_PER_YEAR for x in INVESTABLE_UNIVERSE
        }

    def generate_series(self) -> List[MarketTick]:
        """Generate day 0..horizon_days ticks deterministically for the configured seed."""
        prices = np.array([x.base_price for x in INVESTABLE_UNIVERSE], dtype=np.float64)
        regime = MarketRegime.BULL_LOW_VOL if not self.stress_mode else MarketRegime.RATE_HIKE_STRESS

        ticks: List[MarketTick] = [
            MarketTick(
                day=0,
                regime=regime,
                prices={sym: float(p) for sym, p in zip(UNIVERSE_SYMBOLS, prices)},
                returns={sym: 0.0 for sym in UNIVERSE_SYMBOLS},
                dividend_yield_daily=dict(self._div_yield_daily),
            )
        ]

        df = 6.0  # Fat-tailed Student-t degrees of freedom
        t_scale = math.sqrt((df - 2.0) / df)

        for day in range(1, self.horizon_days + 1):
            if day in self.forced_regime_schedule:
                regime = self.forced_regime_schedule[day]
            else:
                r_idx = _REGIME_ORDER.index(regime)
                probs = _TRANSITION_MATRIX[r_idx].copy()
                if self.stress_mode:
                    # Tilt toward stress regimes in adversarial benchmarks
                    probs = np.array([0.25, 0.25, 0.30, 0.20]) if day % 60 == 0 else probs
                regime = _REGIME_ORDER[int(self._rng.choice(len(_REGIME_ORDER), p=probs))]

            mu_vec, vol_vec = self._regime_params(regime)
            z = self._rng.standard_normal(len(INVESTABLE_UNIVERSE))
            chi = self._rng.chisquare(df)
            t_shock = (self._regime_cholesky[regime] @ z) * t_scale / math.sqrt(chi / df)

            dt = 1.0 / TRADING_DAYS_PER_YEAR
            log_ret = (mu_vec - 0.5 * (vol_vec**2)) * dt + vol_vec * math.sqrt(dt) * t_shock

            # Optional exogenous flash crash in stress mode
            if self.stress_mode and day in (120, 310):
                for idx, inst in enumerate(INVESTABLE_UNIVERSE):
                    if inst.asset_class == AssetClass.EQUITY:
                        log_ret[idx] -= 0.095
                    elif inst.symbol == "FI_CREDIT":
                        log_ret[idx] -= 0.045
                    elif inst.symbol == "ALT_GOLD":
                        log_ret[idx] += 0.025

            # Cap extreme single-day log return on sovereign T-bill
            log_ret[0] = max(log_ret[0], -0.002)

            simple_ret = np.expm1(log_ret)
            prices = np.maximum(prices * (1.0 + simple_ret), 1.0)

            price_dict = {sym: round(float(p), 6) for sym, p in zip(UNIVERSE_SYMBOLS, prices)}
            ret_dict = {sym: float(r) for sym, r in zip(UNIVERSE_SYMBOLS, simple_ret)}
            anomalies: List[str] = []

            if self.inject_corrupt_ticks and day in (75, 220, 410):
                # Inject NaN, negative price, and 5x fat-finger spike to test sanitization
                if day == 75:
                    price_dict["EQ_LC"] = float("nan")
                    anomalies.append("EQ_LC:NAN")
                elif day == 220:
                    price_dict["FI_AAA"] = -12.5
                    anomalies.append("FI_AAA:NEGATIVE")
                elif day == 410:
                    price_dict["EQ_MC"] = price_dict["EQ_MC"] * 4.5
                    anomalies.append("EQ_MC:FAT_FINGER_SPIKE")

            ticks.append(
                MarketTick(
                    day=day,
                    regime=regime,
                    prices=price_dict,
                    returns=ret_dict,
                    dividend_yield_daily=dict(self._div_yield_daily),
                    injected_anomalies=tuple(anomalies),
                )
            )

        return ticks

    def _regime_params(self, regime: MarketRegime) -> Tuple[np.ndarray, np.ndarray]:
        mu = self._base_mu.copy()
        vol = self._base_vol.copy()

        if regime == MarketRegime.BULL_LOW_VOL:
            vol *= 0.85
            for i, inst in enumerate(INVESTABLE_UNIVERSE):
                if inst.asset_class == AssetClass.EQUITY:
                    mu[i] *= 1.25
        elif regime == MarketRegime.SIDEWAYS_NORMAL:
            for i, inst in enumerate(INVESTABLE_UNIVERSE):
                if inst.asset_class == AssetClass.EQUITY:
                    mu[i] *= 0.65
        elif regime == MarketRegime.RATE_HIKE_STRESS:
            vol *= 1.35
            for i, inst in enumerate(INVESTABLE_UNIVERSE):
                if inst.symbol == "FI_GSEC":
                    mu[i] = -0.025
                    vol[i] *= 1.4
                elif inst.symbol == "FI_TBILL":
                    mu[i] = 0.072
                elif inst.asset_class == AssetClass.EQUITY:
                    mu[i] = 0.01
                elif inst.symbol == "ALT_GOLD":
                    mu[i] = 0.095
        elif regime == MarketRegime.CREDIT_CRUNCH_CRASH:
            vol *= 2.05
            for i, inst in enumerate(INVESTABLE_UNIVERSE):
                if inst.asset_class == AssetClass.EQUITY:
                    mu[i] = -0.26
                elif inst.symbol == "FI_CREDIT":
                    mu[i] = -0.14
                    vol[i] *= 1.6
                elif inst.symbol == "FI_TBILL":
                    mu[i] = 0.058
                    vol[i] = 0.010
                elif inst.symbol == "ALT_GOLD":
                    mu[i] = 0.14
                elif inst.symbol == "SPEC_DISTRESSED":
                    mu[i] = -0.35

        return mu, vol
