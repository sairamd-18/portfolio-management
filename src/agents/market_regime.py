"""Market Intelligence & Regime Agent: tick sanitization, shrunk covariance, Bayesian regime filter."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from src.core.bus import MessageBus
from src.core.types import AgentMessage, MarketBeliefState, MarketRegime, MarketTick
from src.market.universe import INVESTABLE_UNIVERSE, UNIVERSE_SYMBOLS

TRADING_DAYS_PER_YEAR = 252
_REGIMES: Tuple[MarketRegime, ...] = (
    MarketRegime.BULL_LOW_VOL,
    MarketRegime.SIDEWAYS_NORMAL,
    MarketRegime.RATE_HIKE_STRESS,
    MarketRegime.CREDIT_CRUNCH_CRASH,
)
_TRANSITION = np.array(
    [
        [0.985, 0.011, 0.003, 0.001],
        [0.014, 0.974, 0.009, 0.003],
        [0.004, 0.018, 0.968, 0.010],
        [0.005, 0.025, 0.010, 0.960],
    ],
    dtype=np.float64,
)


class MarketRegimeAgent:
    """Consumes raw ticks, sanitizes anomalies, estimates shrunk covariance & regime beliefs."""

    def __init__(self, bus: MessageBus, ewma_lambda: float = 0.94) -> None:
        self.bus = bus
        self.ewma_lambda = ewma_lambda
        self._n = len(INVESTABLE_UNIVERSE)
        self._prior_mu = np.array([x.annual_mu for x in INVESTABLE_UNIVERSE], dtype=np.float64)
        self._prior_vol = np.array([x.annual_vol for x in INVESTABLE_UNIVERSE], dtype=np.float64)
        self._prior_cov = np.diag(self._prior_vol**2)
        self._ewma_cov = self._prior_cov.copy()
        self._ewma_mu = self._prior_mu.copy()
        self._last_valid_prices: Dict[str, float] = {
            x.symbol: x.base_price for x in INVESTABLE_UNIVERSE
        }
        self._regime_probs = np.array([0.45, 0.35, 0.12, 0.08], dtype=np.float64)
        self._anomalies_caught: List[str] = []

    @property
    def anomalies_caught(self) -> List[str]:
        return list(self._anomalies_caught)

    def process_tick(self, tick: MarketTick) -> MarketBeliefState:
        sanitized: Dict[str, float] = {}
        day_anomalies: List[str] = []

        for sym in UNIVERSE_SYMBOLS:
            raw_p = tick.prices.get(sym, float("nan"))
            prev_p = self._last_valid_prices[sym]
            if not math.isfinite(raw_p) or raw_p <= 0.0:
                sanitized[sym] = prev_p
                msg = f"day={tick.day}:{sym}:INVALID_PRICE({raw_p})"
                day_anomalies.append(msg)
                self._anomalies_caught.append(msg)
            elif tick.day > 0 and abs(raw_p / prev_p - 1.0) > 0.45:
                # Circuit-breaker: reject unverified >45% single-day jump
                sanitized[sym] = prev_p
                msg = f"day={tick.day}:{sym}:SPIKE_REJECTED({raw_p:.2f} vs {prev_p:.2f})"
                day_anomalies.append(msg)
                self._anomalies_caught.append(msg)
            else:
                sanitized[sym] = raw_p

        if tick.day > 0:
            ret_vec = np.array(
                [sanitized[sym] / self._last_valid_prices[sym] - 1.0 for sym in UNIVERSE_SYMBOLS],
                dtype=np.float64,
            )
            ann_ret = ret_vec * TRADING_DAYS_PER_YEAR
            # Slow EWMA (half-life ~85 days) avoids chasing single-day return noise
            alpha = 0.008
            self._ewma_mu = (1.0 - alpha) * self._ewma_mu + alpha * ann_ret

            lam = self.ewma_lambda
            outer = np.outer(ret_vec, ret_vec) * TRADING_DAYS_PER_YEAR
            self._ewma_cov = lam * self._ewma_cov + (1.0 - lam) * outer
            self._update_regime_posterior(ret_vec)

        self._last_valid_prices = dict(sanitized)

        # Blend EWMA estimates with structural prior (shrinkage stabilizes optimization)
        cov_shrink = 0.35 if tick.day > 30 else 0.70
        mu_shrink = 0.75 if tick.day > 60 else 0.90
        blended_mu = (1.0 - mu_shrink) * self._ewma_mu + mu_shrink * self._prior_mu
        blended_cov = (1.0 - cov_shrink) * self._ewma_cov + cov_shrink * self._prior_cov
        blended_cov = 0.5 * (blended_cov + blended_cov.T)
        eigvals, eigvecs = np.linalg.eigh(blended_cov)
        eigvals = np.maximum(eigvals, 1e-6)
        blended_cov = eigvecs @ np.diag(eigvals) @ eigvecs.T

        regime_dict = {reg: float(p) for reg, p in zip(_REGIMES, self._regime_probs)}
        dom_regime = _REGIMES[int(np.argmax(self._regime_probs))]

        belief = MarketBeliefState(
            day=tick.day,
            symbols=UNIVERSE_SYMBOLS,
            sanitized_prices=sanitized,
            expected_annual_returns={
                sym: float(m) for sym, m in zip(UNIVERSE_SYMBOLS, blended_mu)
            },
            annual_cov_matrix=tuple(tuple(float(v) for v in row) for row in blended_cov),
            regime_probs=regime_dict,
            dominant_regime=dom_regime,
            sanitized_anomalies=tuple(day_anomalies),
        )

        self.bus.publish(
            AgentMessage(
                topic="market.belief",
                sender="MarketRegimeAgent",
                day=tick.day,
                payload_type="MarketBeliefState",
                summary=f"regime={dom_regime.value} anomalies={len(day_anomalies)}",
            )
        )
        return belief

    def _update_regime_posterior(self, daily_ret: np.ndarray) -> None:
        prior = _TRANSITION.T @ self._regime_probs
        # Focus regime inference on key macro indicators: FI_GSEC, EQ_LC, FI_CREDIT, ALT_GOLD
        dt = 1.0 / TRADING_DAYS_PER_YEAR
        eq_ret = daily_ret[4]  # EQ_LC
        gsec_ret = daily_ret[2]  # FI_GSEC

        regime_centers = {
            MarketRegime.BULL_LOW_VOL: (0.15 * dt, 0.07 * dt, 0.13 * math.sqrt(dt)),
            MarketRegime.SIDEWAYS_NORMAL: (0.08 * dt, 0.06 * dt, 0.16 * math.sqrt(dt)),
            MarketRegime.RATE_HIKE_STRESS: (0.01 * dt, -0.04 * dt, 0.22 * math.sqrt(dt)),
            MarketRegime.CREDIT_CRUNCH_CRASH: (-0.25 * dt, 0.08 * dt, 0.34 * math.sqrt(dt)),
        }

        log_likes = np.zeros(len(_REGIMES), dtype=np.float64)
        for i, reg in enumerate(_REGIMES):
            mu_eq, mu_gs, sig_eq = regime_centers[reg]
            sig_gs = sig_eq * 0.45
            ll = -0.5 * (((eq_ret - mu_eq) / sig_eq) ** 2 + ((gsec_ret - mu_gs) / sig_gs) ** 2)
            ll -= math.log(sig_eq * sig_gs)
            log_likes[i] = ll

        log_post = np.log(np.maximum(prior, 1e-12)) + log_likes
        log_post -= np.max(log_post)
        post = np.exp(log_post)
        self._regime_probs = post / np.sum(post)
