"""Immutable domain schemas and state models for multi-agent portfolio management."""

from __future__ import annotations

from enum import Enum
from typing import Dict, FrozenSet, List, Literal, Optional, Tuple
from pydantic import BaseModel, ConfigDict, Field


class AssetClass(str, Enum):
    FIXED_INCOME = "FIXED_INCOME"
    EQUITY = "EQUITY"
    ALTERNATIVE = "ALTERNATIVE"
    SPECULATIVE = "SPECULATIVE"


class RiskTier(str, Enum):
    CONSERVATIVE = "CONSERVATIVE"
    MODERATE_INCOME = "MODERATE_INCOME"
    BALANCED = "BALANCED"
    GROWTH = "GROWTH"
    AGGRESSIVE_HNI = "AGGRESSIVE_HNI"


class MarketRegime(str, Enum):
    BULL_LOW_VOL = "BULL_LOW_VOL"
    SIDEWAYS_NORMAL = "SIDEWAYS_NORMAL"
    RATE_HIKE_STRESS = "RATE_HIKE_STRESS"
    CREDIT_CRUNCH_CRASH = "CREDIT_CRUNCH_CRASH"


class InstrumentSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    name: str
    asset_class: AssetClass
    risk_rating: int = Field(ge=1, le=7)
    base_price: float = Field(gt=0.0)
    annual_mu: float
    annual_vol: float = Field(gt=0.0)
    half_spread_bps: float = Field(ge=0.0)
    fee_bps: float = Field(ge=0.0)
    dividend_yield: float = Field(ge=0.0, default=0.0)
    is_sovereign: bool = False
    is_restricted: bool = False


class MarketTick(BaseModel):
    model_config = ConfigDict(frozen=True)

    day: int = Field(ge=0)
    regime: MarketRegime
    prices: Dict[str, float]
    returns: Dict[str, float]
    dividend_yield_daily: Dict[str, float] = Field(default_factory=dict)
    injected_anomalies: Tuple[str, ...] = ()


class MarketBeliefState(BaseModel):
    model_config = ConfigDict(frozen=True)

    day: int
    symbols: Tuple[str, ...]
    sanitized_prices: Dict[str, float]
    expected_annual_returns: Dict[str, float]
    annual_cov_matrix: Tuple[Tuple[float, ...], ...]
    regime_probs: Dict[MarketRegime, float]
    dominant_regime: MarketRegime
    sanitized_anomalies: Tuple[str, ...] = ()


class ClientIPS(BaseModel):
    model_config = ConfigDict(frozen=True)

    account_id: str
    client_name: str
    risk_tier: RiskTier
    initial_capital: float = Field(gt=0.0)
    max_risk_rating: int = Field(ge=1, le=7)
    min_equity_pct: float = Field(ge=0.0, le=1.0)
    max_equity_pct: float = Field(ge=0.0, le=1.0)
    min_fi_pct: float = Field(ge=0.0, le=1.0)
    max_fi_pct: float = Field(ge=0.0, le=1.0)
    min_alt_pct: float = Field(ge=0.0, le=1.0)
    max_alt_pct: float = Field(ge=0.0, le=1.0)
    min_cash_pct: float = Field(ge=0.0, le=1.0)
    max_cash_pct: float = Field(ge=0.0, le=1.0)
    max_single_asset_pct: float = Field(gt=0.0, le=1.0)
    max_volatility: float = Field(gt=0.0)
    max_drawdown_trigger: float = Field(gt=0.0, le=1.0)
    max_daily_turnover: float = Field(gt=0.0, le=2.0, default=0.40)
    cooldown_days: int = Field(ge=0, default=3)
    kyc_verified: bool = True
    account_frozen: bool = False
    excluded_symbols: FrozenSet[str] = Field(default_factory=frozenset)
    scheduled_cashflows: Dict[int, float] = Field(default_factory=dict)
    liquidity_event_days: Tuple[int, ...] = ()
    downgrade_day: Optional[int] = None
    kyc_expiry_day: Optional[int] = None
    kyc_renew_day: Optional[int] = None


class ClientMandateState(BaseModel):
    model_config = ConfigDict(frozen=True)

    account_id: str
    day: int
    effective_min_cash_pct: float
    effective_max_cash_pct: float
    effective_max_equity_pct: float
    effective_max_volatility: float
    effective_max_risk_rating: int
    kyc_active: bool
    account_frozen: bool
    emergency_derisk: bool
    external_cashflow: float = 0.0
    reason: str = "STANDARD"


class TradeOrder(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    side: Literal["BUY", "SELL"]
    quantity: float = Field(gt=0.0)
    reference_price: float = Field(gt=0.0)

    @property
    def notional(self) -> float:
        return self.quantity * self.reference_price


class TradeProposal(BaseModel):
    model_config = ConfigDict(frozen=True)

    proposal_id: str
    account_id: str
    day: int
    strategist_id: str
    orders: Tuple[TradeOrder, ...]
    target_weights: Dict[str, float]
    rationale: str
    is_emergency_heal: bool = False
    is_initial_deployment: bool = False


class ComplianceViolation(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    description: str
    symbol: Optional[str] = None


class ComplianceVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    proposal_id: str
    account_id: str
    day: int
    approved: bool
    violations: Tuple[ComplianceViolation, ...] = ()
    worst_case_cash: float
    projected_volatility: float
    projected_band_violation: float
    audit_hash: str
    prev_audit_hash: str


class ExecutionReceipt(BaseModel):
    model_config = ConfigDict(frozen=True)

    proposal_id: str
    account_id: str
    day: int
    status: Literal["EXECUTED", "REJECTED", "NOOP"]
    filled_count: int
    total_fees: float
    total_slippage: float
    post_cash: float
    post_nav: float
    rejection_reasons: Tuple[str, ...] = ()


class PortfolioAccountState(BaseModel):
    """Point-in-time immutable snapshot of an account's holdings and ledger metrics."""

    model_config = ConfigDict(frozen=True)

    account_id: str
    day: int
    cash: float
    holdings: Dict[str, float]
    nav: float
    high_water_mark: float
    drawdown: float
    last_buy_day: Dict[str, int] = Field(default_factory=dict)
    last_sell_day: Dict[str, int] = Field(default_factory=dict)
    cumulative_fees: float = 0.0
    cumulative_slippage: float = 0.0
    cumulative_external_flows: float = 0.0
    cumulative_dividends: float = 0.0
    cumulative_turnover: float = 0.0


class AgentMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    topic: str
    sender: str
    day: int
    payload_type: str
    summary: str
