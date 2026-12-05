**Submission Header:** Problem 5 – Autonomous Portfolio Management System  
**Candidate Name:** [Full Name]  
**Institution & Roll Identifier:** [College Name | Roll Number]  
**GitHub Repository Link:** [URL]  
**Target Commit Hash:** [Exact 7-to-40 character SHA]

---

## 1. Problem Definition
Institutional wealth platforms must continuously manage heterogeneous client portfolios across shifting macro regimes, cashflows, and lifecycle events while strictly obeying every Investment Policy Statement (IPS) and regulatory suitability rule. The core engineering challenge is guaranteeing **zero compliance breaches, zero unsuitable trades, and exact accounting conservation** across 50 distinct accounts over 504 trading days (~25,250 account-days) without resorting to brittle lookup tables.

## 2. Solution Approach with Usecase
A wealth advisor onboards 50 clients across five risk tiers (`CONSERVATIVE` to `AGGRESSIVE_HNI`) with bespoke allocation bands, ESG exclusions, scheduled SIPs/withdrawals, and KYC/downgrade schedules. Daily execution proceeds through five decoupled agents over a typed `MessageBus`:
1. `MarketRegimeAgent` sanitizes corrupted ticks and updates Bayesian regime beliefs.
2. `ClientLifecycleAgent` stages cash 20 days ahead of planned redemptions, enforces KYC freezes, and triggers High-Water Mark (HWM) de-risking.
3. `PortfolioStrategistAgent` proposes cost-aware convex rebalances.
4. `ComplianceGuardianAgent` acts as a non-overridable zero-trust veto layer checking nine formal invariants (`INV-01`–`INV-09`).
5. `ExecutionLedgerAgent` settles approved orders atomically.

**Key Trade-Off:** Decoupling proposal generation (`Strategist`) from deterministic verification (`ComplianceGuardian`) incurs ~0.1 ms extra per proposal over inline filtering, but eliminates single-point-of-failure policy bypasses.

## 3. User Interface Design
The system provides both an operator CLI (`python -m src.cli run|stress|benchmark`) and a zero-dependency **Control Tower Web UI** (`python -m src.cli ui`, or static `python -m src.cli report`) displaying aggregate TWR vs. 60/40 curves, per-tier risk/return tables, an interactive 50-account IPS band inspector, live seed/stress re-runs, and a filterable `SHA-256` compliance audit log.

## 4. System Architecture & Technical Approach
- **Market Inference:** Correlated Student-$t$ ($df=6$) market dynamics across 13 instruments (Fixed Income, Equity, Alternatives, and 3 restricted Speculative assets) and 4 regimes (`BULL_LOW_VOL`, `SIDEWAYS_NORMAL`, `RATE_HIKE_STRESS`, `CREDIT_CRUNCH_CRASH`). `MarketRegimeAgent` blends slow EWMA estimates ($\alpha=0.008$) with structural priors via covariance shrinkage and eigenvalue flooring for guaranteed PSD stability.
- **Convex Optimization:** `PortfolioStrategistAgent` maximizes $\mu^\top w - \frac{\lambda}{2} w^\top \Sigma w - \gamma_{\text{tc}}\sum\sqrt{(w_j - w_{\text{curr},j})^2 + \epsilon}$ via SciPy `SLSQP` with **precomputed analytical Jacobians**, regime-scaled risk aversion $\lambda$, interior compliance safety margins, and a guaranteed-feasible minimum-variance fallback.
- **Data Structures:** Immutable Pydantic v2 schemas (`frozen=True`), per-account `threading.RLock` ledgers, and a SHA-256 hash-chained `ComplianceVerdict` audit log.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed non-negotiable invariants:
- `INV-01`: Active KYC and non-frozen account gate.
- `INV-02`: Zero unsuitable/restricted `BUY` orders (blocks `SPEC_*`, exclusions, and over-risk assets while allowing liquidation of downgraded legacy holdings).
- `INV-03`: Zero short-selling ($q_j \ge 0$).
- `INV-04`: Cash conservation & worst-case liquidity buffer (SELL-before-BUY settlement + 2 bps slippage reserve).
- `INV-05`: Asset-class band compliance and strict monotonic drift healing.
- `INV-06`: Single-asset concentration cap.
- `INV-07`: Ex-ante volatility ceiling ($\sqrt{w^\top \Sigma w} \le \sigma_{\max}$).
- `INV-08`: Daily turnover cap and anti-churning cooldown.
- `INV-09`: Idempotency (`proposal_id` deduplication) preventing concurrent double-allocation.

Edge cases tested: NaN/negative/4.5x fat-finger tick injection, unexpected large redemptions, KYC expiry windows, tier downgrades, 16-thread race attacks, and 100 hostile `AdversarialRogueStrategist` probes.

## 6. Empirical Benchmarks & Performance Metrics
Baseline 50-account × 504-day run (Python 3.14.5, seed=42, net of spread/fees, 5% risk-free rate):
- **Runtime & Throughput:** `21.23 s` (`1,190` account-days/sec); rebalance latency `p50=3.671 ms`, `p95=6.334 ms`, `p99=7.998 ms`.
- **Aggregate TWR vs. Static 60/40:** Portfolio AnnRet `+3.11%`, Vol `7.79%`, MaxDD `11.77%`, Calmar `0.26` vs. 60/40 AnnRet `+3.00%`, Vol `11.43%`, MaxDD `19.28%`, Calmar `0.16` (Conservative tier: `+9.55%`, Sharpe `1.44`, MaxDD `2.21%`).
- **Safety Verification:** `4,548` proposals (`4,444` approved, `104` rejected including `100/100` adversarial probes blocked), **`0` compliance breaches**, **`0` unsuitable trades**, **`0` negative cash/short-sale events**, `3` corrupt ticks sanitized, `SHA-256` audit chain valid (`True`), and `20/20` automated pytest cases passing.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** Solving per-account `SLSQP` preserves individualized tax/exclusion/cooldown constraints over pooled model portfolios, trading CPU time for bespoke suitability.
- **10× Scale Bottleneck:** At 500 accounts × 504 days (~250k account-days), sequential Python `SLSQP` (~3.7 ms/solve) becomes CPU-bound (~180–220 s). **Remediation:** Shard accounts across a `ProcessPoolExecutor` by `account_id`, cache unconstrained tier-level weights across identical exclusion fingerprints, and warm-start a vectorized C/Numba ADMM QP solver.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Utilized:** Gemini (Antigravity coding assistant) for scaffolding, test generation, and optimization diagnostics.
- **Diagnosed Flaw & Fix:** The initial `SLSQP` formulation omitted analytical Jacobians on linear band constraints and optimized right onto hard IPS boundaries (`max_single_asset_pct` and `max_fi_pct`). During live execution, finite-difference Jacobians pushed runtime to `181.60 s`, while 2 bps slippage buffers caused post-trade weight denominator drift (`0.5003 -> 0.5004`), triggering spurious `INV-05`/`INV-06` rejections and 333 drift-healing mismatches. Adding analytical NumPy constraint Jacobians, interior safety margins (`0.3%–0.5%`), and slow-EWMA shrinkage cut runtime 8.5× to `21.23 s` and reduced compliance breaches to `0`.
