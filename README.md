# Yubi Engineering Campus Challenge — Problem 5: Autonomous Portfolio Management System

> **ONE-COMMAND EXECUTION (Builds & Runs End-to-End in ~21s, <3 min limit):**
> ```bash
> docker build -t yubi-apm-p5 . && docker run --rm yubi-apm-p5
> ```
> *(Or run `make run` / `python -m src.cli run` in a local Python 3.11+ environment.)*

A deterministic, multi-agent wealth management engine that executes continuous asset allocation across **50 distinct client accounts** over a **2-year (504 trading-day) horizon** with **zero compliance breaches, zero unsuitable trades, zero negative cash, and cryptographic auditability**.

---

## Quickstart & Evaluation Commands

- **Build & Run in Docker (Recommended):**
  ```bash
  docker build -t yubi-apm-p5 . && docker run --rm yubi-apm-p5
  ```
- **Make (installs pinned dependencies if missing, then executes end-to-end):**
  ```bash
  make run
  ```
- **Direct Python CLI (when dependencies from `requirements.txt` are already installed):**
  ```bash
  python -m src.cli run
  ```

Additional commands:
- **Automated Test Suite** (unit, `INV-01`..`INV-09`, adversarial red-team, concurrency, out-of-sample stress):
  ```bash
  python -m pytest tests/
  ```
- **Multi-Seed Crash & Stress Suite**:
  ```bash
  python -m src.cli stress
  ```
- **Scale Benchmark (50 vs. 250 accounts):**
  ```bash
  python -m src.cli benchmark
  ```
- **Interactive Control Tower Web UI (`http://127.0.0.1:8501`):**
  ```bash
  python -m src.cli ui
  ```
- **Standalone Interactive HTML Report (`dashboard.html`):**
  ```bash
  python -m src.cli report --out dashboard.html
  ```

---

## Multi-Agent Architectural Flow

```
MarketSimulator (4-Regime Student-t + Corrupted Ticks)
        │
        ▼
[1. MarketRegimeAgent] ──► Sanitizes NaNs / negative prices / >45% spikes
        │                  Estimates shrunk covariance (Sigma) + Bayesian regime posterior
        ▼
[2. ClientLifecycleAgent] ► Evaluates KYC status, scheduled SIPs/withdrawals,
        │                   20-day liquidity staging, tier downgrades, HWM drawdown triggers
        ▼
[3. PortfolioStrategistAgent] ► Solves constrained convex MVO + TC penalty (SLSQP w/ analytical Jacobians)
        │                       Respects cooldowns, turnover caps, & interior safety buffers
        ▼
[4. ComplianceGuardianAgent] ► Independent Zero-Trust Gatekeeper (INV-01 .. INV-09)
        │                      Appends every verdict to a SHA-256 hash-chained audit ledger
        ▼
[5. ExecutionLedgerAgent] ──► Per-account RLock + idempotency + SELL-before-BUY settlement
                              Double-entry cash/position ledger + post-trade invariant assertions
```

---

## Repository Structure

```
├── README.md                 # Architectural overview and one-command execution
├── SUBMISSION.md             # Technical engineering report (<= 800 words)
├── Dockerfile                # Reproducible Python 3.14-slim container
├── Makefile                  # Convenience run/test/stress/docker targets
├── pyproject.toml            # Project metadata & pytest configuration
├── requirements.txt          # Strictly pinned dependencies (numpy, scipy, pandas, pydantic, pytest)
├── src/
│   ├── core/                 # Immutable schemas, exceptions, MessageBus, shared portfolio math
│   ├── market/               # 13-instrument multi-asset universe & regime-switching simulator
│   ├── clients/              # Deterministic generator for 50 heterogeneous client IPS mandates
│   ├── agents/               # MarketRegime, ClientLifecycle, Strategist, ComplianceGuardian, ExecutionLedger
│   ├── engine/               # SimulationOrchestrator & TWR/Sharpe/Sortino/CVaR/latency analytics
│   └── cli.py                # CLI entrypoint (`run`, `stress`, `benchmark`)
└── tests/                    # Automated unit, invariant, concurrency, adversarial, & E2E suites
```
