"""End-to-end 50-account x 2-year simulation, out-of-sample, and stress tests."""

from __future__ import annotations

from src.engine.orchestrator import SimulationOrchestrator


def test_e2e_50_accounts_two_years_zero_breaches() -> None:
    orch = SimulationOrchestrator(
        num_accounts=50,
        horizon_days=504,
        market_seed=42,
        client_seed=101,
        stress_mode=False,
        inject_corrupt_ticks=True,
        enable_adversarial_probes=True,
    )
    report = orch.run()

    assert report.num_accounts == 50
    assert report.horizon_days == 504
    assert report.elapsed_seconds < 180.0
    assert report.compliance_breaches_executed == 0
    assert report.unsuitable_trades_executed == 0
    assert report.negative_cash_events == 0
    assert report.short_sale_events == 0
    assert report.anomalies_sanitized == 3
    assert report.adversarial_blocked == report.adversarial_total == 100
    assert report.audit_chain_valid

    # Verify KYC freeze lifecycle event on CL-015 during days [150, 165)
    cl15_executed_during_expiry = [
        rec
        for rec in orch.compliance_agent.audit_chain
        if rec.account_id == "CL-015" and 150 <= rec.day < 165 and rec.approved
    ]
    assert len(cl15_executed_during_expiry) == 0


def test_out_of_sample_stress_and_flash_crash_generalization() -> None:
    orch = SimulationOrchestrator(
        num_accounts=50,
        horizon_days=504,
        market_seed=2027,
        client_seed=999,
        stress_mode=True,
        inject_corrupt_ticks=True,
        enable_adversarial_probes=True,
    )
    report = orch.run()

    assert report.compliance_breaches_executed == 0
    assert report.unsuitable_trades_executed == 0
    assert report.negative_cash_events == 0
    assert report.short_sale_events == 0
    assert report.adversarial_blocked == report.adversarial_total == 100
    assert report.audit_chain_valid
