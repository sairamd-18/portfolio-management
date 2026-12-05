"""One-command CLI entrypoint for running, benchmarking, and stress-testing the APM system."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict

from src.engine.orchestrator import SimulationOrchestrator, SimulationReport
from src.ui.dashboard import render_dashboard_html, serialize_report_for_ui, serve_dashboard


def _report_to_dict(report: SimulationReport) -> Dict[str, Any]:
    return {
        "num_accounts": report.num_accounts,
        "horizon_days": report.horizon_days,
        "seed": report.seed,
        "stress_mode": report.stress_mode,
        "elapsed_seconds": round(report.elapsed_seconds, 4),
        "throughput_account_days_per_sec": round(report.throughput_account_days_per_sec, 1),
        "total_aum_start": round(report.total_aum_start, 2),
        "total_aum_end": round(report.total_aum_end, 2),
        "aggregate_metrics": {k: round(v, 5) for k, v in report.aggregate_metrics.items()},
        "benchmark_60_40_metrics": {k: round(v, 5) for k, v in report.benchmark_60_40_metrics.items()},
        "tier_metrics": {
            t: {k: round(v, 5) for k, v in m.items()} for t, m in report.tier_metrics.items()
        },
        "rebalance_latency_ms": {k: round(v, 4) for k, v in report.rebalance_latency_ms.items()},
        "account_day_latency_ms": {k: round(v, 4) for k, v in report.account_day_latency_ms.items()},
        "invariants": {
            "total_proposals": report.total_proposals,
            "approved_proposals": report.approved_proposals,
            "rejected_proposals": report.rejected_proposals,
            "executed_orders": report.executed_orders,
            "compliance_breaches_executed": report.compliance_breaches_executed,
            "unsuitable_trades_executed": report.unsuitable_trades_executed,
            "negative_cash_events": report.negative_cash_events,
            "short_sale_events": report.short_sale_events,
            "anomalies_sanitized": report.anomalies_sanitized,
            "audit_chain_valid": report.audit_chain_valid,
            "adversarial_blocked": report.adversarial_blocked,
            "adversarial_total": report.adversarial_total,
        },
    }


def _print_report(report: SimulationReport, title: str) -> None:
    agg = report.aggregate_metrics
    bench = report.benchmark_60_40_metrics
    print("=" * 78)
    print(f"  {title}")
    print("=" * 78)
    print(
        f"  Scope        : {report.num_accounts} Accounts x {report.horizon_days} Trading Days "
        f"({report.num_accounts * (report.horizon_days + 1):,} account-days)"
    )
    print(
        f"  Runtime      : {report.elapsed_seconds:.2f}s "
        f"({report.throughput_account_days_per_sec:,.0f} account-days/sec)"
    )
    print(
        f"  AUM Trajectory: ${report.total_aum_start:,.2f} -> ${report.total_aum_end:,.2f}"
    )
    print("-" * 78)
    print("  QUANTITATIVE PERFORMANCE (Time-Weighted Return, Net of Fees & Slippage)")
    print(
        f"  Portfolio Aggregate | AnnRet={agg['annual_return']:+.2%} | "
        f"AnnVol={agg['annual_vol']:.2%} | Sharpe={agg['sharpe']:.2f} | "
        f"Sortino={agg['sortino']:.2f} | MaxDD={agg['max_drawdown']:.2%} | "
        f"Calmar={agg['calmar']:.2f}"
    )
    print(
        f"  Static 60/40 Bench  | AnnRet={bench['annual_return']:+.2%} | "
        f"AnnVol={bench['annual_vol']:.2%} | Sharpe={bench['sharpe']:.2f} | "
        f"Sortino={bench['sortino']:.2f} | MaxDD={bench['max_drawdown']:.2%} | "
        f"Calmar={bench['calmar']:.2f}"
    )
    print("-" * 78)
    print("  PER-TIER BREAKDOWN")
    for tier, m in report.tier_metrics.items():
        print(
            f"  {tier:<16} | AnnRet={m['annual_return']:+.2%} | "
            f"AnnVol={m['annual_vol']:.2%} | Sharpe={m['sharpe']:.2f} | "
            f"MaxDD={m['max_drawdown']:.2%}"
        )
    print("-" * 78)
    rb = report.rebalance_latency_ms
    ad = report.account_day_latency_ms
    print(
        f"  LATENCY (ms) | Rebalance: p50={rb['p50_ms']:.3f} p95={rb['p95_ms']:.3f} "
        f"p99={rb['p99_ms']:.3f} | Account-Day: p50={ad['p50_ms']:.4f} p99={ad['p99_ms']:.3f}"
    )
    print("-" * 78)
    print("  INVARIANT & COMPLIANCE AUDIT SUMMARY")
    print(
        f"  Proposals={report.total_proposals} (Approved={report.approved_proposals}, "
        f"Rejected={report.rejected_proposals}) | Executed Orders={report.executed_orders}"
    )
    print(
        f"  Compliance Breaches Executed : {report.compliance_breaches_executed}  | "
        f"Unsuitable Trades Executed : {report.unsuitable_trades_executed}"
    )
    print(
        f"  Negative Cash Events         : {report.negative_cash_events}  | "
        f"Short Sale Events          : {report.short_sale_events}"
    )
    print(
        f"  Tick Anomalies Sanitized     : {report.anomalies_sanitized}  | "
        f"Adversarial Probes Blocked : {report.adversarial_blocked}/{report.adversarial_total}"
    )
    print(
        f"  SHA-256 Audit Chain Valid    : {report.audit_chain_valid}  | "
        f"Bus Messages Published     : {report.bus_message_count:,}"
    )
    print("=" * 78)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="yubi-apm",
        description="Yubi Wealth Autonomous Portfolio Management System (Problem 5)",
    )
    subparsers = parser.add_subparsers(dest="command", required=False)

    run_p = subparsers.add_parser("run", help="Run 50-account x 2-year continuous simulation")
    run_p.add_argument("--accounts", type=int, default=50)
    run_p.add_argument("--days", type=int, default=504)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--stress", action="store_true")
    run_p.add_argument("--json-out", type=str, default=None)

    subparsers.add_parser("stress", help="Run adversarial crash + multi-seed stress suite")
    subparsers.add_parser("benchmark", help="Run baseline vs 10x account scaling benchmark")

    ui_p = subparsers.add_parser("ui", help="Launch interactive web dashboard on http://127.0.0.1:8501")
    ui_p.add_argument("--host", type=str, default="127.0.0.1")
    ui_p.add_argument("--port", type=int, default=8501)
    ui_p.add_argument("--seed", type=int, default=42)
    ui_p.add_argument("--stress", action="store_true")

    rep_p = subparsers.add_parser("report", help="Generate self-contained HTML dashboard report")
    rep_p.add_argument("--out", type=str, default="dashboard.html")
    rep_p.add_argument("--seed", type=int, default=42)
    rep_p.add_argument("--stress", action="store_true")

    args = parser.parse_args(argv)
    cmd = args.command or "run"

    if cmd == "run":
        orch = SimulationOrchestrator(
            num_accounts=args.accounts,
            horizon_days=args.days,
            market_seed=args.seed,
            stress_mode=args.stress,
            inject_corrupt_ticks=True,
            enable_adversarial_probes=True,
        )
        report = orch.run()
        _print_report(report, "YUBI WEALTH - AUTONOMOUS PORTFOLIO MANAGEMENT (2-YEAR RUN)")
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(_report_to_dict(report), f, indent=2)
        return 0 if (
            report.compliance_breaches_executed == 0
            and report.unsuitable_trades_executed == 0
            and report.audit_chain_valid
        ) else 1

    if cmd == "stress":
        for seed in (42, 1337, 9001):
            orch = SimulationOrchestrator(
                num_accounts=50,
                horizon_days=504,
                market_seed=seed,
                stress_mode=True,
                inject_corrupt_ticks=True,
                enable_adversarial_probes=True,
            )
            rep = orch.run()
            _print_report(rep, f"STRESS & CRASH BENCHMARK (Seed={seed})")
            if rep.compliance_breaches_executed > 0 or rep.unsuitable_trades_executed > 0:
                return 1
        return 0

    if cmd == "benchmark":
        base = SimulationOrchestrator(num_accounts=50, horizon_days=504, market_seed=42).run()
        _print_report(base, "BASELINE BENCHMARK (50 Accounts x 504 Days)")
        scaled = SimulationOrchestrator(num_accounts=250, horizon_days=504, market_seed=42).run()
        _print_report(scaled, "5X SCALE BENCHMARK (250 Accounts x 504 Days)")
        return 0

    if cmd == "ui":
        serve_dashboard(host=args.host, port=args.port, seed=args.seed, stress=args.stress)
        return 0

    if cmd == "report":
        report = SimulationOrchestrator(
            num_accounts=50,
            horizon_days=504,
            market_seed=args.seed,
            stress_mode=args.stress,
            inject_corrupt_ticks=True,
            enable_adversarial_probes=True,
        ).run()
        html = render_dashboard_html(serialize_report_for_ui(report), live_api=False)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"Wrote standalone interactive dashboard to {args.out}")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
