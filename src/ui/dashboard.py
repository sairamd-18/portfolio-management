"""Interactive Yubi Wealth Control Tower web dashboard (zero external UI dependencies)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

from src.engine.orchestrator import SimulationOrchestrator, SimulationReport


def serialize_report_for_ui(report: SimulationReport) -> Dict[str, Any]:
    return {
        "num_accounts": report.num_accounts,
        "horizon_days": report.horizon_days,
        "seed": report.seed,
        "stress_mode": report.stress_mode,
        "elapsed_seconds": round(report.elapsed_seconds, 2),
        "throughput": round(report.throughput_account_days_per_sec, 0),
        "total_aum_start": round(report.total_aum_start, 2),
        "total_aum_end": round(report.total_aum_end, 2),
        "aggregate_metrics": {k: round(v, 5) for k, v in report.aggregate_metrics.items()},
        "benchmark_metrics": {k: round(v, 5) for k, v in report.benchmark_60_40_metrics.items()},
        "tier_metrics": {
            t: {k: round(v, 5) for k, v in m.items()} for t, m in report.tier_metrics.items()
        },
        "rebalance_latency_ms": {k: round(v, 3) for k, v in report.rebalance_latency_ms.items()},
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
            "bus_message_count": report.bus_message_count,
        },
        "agg_twr_curve": report.agg_twr_curve or [],
        "bench_curve": report.bench_curve or [],
        "account_details": report.account_details or [],
        "audit_records": report.audit_records or [],
    }


def render_dashboard_html(initial_payload: Dict[str, Any], live_api: bool = True) -> str:
    payload_json = json.dumps(initial_payload)
    live_flag = "true" if live_api else "false"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Yubi Wealth — Autonomous Portfolio Management Control Tower</title>
<style>
  :root {{
    --bg: #0b101b; --panel: #131b2e; --panel2: #19243d; --border: #263554;
    --text: #e6edf7; --muted: #93a4c3; --accent: #38bdf8; --green: #22c55e;
    --red: #ef4444; --amber: #f59e0b; --purple: #a78bfa;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }}
  header {{ background: linear-gradient(90deg, #0f172a, #172554); border-bottom: 1px solid var(--border); padding: 16px 28px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }}
  header h1 {{ font-size: 1.2rem; font-weight: 700; letter-spacing: 0.2px; }}
  header .sub {{ color: var(--muted); font-size: 0.82rem; }}
  .controls {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .controls input, .controls select {{ background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 0.85rem; }}
  .controls label {{ font-size: 0.82rem; color: var(--muted); display: flex; align-items: center; gap: 5px; }}
  .btn {{ background: var(--accent); color: #061326; font-weight: 600; border: none; border-radius: 6px; padding: 7px 14px; cursor: pointer; font-size: 0.85rem; }}
  .btn:disabled {{ opacity: 0.5; cursor: wait; }}
  .container {{ max-width: 1380px; margin: 0 auto; padding: 20px 24px 48px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .label {{ font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }}
  .kpi .val {{ font-size: 1.4rem; font-weight: 700; margin-top: 4px; }}
  .kpi .delta {{ font-size: 0.78rem; color: var(--muted); margin-top: 2px; }}
  .ok {{ color: var(--green); }} .bad {{ color: var(--red); }} .warn {{ color: var(--amber); }}
  .tabs {{ display: flex; gap: 8px; border-bottom: 1px solid var(--border); margin-bottom: 18px; }}
  .tab {{ background: transparent; color: var(--muted); border: none; border-bottom: 2px solid transparent; padding: 10px 16px; cursor: pointer; font-weight: 600; font-size: 0.9rem; }}
  .tab.active {{ color: var(--accent); border-bottom-color: var(--accent); }}
  .panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; margin-bottom: 16px; }}
  .panel h2 {{ font-size: 0.98rem; margin-bottom: 12px; color: var(--text); display: flex; justify-content: space-between; align-items: center; }}
  .two-col {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; }}
  @media (max-width: 980px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  canvas {{ width: 100%; height: 290px; display: block; background: #0d1424; border-radius: 8px; border: 1px solid var(--border); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.76rem; text-transform: uppercase; }}
  tr:hover {{ background: rgba(56, 189, 248, 0.06); }}
  tr.clickable {{ cursor: pointer; }}
  tr.selected {{ background: rgba(56, 189, 248, 0.14); }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.73rem; font-weight: 600; }}
  .badge-ok {{ background: rgba(34, 197, 94, 0.16); color: var(--green); }}
  .badge-bad {{ background: rgba(239, 68, 68, 0.16); color: var(--red); }}
  .badge-tier {{ background: rgba(167, 139, 250, 0.16); color: var(--purple); }}
  .band-row {{ margin-bottom: 10px; }}
  .band-head {{ display: flex; justify-content: space-between; font-size: 0.8rem; margin-bottom: 4px; }}
  .band-track {{ position: relative; height: 14px; background: #0d1424; border-radius: 7px; border: 1px solid var(--border); overflow: hidden; }}
  .band-range {{ position: absolute; top: 0; bottom: 0; background: rgba(56, 189, 248, 0.25); border-left: 2px solid var(--accent); border-right: 2px solid var(--accent); }}
  .band-dot {{ position: absolute; top: 2px; width: 10px; height: 10px; border-radius: 50%; background: var(--green); transform: translateX(-50%); }}
  .scroll-table {{ max-height: 440px; overflow-y: auto; }}
  .hidden {{ display: none; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Yubi Wealth — Autonomous Portfolio Management (Problem 5)</h1>
    <div class="sub" id="subtitle">50 Client Accounts • 504 Trading Days (2-Year Horizon) • Zero-Trust Multi-Agent Pipeline</div>
  </div>
  <div class="controls" id="liveControls">
    <label>Seed <input type="number" id="seedInput" value="42" style="width:76px"></label>
    <label><input type="checkbox" id="stressInput"> Stress / Flash-Crash Mode</label>
    <button class="btn" id="runBtn" onclick="runSimulation()">Run Simulation</button>
  </div>
</header>

<div class="container">
  <div class="kpi-grid" id="kpiGrid"></div>

  <div class="tabs">
    <button class="tab active" onclick="switchTab('overview', this)">Overview &amp; TWR Curves</button>
    <button class="tab" onclick="switchTab('accounts', this)">50 Client Accounts</button>
    <button class="tab" onclick="switchTab('audit', this)">Compliance &amp; SHA-256 Audit</button>
  </div>

  <div id="tab-overview">
    <div class="two-col">
      <div class="panel">
        <h2>
          <span>Aggregate Portfolio TWR vs. Static 60/40 Benchmark (Base = 100)</span>
          <span class="sub" id="legendText">Blue: Multi-Agent Portfolio | Amber: Static 60/40</span>
        </h2>
        <canvas id="twrCanvas" width="800" height="290"></canvas>
      </div>
      <div class="panel">
        <h2>System Invariants &amp; Latency Telemetry</h2>
        <div id="invariantSummary"></div>
      </div>
    </div>

    <div class="panel">
      <h2>Per-Risk-Tier Performance Breakdown (Time-Weighted, Net of Fees &amp; Slippage)</h2>
      <table id="tierTable">
        <thead>
          <tr><th>Risk Tier</th><th>Ann. Return</th><th>Ann. Vol</th><th>Sharpe</th><th>Sortino</th><th>Max Drawdown</th><th>Calmar</th></tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div id="tab-accounts" class="hidden">
    <div class="two-col">
      <div class="panel">
        <h2>
          <span>Client Accounts (<span id="acctCount">50</span>)</span>
          <span class="controls">
            <select id="tierFilter" onchange="renderAccounts()">
              <option value="ALL">All Tiers</option>
              <option value="CONSERVATIVE">CONSERVATIVE</option>
              <option value="MODERATE_INCOME">MODERATE_INCOME</option>
              <option value="BALANCED">BALANCED</option>
              <option value="GROWTH">GROWTH</option>
              <option value="AGGRESSIVE_HNI">AGGRESSIVE_HNI</option>
            </select>
            <input type="text" id="acctSearch" placeholder="Search CL-001..." oninput="renderAccounts()" style="width:130px">
          </span>
        </h2>
        <div class="scroll-table">
          <table id="acctTable">
            <thead>
              <tr><th>Account</th><th>Tier</th><th>NAV</th><th>Cash</th><th>Max DD</th><th>Eq %</th><th>FI %</th></tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
      <div class="panel" id="acctInspector">
        <h2>Account IPS Inspector</h2>
        <div id="inspectorBody" class="sub">Select any client account on the left to inspect IPS bands and holdings.</div>
      </div>
    </div>
  </div>

  <div id="tab-audit" class="hidden">
    <div class="panel">
      <h2>
        <span>Cryptographic Compliance Audit Chain (INV-01 .. INV-09)</span>
        <span class="controls">
          <select id="auditFilter" onchange="renderAudit()">
            <option value="ALL">All Sampled Records</option>
            <option value="REJECTED">Rejected Only</option>
            <option value="APPROVED">Approved Only</option>
          </select>
        </span>
      </h2>
      <div class="scroll-table">
        <table id="auditTable">
          <thead>
            <tr><th>Day</th><th>Account</th><th>Proposal ID</th><th>Verdict</th><th>Proj Vol</th><th>Worst Cash</th><th>Violation Details</th><th>SHA-256</th></tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<script>
let DATA = {payload_json};
const LIVE_API = {live_flag};
let selectedAccountId = null;

if (!LIVE_API) {{
  document.getElementById("liveControls").style.display = "none";
}}

function fmtPct(v) {{ return (v * 100).toFixed(2) + "%"; }}
function fmtMoney(v) {{ return "$" + Number(v).toLocaleString(undefined, {{minimumFractionDigits: 0, maximumFractionDigits: 0}}); }}

function switchTab(name, btn) {{
  ["overview", "accounts", "audit"].forEach(t => {{
    document.getElementById("tab-" + t).classList.toggle("hidden", t !== name);
  }});
  document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  if (name === "overview") drawChart();
}}

function renderAll() {{
  document.getElementById("seedInput").value = DATA.seed;
  document.getElementById("stressInput").checked = !!DATA.stress_mode;
  document.getElementById("subtitle").textContent =
    `${{DATA.num_accounts}} Client Accounts • ${{DATA.horizon_days}} Trading Days • Seed=${{DATA.seed}} • ${{DATA.stress_mode ? "STRESS MODE" : "STANDARD MODE"}}`;

  const agg = DATA.aggregate_metrics;
  const bench = DATA.benchmark_metrics;
  const inv = DATA.invariants;

  const kpis = [
    {{ label: "Total AUM", val: fmtMoney(DATA.total_aum_end), delta: `Start: ${{fmtMoney(DATA.total_aum_start)}}`, cls: "" }},
    {{ label: "Aggregate Ann. Return", val: (agg.annual_return >= 0 ? "+" : "") + fmtPct(agg.annual_return), delta: `60/40 Bench: ${{(bench.annual_return >= 0 ? "+" : "") + fmtPct(bench.annual_return)}}`, cls: agg.annual_return >= bench.annual_return ? "ok" : "" }},
    {{ label: "Max Drawdown vs 60/40", val: fmtPct(agg.max_drawdown), delta: `60/40 Bench: ${{fmtPct(bench.max_drawdown)}} | Vol: ${{fmtPct(agg.annual_vol)}}`, cls: "ok" }},
    {{ label: "Compliance Breaches", val: `${{inv.compliance_breaches_executed}} / ${{inv.unsuitable_trades_executed}}`, delta: "Breaches / Unsuitable Trades", cls: (inv.compliance_breaches_executed === 0 && inv.unsuitable_trades_executed === 0) ? "ok" : "bad" }},
    {{ label: "Adversarial Blocked", val: `${{inv.adversarial_blocked}} / ${{inv.adversarial_total}}`, delta: `SHA-256 Chain: ${{inv.audit_chain_valid ? "VALID" : "BROKEN"}}`, cls: inv.audit_chain_valid ? "ok" : "bad" }},
    {{ label: "Runtime & Rebalance p50", val: `${{DATA.elapsed_seconds}}s`, delta: `p50=${{DATA.rebalance_latency_ms.p50_ms}}ms | p99=${{DATA.rebalance_latency_ms.p99_ms}}ms`, cls: "" }},
  ];
  document.getElementById("kpiGrid").innerHTML = kpis.map(k =>
    `<div class="kpi"><div class="label">${{k.label}}</div><div class="val ${{k.cls}}">${{k.val}}</div><div class="delta">${{k.delta}}</div></div>`
  ).join("");

  document.getElementById("invariantSummary").innerHTML = `
    <table>
      <tr><td>Total Proposals Evaluated</td><td><strong>${{inv.total_proposals.toLocaleString()}}</strong> (${{inv.approved_proposals}} approved, ${{inv.rejected_proposals}} rejected)</td></tr>
      <tr><td>Executed Orders</td><td><strong>${{inv.executed_orders.toLocaleString()}}</strong></td></tr>
      <tr><td>Negative Cash / Short Sales</td><td class="ok"><strong>${{inv.negative_cash_events}}</strong> / <strong>${{inv.short_sale_events}}</strong></td></tr>
      <tr><td>Corrupted Ticks Sanitized</td><td><strong>${{inv.anomalies_sanitized}}</strong></td></tr>
      <tr><td>Throughput</td><td><strong>${{Number(DATA.throughput).toLocaleString()}}</strong> account-days/sec</td></tr>
      <tr><td>MessageBus Events</td><td><strong>${{inv.bus_message_count.toLocaleString()}}</strong></td></tr>
      <tr><td>Account-Day Latency (p50 / p99)</td><td>${{DATA.account_day_latency_ms.p50_ms}} ms / ${{DATA.account_day_latency_ms.p99_ms}} ms</td></tr>
    </table>`;

  const tierBody = document.querySelector("#tierTable tbody");
  tierBody.innerHTML = Object.entries(DATA.tier_metrics).map(([tier, m]) => `
    <tr>
      <td><span class="badge badge-tier">${{tier}}</span></td>
      <td>${{(m.annual_return >= 0 ? "+" : "") + fmtPct(m.annual_return)}}</td>
      <td>${{fmtPct(m.annual_vol)}}</td>
      <td>${{m.sharpe.toFixed(2)}}</td>
      <td>${{m.sortino.toFixed(2)}}</td>
      <td>${{fmtPct(m.max_drawdown)}}</td>
      <td>${{m.calmar.toFixed(2)}}</td>
    </tr>`).join("");

  if (!selectedAccountId && DATA.account_details.length > 0) {{
    selectedAccountId = DATA.account_details[0].account_id;
  }}
  renderAccounts();
  renderAudit();
  drawChart();
}}

function drawChart() {{
  const canvas = document.getElementById("twrCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const a = DATA.agg_twr_curve || [];
  const b = DATA.bench_curve || [];
  if (a.length < 2) return;

  const allVals = a.concat(b);
  const minV = Math.min(...allVals) * 0.985;
  const maxV = Math.max(...allVals) * 1.015;
  const padL = 48, padR = 18, padT = 18, padB = 26;
  const cw = w - padL - padR, ch = h - padT - padB;

  const xPos = i => padL + (i / (a.length - 1)) * cw;
  const yPos = v => padT + (1 - (v - minV) / Math.max(maxV - minV, 1e-6)) * ch;

  // Grid lines
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#93a4c3";
  ctx.font = "11px sans-serif";
  for (let g = 0; g <= 4; g++) {{
    const val = minV + (g / 4) * (maxV - minV);
    const y = yPos(val);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillText(val.toFixed(1), 6, y + 4);
  }}
  ctx.fillText("Day 0", padL, h - 6);
  ctx.fillText("Day " + (a.length - 1), w - 62, h - 6);

  function plotSeries(arr, color) {{
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    arr.forEach((v, i) => {{
      const x = xPos(i), y = yPos(v);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }});
    ctx.stroke();
  }}
  plotSeries(b, "#f59e0b");
  plotSeries(a, "#38bdf8");
}}

function renderAccounts() {{
  const tier = document.getElementById("tierFilter").value;
  const q = document.getElementById("acctSearch").value.trim().toLowerCase();
  const rows = (DATA.account_details || []).filter(a =>
    (tier === "ALL" || a.risk_tier === tier) &&
    (!q || a.account_id.toLowerCase().includes(q) || a.client_name.toLowerCase().includes(q))
  );
  document.getElementById("acctCount").textContent = rows.length;
  const tbody = document.querySelector("#acctTable tbody");
  tbody.innerHTML = rows.map(a => `
    <tr class="clickable ${{a.account_id === selectedAccountId ? 'selected' : ''}}" onclick="selectAccount('${{a.account_id}}')">
      <td><strong>${{a.account_id}}</strong></td>
      <td><span class="badge badge-tier">${{a.risk_tier}}</span></td>
      <td>${{fmtMoney(a.nav)}}</td>
      <td>${{fmtMoney(a.cash)}}</td>
      <td>${{fmtPct(a.drawdown)}}</td>
      <td>${{fmtPct(a.class_weights.EQUITY || 0)}}</td>
      <td>${{fmtPct(a.class_weights.FIXED_INCOME || 0)}}</td>
    </tr>`).join("");
  renderInspector();
}}

function selectAccount(id) {{
  selectedAccountId = id;
  renderAccounts();
}}

function renderInspector() {{
  const acct = (DATA.account_details || []).find(a => a.account_id === selectedAccountId);
  if (!acct) return;
  const classes = ["EQUITY", "FIXED_INCOME", "ALTERNATIVE", "CASH"];
  const bandsHtml = classes.map(c => {{
    const actual = acct.class_weights[c] || 0;
    const [lo, hi] = acct.bands[c];
    return `
      <div class="band-row">
        <div class="band-head"><span>${{c}}</span><span>Actual: <strong>${{fmtPct(actual)}}</strong> (IPS [${{fmtPct(lo)}} – ${{fmtPct(hi)}}])</span></div>
        <div class="band-track">
          <div class="band-range" style="left:${{lo * 100}}%; width:${{Math.max((hi - lo) * 100, 1)}}%"></div>
          <div class="band-dot" style="left:${{Math.min(actual * 100, 100)}}%"></div>
        </div>
      </div>`;
  }}).join("");

  const holdRows = Object.entries(acct.holdings).map(([sym, qty]) =>
    `<tr><td>${{sym}}</td><td>${{qty.toFixed(2)}}</td></tr>`
  ).join("");

  document.getElementById("inspectorBody").innerHTML = `
    <div style="margin-bottom:12px">
      <strong>${{acct.account_id}}</strong> — ${{acct.client_name}}<br>
      <span class="sub">NAV: ${{fmtMoney(acct.nav)}} | Start: ${{fmtMoney(acct.initial_capital)}} | Fees+Slippage: ${{fmtMoney(acct.fees + acct.slippage)}}</span>
    </div>
    ${{bandsHtml}}
    <h3 style="font-size:0.86rem; margin:14px 0 6px; color:var(--muted)">Current Position Quantities</h3>
    <table><thead><tr><th>Symbol</th><th>Shares</th></tr></thead><tbody>${{holdRows}}</tbody></table>`;
}}

function renderAudit() {{
  const f = document.getElementById("auditFilter").value;
  const rows = (DATA.audit_records || []).filter(r =>
    f === "ALL" || (f === "APPROVED" && r.approved) || (f === "REJECTED" && !r.approved)
  );
  document.querySelector("#auditTable tbody").innerHTML = rows.map(r => `
    <tr>
      <td>${{r.day}}</td>
      <td>${{r.account_id}}</td>
      <td><code>${{r.proposal_id}}</code></td>
      <td><span class="badge ${{r.approved ? 'badge-ok' : 'badge-bad'}}">${{r.approved ? 'APPROVED' : 'REJECTED'}}</span></td>
      <td>${{(r.projected_vol * 100).toFixed(2)}}%</td>
      <td>${{fmtMoney(r.worst_case_cash)}}</td>
      <td>${{r.violations.length ? r.violations.join("; ") : "All INV-01..09 satisfied"}}</td>
      <td><code>${{r.audit_hash}}</code></td>
    </tr>`).join("");
}}

async function runSimulation() {{
  if (!LIVE_API) return;
  const btn = document.getElementById("runBtn");
  btn.disabled = true;
  btn.textContent = "Running...";
  const seed = document.getElementById("seedInput").value || 42;
  const stress = document.getElementById("stressInput").checked ? "1" : "0";
  try {{
    const res = await fetch(`/api/run?seed=${{encodeURIComponent(seed)}}&stress=${{stress}}`);
    DATA = await res.json();
    selectedAccountId = null;
    renderAll();
  }} finally {{
    btn.disabled = false;
    btn.textContent = "Run Simulation";
  }}
}}

renderAll();
</script>
</body>
</html>"""


class _DashboardState:
    def __init__(self, initial_payload: Dict[str, Any]) -> None:
        self.lock = threading.Lock()
        self.payload = initial_payload


def make_handler(state: _DashboardState):
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/":
                with state.lock:
                    html = render_dashboard_html(state.payload, live_api=True)
                body = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/report":
                with state.lock:
                    body = json.dumps(state.payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/run":
                qs = parse_qs(parsed.query)
                seed = int(qs.get("seed", ["42"])[0])
                stress = qs.get("stress", ["0"])[0] == "1"
                report = SimulationOrchestrator(
                    num_accounts=50,
                    horizon_days=504,
                    market_seed=seed,
                    stress_mode=stress,
                    inject_corrupt_ticks=True,
                    enable_adversarial_probes=True,
                ).run()
                payload = serialize_report_for_ui(report)
                with state.lock:
                    state.payload = payload
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A003
            return

    return DashboardHandler


def serve_dashboard(host: str = "127.0.0.1", port: int = 8501, seed: int = 42, stress: bool = False) -> None:
    print(f"Running initial 50-account x 504-day simulation (seed={seed}, stress={stress})...")
    report = SimulationOrchestrator(
        num_accounts=50,
        horizon_days=504,
        market_seed=seed,
        stress_mode=stress,
        inject_corrupt_ticks=True,
        enable_adversarial_probes=True,
    ).run()
    state = _DashboardState(serialize_report_for_ui(report))
    server = ThreadingHTTPServer((host, port), make_handler(state))
    print(f"Yubi Wealth Control Tower UI is live at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
