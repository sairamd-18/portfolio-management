"""Tests for the interactive web dashboard HTML generator and HTTP handler."""

from __future__ import annotations

import io
import json
from typing import Tuple

from src.engine.orchestrator import SimulationOrchestrator
from src.ui.dashboard import (
    _DashboardState,
    make_handler,
    render_dashboard_html,
    serialize_report_for_ui,
)


def _invoke_handler(handler_cls, path: str) -> Tuple[int, str]:
    raw_req = f"GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode("ascii")
    rfile = io.BytesIO(raw_req)
    wfile = io.BytesIO()

    class _FakeSocket:
        def makefile(self, mode: str, *args, **kwargs):
            return rfile if "r" in mode else wfile

        def sendall(self, data: bytes) -> None:
            wfile.write(data)

    handler_cls(_FakeSocket(), ("127.0.0.1", 12345), None)
    response_text = wfile.getvalue().decode("utf-8")
    head, _, body = response_text.partition("\r\n\r\n")
    status_code = int(head.splitlines()[0].split()[1])
    return status_code, body


def test_dashboard_html_and_handler_routes() -> None:
    report = SimulationOrchestrator(
        num_accounts=5, horizon_days=30, market_seed=42, enable_adversarial_probes=True
    ).run()
    payload = serialize_report_for_ui(report)
    html_live = render_dashboard_html(payload, live_api=True)
    html_static = render_dashboard_html(payload, live_api=False)
    assert "Yubi Wealth" in html_live
    assert "CL-001" in html_live
    assert "twrCanvas" in html_static

    state = _DashboardState(payload)
    handler_cls = make_handler(state)

    status_root, body_root = _invoke_handler(handler_cls, "/")
    assert status_root == 200
    assert "twrCanvas" in body_root

    status_api, body_api = _invoke_handler(handler_cls, "/api/report")
    assert status_api == 200
    data = json.loads(body_api)
    assert data["num_accounts"] == 5
    assert data["invariants"]["compliance_breaches_executed"] == 0

    status_404, _ = _invoke_handler(handler_cls, "/nonexistent")
    assert status_404 == 404
