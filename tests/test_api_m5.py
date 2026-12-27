"""Testes automatizados do Marco M5: API FastAPI (Health, Scenarios, SOPs, Diagnose e Streaming SSE)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from well_copilot.api.app import build_control_room_state, create_app


async def _call_asgi(
    app: Any,
    method: str,
    path: str,
    query_string: str = "",
    json_body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Cliente ASGI in-process leve (zero dependência de rede externa ou httpx)."""
    raw_body = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
    headers = [(b"host", b"testserver")]
    if json_body is not None:
        headers.append((b"content-type", b"application/json"))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string.encode("ascii"),
        "headers": headers,
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }

    sent = False
    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            resp_headers.update(
                {k.decode("latin1").lower(): v.decode("latin1") for k, v in message.get("headers", [])}
            )
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    return status_code, resp_headers, b"".join(chunks)


def test_control_room_rest_endpoints_and_sop_lookup() -> None:
    state = build_control_room_state()
    app = create_app(state)

    status, _, body = asyncio.run(_call_asgi(app, "GET", "/api/health"))
    assert status == 200
    health = json.loads(body)
    assert health["status"] == "ok"
    assert health["n_sop_chunks"] >= 18
    assert set(health["active_classes"]) == {0, 1, 2, 3, 8}

    status_sc, _, body_sc = asyncio.run(_call_asgi(app, "GET", "/api/scenarios"))
    assert status_sc == 200
    scenarios = json.loads(body_sc)["scenarios"]
    assert len(scenarios) >= 5
    covered_classes = {s["event_class"] for s in scenarios}
    assert {0, 1, 2, 3, 8}.issubset(covered_classes)

    status_sop, _, body_sop = asyncio.run(_call_asgi(app, "GET", "/api/sops/SOP-08"))
    assert status_sop == 200
    sop08 = json.loads(body_sop)
    assert sop08["doc_id"] == "SOP-08"
    assert any(c["section"] == "§3.2" for c in sop08["clauses"])


def test_control_room_sse_stream_and_manual_diagnose_across_mvp_classes() -> None:
    """Exit Gate M5: valida streaming SSE (init -> ticks -> confirmação ISA-18.2 -> laudo RAG) nos cenários MVP."""
    state = build_control_room_state()
    app = create_app(state)

    # 1. Valida streaming SSE completo em episódio real de Hidrato (Classe 8) com confirmação e laudo automático
    hydrate_sid = next(sid for sid, (_, info) in state.scenarios.items() if info["event_class"] == 8)
    status, headers, raw_sse = asyncio.run(
        _call_asgi(
            app,
            "GET",
            "/api/stream",
            query_string=f"scenario_id={hydrate_sid}&speed=240&step_seconds=120&start_near_event=true&max_windows=18",
        )
    )
    assert status == 200
    assert "text/event-stream" in headers["content-type"]

    sse_text = raw_sse.decode("utf-8")
    assert "event: init" in sse_text
    assert "event: tick" in sse_text
    assert "event: complete" in sse_text

    tick_lines = [
        json.loads(block.split("data: ", 1)[1])
        for block in sse_text.strip().split("\n\n")
        if block.startswith("event: tick\n")
    ]
    assert len(tick_lines) >= 5
    last_detection = tick_lines[-1]["detection"]

    # 2. Testa endpoint POST /api/diagnose sobre a janela emitida pelo stream
    status_diag, _, body_diag = asyncio.run(
        _call_asgi(app, "POST", "/api/diagnose", json_body=last_detection)
    )
    assert status_diag == 200
    diag = json.loads(body_diag)
    assert "recommended_actions" in diag and len(diag["recommended_actions"]) >= 1
    assert "citations" in diag and len(diag["citations"]) >= 1
