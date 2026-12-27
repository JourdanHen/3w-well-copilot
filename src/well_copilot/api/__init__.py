"""Camada 4 — API FastAPI (REST + SSE + WebSocket) para a Sala de Controle Offshore."""

from well_copilot.api.app import ControlRoomState, app, build_control_room_state, create_app

__all__ = ["ControlRoomState", "app", "build_control_room_state", "create_app"]
