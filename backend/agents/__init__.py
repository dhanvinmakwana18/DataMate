from typing import Any

from .base_agent import DataMateAgent, BaseAgent, Tool, ExecutionLog

_CASTLE_EXPORTS = {
    "CANONICAL_ROOM_ORDER",
    "ROOM_ALIASES",
    "ROOM_DEPENDENCIES",
    "CASTLE_AGENTS_BY_ROOM",
    "normalize_room_name",
    "DataMateCastle",
    "CastleOrchestrator",
    "Castle",
    "MultiCastleOrchestrator",
}

__all__ = [
    "DataMateAgent",
    "BaseAgent",
    "Tool",
    "ExecutionLog",
    "CANONICAL_ROOM_ORDER",
    "ROOM_ALIASES",
    "ROOM_DEPENDENCIES",
    "CASTLE_AGENTS_BY_ROOM",
    "normalize_room_name",
    "DataMateCastle",
    "CastleOrchestrator",
    "Castle",
    "MultiCastleOrchestrator",
]


def __getattr__(name: str) -> Any:
    if name in _CASTLE_EXPORTS:
        from . import castle_orchestrator

        return getattr(castle_orchestrator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
