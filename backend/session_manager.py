"""Per-user session isolation.

Each authenticated user (or anonymous tab) gets its own SessionContext:
  - ProjectManager   (their robots, objects, settings)
  - MuJoCoEngine     (their live simulation)
  - AIReasoningService (their chat history, their agent state)

The global singletons in app.py remain as the anonymous/default context so every
existing endpoint and test continues to work without change.

Enabling / disabling:
  Set ROBOFORGE_SESSIONS=1 in the environment to enable per-user contexts.
  Leave it unset (default) to use the global singleton, as before.

Sessions are garbage-collected after IDLE_TIMEOUT_S seconds of inactivity.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

logger = logging.getLogger("roboforge.sessions")

ENABLED = os.getenv("ROBOFORGE_SESSIONS", "").strip() in ("1", "true", "yes")
IDLE_TIMEOUT_S = int(os.getenv("ROBOFORGE_SESSION_IDLE_S", "7200"))   # 2 hours


@dataclass
class SessionContext:
    session_id: str
    user_id: Optional[str]
    pm: Any
    engine: Any
    ai: Any
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)
    ws_connections: set = field(default_factory=set)

    def touch(self) -> None:
        self.last_active = time.time()

    def stop(self) -> None:
        try:
            self.engine.pause()
        except Exception:  # noqa: BLE001
            pass

    def to_dict(self) -> Dict[str, Any]:
        return {"session_id": self.session_id, "user_id": self.user_id,
                "created_at": self.created_at, "last_active": self.last_active,
                "ws_clients": len(self.ws_connections)}


class SessionManager:
    def __init__(self) -> None:
        self._sessions: Dict[str, SessionContext] = {}
        self._lock = threading.Lock()
        if ENABLED:
            t = threading.Thread(target=self._gc_loop, daemon=True)
            t.start()

    # ---------------------------------------------------------------- create / get
    def create(self, session_id: str, user_id: Optional[str] = None) -> SessionContext:
        from backend.project_manager import ProjectManager
        from backend.simulation import MuJoCoEngine
        from backend.ai_reasoning_service import AIReasoningService
        pm = ProjectManager()
        engine = MuJoCoEngine(pm.get_current())
        engine.play()
        ai = AIReasoningService()
        ai.pm = pm
        ai.engine = engine
        ctx = SessionContext(session_id=session_id, user_id=user_id, pm=pm, engine=engine, ai=ai)
        with self._lock:
            if session_id in self._sessions:
                self._sessions[session_id].stop()
            self._sessions[session_id] = ctx
        logger.info("Session created: %s (user=%s)", session_id, user_id)
        return ctx

    def get(self, session_id: str) -> Optional[SessionContext]:
        with self._lock:
            ctx = self._sessions.get(session_id)
        if ctx:
            ctx.touch()
        return ctx

    def get_or_create(self, session_id: str, user_id: Optional[str] = None) -> SessionContext:
        ctx = self.get(session_id)
        if ctx is None:
            ctx = self.create(session_id, user_id)
        return ctx

    def destroy(self, session_id: str) -> bool:
        with self._lock:
            ctx = self._sessions.pop(session_id, None)
        if ctx:
            ctx.stop()
            logger.info("Session destroyed: %s", session_id)
            return True
        return False

    def all(self) -> list:
        with self._lock:
            return [c.to_dict() for c in self._sessions.values()]

    # ---------------------------------------------------------------- GC
    def _gc_loop(self) -> None:
        while True:
            time.sleep(300)
            now = time.time()
            with self._lock:
                stale = [sid for sid, c in self._sessions.items()
                         if now - c.last_active > IDLE_TIMEOUT_S and not c.ws_connections]
            for sid in stale:
                self.destroy(sid)
                logger.info("Session GC: removed idle session %s", sid)


manager = SessionManager()


def resolve(request_or_sid, default_engine, default_pm, default_ai=None):
    """Return (engine, pm, ai) for a request or session-id string.

    Falls back to the global singletons when sessions are disabled or when no
    session id can be found, so all existing code continues to work unchanged.
    """
    if not ENABLED:
        return default_engine, default_pm, default_ai

    # Accept a raw string or extract from a FastAPI Request
    if isinstance(request_or_sid, str):
        sid = request_or_sid
    else:
        req = request_or_sid
        sid = (req.query_params.get("session_id") or
               req.cookies.get("roboforge_session") or
               req.headers.get("X-Session-Id") or "")

    if not sid:
        return default_engine, default_pm, default_ai

    ctx = manager.get(sid)
    if ctx is None:
        return default_engine, default_pm, default_ai

    return ctx.engine, ctx.pm, ctx.ai or default_ai
