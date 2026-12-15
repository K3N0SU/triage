
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from .db import Ticket, utcnow

PRIOR_HANDLING_MINUTES = {"P1": 20.0, "P2": 60.0, "P3": 180.0}
MIN_HISTORY = 5


@dataclass
class SlaRisk:
    ticket_id: int
    risk: float
    level: str
    minutes_left: float
    expected_wait_minutes: float
    ahead: int
    handling_minutes: float
    handling_source: str


def level_for(risk: float, breached: bool) -> str:
    if breached:
        return "breached"
    return "high" if risk >= 0.6 else "medium" if risk >= 0.3 else "low"


def handling_minutes(session: Session, team: str | None, priority: str | None) -> tuple[float, str]:
    since = utcnow() - timedelta(days=30)
    rows = session.execute(
        select(Ticket.created_at, Ticket.first_response_at).where(
            Ticket.team == team, Ticket.first_response_at.is_not(None), Ticket.created_at >= since)
    ).all()
    deltas = [(r - c).total_seconds() / 60 for c, r in rows if r and r >= c]
    if len(deltas) >= MIN_HISTORY:
        return max(1.0, statistics.median(deltas)), "history"
    return PRIOR_HANDLING_MINUTES.get(priority or "P3", 180.0), "prior"


def assess(session: Session) -> dict[int, SlaRisk]:
    now = utcnow()
    open_tickets = list(session.scalars(
        select(Ticket).where(Ticket.status.in_(("open", "review")), Ticket.first_response_at.is_(None),
                             Ticket.sla_due_at.is_not(None)).order_by(Ticket.sla_due_at)
    ))
    queues: dict[str, list[Ticket]] = {}
    for t in open_tickets:
        queues.setdefault(t.assignee or f"team:{t.team}", []).append(t)
    cache: dict[tuple, tuple[float, str]] = {}
    out: dict[int, SlaRisk] = {}
    for q in queues.values():
        for ahead, t in enumerate(q):
            key = (t.team, t.priority)
            if key not in cache:
                cache[key] = handling_minutes(session, t.team, t.priority)
            handle, source = cache[key]
            left = (t.sla_due_at - now).total_seconds() / 60
            expected = (ahead + 1) * handle
            breached = left <= 0 or t.sla_breached
            risk = 1.0 if breached else math.exp(-left / expected)
            out[t.id] = SlaRisk(t.id, round(risk, 3), level_for(risk, breached), round(left, 1), round(expected, 1),
                                ahead, round(handle, 1), source)
    return out
