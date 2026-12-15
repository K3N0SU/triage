
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from .db import RoutingDecision, Ticket, utcnow

GENESIS = "0" * 64


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical(row: RoutingDecision) -> bytes:
    body = {
        "ticket_id": row.ticket_id,
        "created_at": row.created_at.isoformat(timespec="microseconds"),
        "kind": row.kind,
        "actor": row.actor,
        "input_sha256": row.input_sha256,
        "decision": row.decision,
        "context": row.context,
        "prev_hash": row.prev_hash,
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")


def record_decision(
    session: Session, ticket: Ticket, kind: str, actor: str, context: dict[str, Any]
) -> RoutingDecision:
    last = session.scalars(select(RoutingDecision).order_by(RoutingDecision.id.desc()).limit(1)).first()
    row = RoutingDecision(
        ticket_id=ticket.id,
        created_at=utcnow(),
        kind=kind,
        actor=actor,
        input_sha256=sha256_text(ticket.text),
        decision={
            "team": ticket.team,
            "priority": ticket.priority,
            "category": ticket.category,
            "status": ticket.status,
            "assignee": ticket.assignee,
            "duplicate_of": ticket.duplicate_of_id,
        },
        context=json.loads(json.dumps(context, default=str)),
        prev_hash=last.hash if last else GENESIS,
    )
    row.hash = hashlib.sha256(_canonical(row)).hexdigest()
    session.add(row)
    session.flush()
    return row


@dataclass
class ChainReport:
    ok: bool
    checked: int
    first_bad_id: int | None = None
    reason: str | None = None


def verify_chain(session: Session) -> ChainReport:
    prev = GENESIS
    n = 0
    for row in session.scalars(select(RoutingDecision).order_by(RoutingDecision.id)):
        n += 1
        if row.prev_hash != prev:
            return ChainReport(False, n, row.id, "previous-hash link broken (a row was removed or reordered)")
        if hashlib.sha256(_canonical(row)).hexdigest() != row.hash:
            return ChainReport(False, n, row.id, "row content does not match its hash (edited)")
        prev = row.hash
    return ChainReport(True, n)
