
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from .db import Ticket, TrainingExample, utcnow

JS_ALERT = 0.2
PSI_ALERT = 0.25
MIN_TICKETS = 20
EPS = 1e-4


def _normalise(d: dict[str, float], keys: list[str]) -> list[float]:
    vals = [max(d.get(k, 0.0), 0.0) + EPS for k in keys]
    s = sum(vals)
    return [v / s for v in vals]


def js_distance(p: dict[str, float], q: dict[str, float]) -> float:
    keys = sorted(set(p) | set(q))
    a, b = _normalise(p, keys), _normalise(q, keys)
    m = [(x + y) / 2 for x, y in zip(a, b)]
    kl = lambda u, v: sum(x * math.log2(x / y) for x, y in zip(u, v))
    return math.sqrt(max(0.0, (kl(a, m) + kl(b, m)) / 2))


def psi(expected: dict[str, float], actual: dict[str, float]) -> float:
    keys = sorted(set(expected) | set(actual))
    e, a = _normalise(expected, keys), _normalise(actual, keys)
    return sum((y - x) * math.log(y / x) for x, y in zip(e, a))


@dataclass
class HeadDrift:
    head: str
    n: int
    js: float
    psi: float
    reference: dict[str, float]
    current: dict[str, float]
    alert: bool
    biggest_shifts: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class DriftReport:
    window_days: int
    n: int
    enough_data: bool
    heads: dict[str, HeadDrift]
    mean_confidence: float | None
    reference_confidence: float | None
    review_rate: float | None
    override_rate: float | None
    language_mix: dict[str, int]

    @property
    def alert(self) -> bool:
        return self.enough_data and any(h.alert for h in self.heads.values())


def drift_report(session: Session, metadata: dict[str, Any], window_days: int = 7) -> DriftReport:
    since = utcnow() - timedelta(days=window_days)
    tickets = list(session.scalars(select(Ticket).where(Ticket.created_at >= since)))
    reference = metadata.get("label_distribution", {})
    heads: dict[str, HeadDrift] = {}
    for head, ref in reference.items():
        counts: dict[str, int] = {}
        for t in tickets:
            label = ((t.predicted or {}).get(head) or {}).get("label")
            if label:
                counts[label] = counts.get(label, 0) + 1
        n = sum(counts.values())
        cur = {k: v / n for k, v in counts.items()} if n else {}
        js = js_distance(ref, cur) if n else 0.0
        p = psi(ref, cur) if n else 0.0
        shifts = sorted(((k, cur.get(k, 0.0) - ref.get(k, 0.0)) for k in set(ref) | set(cur)), key=lambda kv: -abs(kv[1]))
        heads[head] = HeadDrift(head, n, round(js, 4), round(p, 4), ref, cur,
                                alert=n >= MIN_TICKETS and (js >= JS_ALERT or p >= PSI_ALERT), biggest_shifts=shifts[:3])
    confs = [((t.predicted or {}).get("team") or {}).get("confidence") for t in tickets]
    confs = [c for c in confs if c is not None]
    overrides = session.scalars(select(TrainingExample).where(TrainingExample.created_at >= since)).all()
    lang: dict[str, int] = {}
    for t in tickets:
        lang[t.language or "unknown"] = lang.get(t.language or "unknown", 0) + 1
    n = len(tickets)
    return DriftReport(
        window_days=window_days,
        n=n,
        enough_data=n >= MIN_TICKETS,
        heads=heads,
        mean_confidence=sum(confs) / len(confs) if confs else None,
        reference_confidence=(metadata.get("test_mean_confidence") or {}).get("team"),
        review_rate=sum(1 for t in tickets if t.routing and t.routing.get("review")) / n if n else None,
        override_rate=len(overrides) / n if n else None,
        language_mix=dict(sorted(lang.items(), key=lambda kv: -kv[1])),
    )


def informativeness(predicted: dict[str, Any]) -> float:
    team = (predicted or {}).get("team") or {}
    if "margin" in team:
        return round(1.0 - float(team["margin"]), 4)
    probs = sorted((team.get("probabilities") or {}).values(), reverse=True)
    if len(probs) < 2:
        return 0.0
    return round(1.0 - (probs[0] - probs[1]), 4)


def label_queue(session: Session, limit: int = 25) -> list[tuple[Ticket, float]]:
    rows = session.scalars(
        select(Ticket).where(Ticket.status.in_(("open", "review")), Ticket.overridden.is_(False),
                             Ticket.duplicate_of_id.is_(None))
    ).all()
    scored = [(t, informativeness(t.predicted)) for t in rows]
    scored.sort(key=lambda ts: (-ts[1], ts[0].id))
    return scored[:limit]
