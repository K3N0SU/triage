
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import Agent, TeamCursor, Ticket

STRATEGIES = {"round_robin", "least_loaded"}
DEFAULT_SLA_MINUTES = {"P1": 60, "P2": 480, "P3": 2880}
OPEN_STATUSES = ("open", "review")


@dataclass
class TeamConfig:
    name: str
    members: list[str]
    strategy: str = "round_robin"
    capacity: int = 10
    webhook: str | None = None


@dataclass
class TeamsConfig:
    teams: dict[str, TeamConfig]
    sla_minutes: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_SLA_MINUTES))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TeamsConfig":
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TeamsConfig":
        teams: dict[str, TeamConfig] = {}
        for name, raw in (data.get("teams") or {}).items():
            raw = raw or {}
            strategy = raw.get("strategy", "round_robin")
            if strategy not in STRATEGIES:
                raise ValueError(f"team '{name}': unknown strategy '{strategy}'")
            teams[name] = TeamConfig(
                name=name,
                members=[str(m) for m in raw.get("members") or []],
                strategy=strategy,
                capacity=int(raw.get("capacity", 10)),
                webhook=raw.get("webhook"),
            )
        sla = {**DEFAULT_SLA_MINUTES, **{str(k): int(v) for k, v in (data.get("sla_minutes") or {}).items()}}
        return cls(teams=teams, sla_minutes=sla)

    def sla_due(self, created_at: datetime, priority: str | None) -> datetime:
        minutes = self.sla_minutes.get(priority or "P3", self.sla_minutes["P3"])
        return created_at + timedelta(minutes=minutes)


def sync_agents(session: Session, config: TeamsConfig) -> None:
    existing = {(a.team, a.name): a for a in session.scalars(select(Agent))}
    wanted = {(t.name, m): t for t in config.teams.values() for m in t.members}
    for key, team in wanted.items():
        agent = existing.get(key)
        if agent is None:
            session.add(Agent(team=key[0], name=key[1], capacity=team.capacity, active=True))
        else:
            agent.active = True
            agent.capacity = team.capacity
    for key, agent in existing.items():
        if key not in wanted:
            agent.active = False
    session.flush()


def open_load(session: Session, team: str) -> dict[str, int]:
    rows = session.execute(
        select(Ticket.assignee, func.count())
        .where(Ticket.team == team, Ticket.status.in_(OPEN_STATUSES), Ticket.assignee.is_not(None))
        .group_by(Ticket.assignee)
    ).all()
    return {name: int(n) for name, n in rows}


def choose_assignee(session: Session, config: TeamsConfig, team: str) -> str | None:
    tc = config.teams.get(team)
    agents = list(
        session.scalars(select(Agent).where(Agent.team == team, Agent.active.is_(True)).order_by(Agent.id))
    )
    if tc is None or not agents:
        return None
    load = open_load(session, team)
    available = [a for a in agents if load.get(a.name, 0) < a.capacity]
    if not available:
        return None

    cursor = session.get(TeamCursor, team)
    if cursor is None:
        cursor = TeamCursor(team=team, position=-1)
        session.add(cursor)
    n = len(agents)
    rotation = [agents[(cursor.position + 1 + i) % n] for i in range(n)]
    rotation = [a for a in rotation if a in available]

    if tc.strategy == "least_loaded":
        lowest = min(load.get(a.name, 0) for a in rotation)
        pick = next(a for a in rotation if load.get(a.name, 0) == lowest)
    else:
        pick = rotation[0]
    cursor.position = agents.index(pick)
    session.flush()
    return pick.name
