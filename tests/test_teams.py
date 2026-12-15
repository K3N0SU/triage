import pytest
from sqlalchemy.orm import Session

from triage.db import Ticket, init_db, make_engine, make_session_factory
from triage.routing.teams import TeamsConfig, choose_assignee, sync_agents


@pytest.fixture
def session(tmp_path):
    engine = make_engine(f"sqlite:///{(tmp_path / 't.db').as_posix()}")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s


def config(strategy="round_robin", capacity=10):
    return TeamsConfig.from_dict({"teams": {"Ops": {"strategy": strategy, "capacity": capacity, "members": ["A", "B", "C"]}}})


def add_ticket(session: Session, assignee: str, status="open"):
    session.add(Ticket(source="api", subject="s", body="b", team="Ops", assignee=assignee, status=status))
    session.flush()


def test_round_robin_cycles(session):
    cfg = config()
    sync_agents(session, cfg)
    picks = [choose_assignee(session, cfg, "Ops") for _ in range(7)]
    assert picks == ["A", "B", "C", "A", "B", "C", "A"]


def test_least_loaded_prefers_fewest_open(session):
    cfg = config("least_loaded")
    sync_agents(session, cfg)
    for _ in range(3):
        add_ticket(session, "A")
    add_ticket(session, "B")
    add_ticket(session, "C", status="resolved")
    assert choose_assignee(session, cfg, "Ops") == "C"
    add_ticket(session, "C")
    assert choose_assignee(session, cfg, "Ops") == "B"


def test_capacity_skips_full_members_and_returns_none_when_all_full(session):
    cfg = config(capacity=1)
    sync_agents(session, cfg)
    add_ticket(session, "A")
    assert choose_assignee(session, cfg, "Ops") == "B"
    add_ticket(session, "B")
    add_ticket(session, "C")
    assert choose_assignee(session, cfg, "Ops") is None


def test_unknown_team_and_removed_members(session):
    cfg = config()
    sync_agents(session, cfg)
    assert choose_assignee(session, cfg, "Nobody") is None
    smaller = TeamsConfig.from_dict({"teams": {"Ops": {"members": ["C"]}}})
    sync_agents(session, smaller)
    assert {choose_assignee(session, smaller, "Ops") for _ in range(3)} == {"C"}


def test_sla_due_and_bad_strategy():
    from datetime import datetime

    cfg = TeamsConfig.from_dict({"sla_minutes": {"P1": 30}, "teams": {}})
    t0 = datetime(2026, 1, 1, 12, 0)
    assert cfg.sla_due(t0, "P1") == datetime(2026, 1, 1, 12, 30)
    assert cfg.sla_due(t0, "P3") == datetime(2026, 1, 3, 12, 0)
    with pytest.raises(ValueError):
        TeamsConfig.from_dict({"teams": {"X": {"strategy": "random"}}})
