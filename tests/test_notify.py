import httpx
import pytest

from triage.db import Ticket, init_db, make_engine, make_session_factory
from triage.notify import Notifier, slack_payload


@pytest.fixture
def session(tmp_path):
    engine = make_engine(f"sqlite:///{(tmp_path / 'n.db').as_posix()}")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s


@pytest.fixture
def ticket(session):
    t = Ticket(source="api", subject="Export broken", body="b", team="Technical Support", priority="P1",
               category="Incident", assignee="Priya Raman", status="open",
               routing={"matched_rules": [{"name": "crash-with-trace"}]})
    session.add(t)
    session.flush()
    return t


def make(statuses, sleeps):
    calls = []

    def handler(req):
        calls.append(req)
        s = statuses.pop(0)
        if isinstance(s, Exception):
            raise s
        return httpx.Response(s)

    n = Notifier(client=httpx.Client(transport=httpx.MockTransport(handler)), max_attempts=4,
                 backoff_seconds=0.5, sleep=sleeps.append)
    return n, calls


def test_slack_payload_shape(ticket):
    p = slack_payload("ticket.routed", ticket, "https://triage.test")
    assert p["text"].startswith("New ticket routed: #")
    assert p["blocks"][0]["type"] == "section"
    assert "https://triage.test/tickets/" in p["blocks"][0]["text"]["text"]
    assert p["blocks"][-1]["elements"][0]["text"] == "Rules: crash-with-trace"
    assert p["ticket"]["team"] == "Technical Support"


def test_retries_5xx_with_exponential_backoff(session, ticket):
    sleeps = []
    n, calls = make([500, 503, 200], sleeps)
    d = n.deliver(session, n.enqueue(session, "http://h.test", "ticket.routed", ticket, {"text": "x"}))
    assert d.status == "delivered" and d.attempts == 3 and d.last_status_code == 200
    assert sleeps == [0.5, 1.0]
    assert len(calls) == 3 and calls[0].headers["content-type"] == "application/json"


def test_network_error_is_retried(session, ticket):
    n, calls = make([httpx.ConnectError("refused"), 200], [])
    assert n.deliver(session, n.enqueue(session, "http://h.test", "e", ticket, {})).status == "delivered"


def test_4xx_is_permanent(session, ticket):
    n, calls = make([404, 200], [])
    d = n.deliver(session, n.enqueue(session, "http://h.test", "e", ticket, {}))
    assert d.status == "failed" and d.attempts == 1 and "HTTP 404" in d.last_error


def test_429_is_retried_and_gives_up_after_max_attempts(session, ticket):
    sleeps = []
    n, calls = make([429, 429, 429, 429], sleeps)
    d = n.deliver(session, n.enqueue(session, "http://h.test", "e", ticket, {}))
    assert d.status == "failed" and d.attempts == 4 and len(sleeps) == 3
