import json
from datetime import timedelta

from sqlalchemy import select

from triage.db import Ticket, TrainingExample, WebhookDelivery, utcnow
from triage.parsing.github import compute_signature


def post_ticket(client, subject, body="", **kw):
    r = client.post("/api/tickets", json={"subject": subject, "body": body, **kw})
    assert r.status_code == 201, r.text
    return r.json()


def test_health(client):
    assert client.get("/api/health").json() == {"ok": True, "model_version": "test", "llm": None}


def test_create_ticket_routes_assigns_and_notifies(client, hook):
    out = post_ticket(client, "Server crash after update", "the application crashes with error 500, system down",
                      requester="ana@example.org")
    assert out["created"] and out["team"] == "Technical Support"
    t = client.get(f"/api/tickets/{out['ticket_id']}").json()
    assert t["status"] == "open" and t["assignee"] in {"Priya Raman", "Tom Okafor", "Lena Fischer", "Marco Bianchi"}
    assert t["predicted"]["team"]["top_features"], "explanation features stored"
    assert t["sla_due_at"] is not None
    assert [e["kind"] for e in t["events"]][:2] == ["created", "routed"]
    assert len(hook.requests) == 1
    body = json.loads(hook.requests[0].content)
    assert body["event"] == "ticket.routed" and body["ticket"]["id"] == t["id"]


def test_validation_errors(client):
    assert client.post("/api/tickets", json={"subject": ""}).status_code == 422
    assert client.get("/api/tickets/999").status_code == 404


def test_security_ticket_goes_to_security_p1(client):
    out = post_ticket(client, "Stored XSS vulnerability", "script tag in project description executes")
    assert (out["team"], out["priority"], out["status"]) == ("Security", "P1", "open")
    t = client.get(f"/api/tickets/{out['ticket_id']}").json()
    assert t["routing"]["matched_rules"][0]["name"] == "security-report"
    assert t["assignee"] in {"Ivy Chen", "Felix Braun"}


def test_low_confidence_review_then_human_confirm_creates_training_example(client, service, hook):
    out = post_ticket(client, "Zebra purple banana", "quantum lighthouse marmalade")
    assert out["status"] == "review" and out["assignee"] is None
    assert json.loads(hook.requests[-1].content)["event"] == "ticket.review"
    queued = client.get("/api/tickets", params={"status": "review"}).json()
    assert [q["id"] for q in queued] == [out["ticket_id"]]

    r = client.post(f"/api/tickets/{out['ticket_id']}/override",
                    json={"team": "IT Support", "priority": "P2", "category": "Problem", "actor": "grace", "note": "VPN"})
    assert r.status_code == 200, r.text
    t = r.json()
    assert (t["status"], t["team"], t["overridden"]) == ("open", "IT Support", True)
    assert t["assignee"] in {"Ben Carter", "Mei Tanaka"}
    fb = client.get("/api/feedback").json()
    assert len(fb) == 1 and fb[0]["team"] == "IT Support" and "team" in fb[0]["corrected_fields"]
    assert "quantum lighthouse" in fb[0]["text"]
    assert json.loads(hook.requests[-1].content)["event"] == "ticket.overridden"


def test_override_rejects_unknown_team(client):
    out = post_ticket(client, "Server crash", "error 500 crash")
    r = client.post(f"/api/tickets/{out['ticket_id']}/override", json={"team": "Marketing"})
    assert r.status_code == 422


def test_dry_run_classify_stores_nothing(client):
    r = client.post("/api/classify", json={"subject": "Invoice question", "body": "please send a corrected invoice"})
    data = r.json()
    assert data["team"] == "Billing and Payments"
    assert set(data["predicted"]) == {"category", "priority", "team"}
    assert client.get("/api/tickets").json() == []


def test_near_duplicate_linked_and_follows_original_assignee(client):
    a = post_ticket(client, "Server crash after update", "the application crashes with error 500 after the update today")
    b = post_ticket(client, "Server crash after update", "The application crashes with error 500 after the update today!")
    assert b["duplicate_of_id"] == a["ticket_id"]
    ta = client.get(f"/api/tickets/{a['ticket_id']}").json()
    tb = client.get(f"/api/tickets/{b['ticket_id']}").json()
    assert tb["assignee"] == ta["assignee"]
    assert tb["routing"]["duplicate"]["of"] == a["ticket_id"]
    c = post_ticket(client, "Invoice copy", "please send a corrected invoice for my subscription")
    assert c["duplicate_of_id"] is None


def test_confirming_original_releases_duplicates_from_review(client):
    a = post_ticket(client, "Zebra purple banana", "quantum lighthouse marmalade orbit")
    b = post_ticket(client, "Zebra purple banana", "quantum lighthouse marmalade orbit!!")
    assert a["status"] == b["status"] == "review" and b["duplicate_of_id"] == a["ticket_id"]
    client.post(f"/api/tickets/{a['ticket_id']}/override", json={"team": "IT Support", "priority": "P2", "category": "Problem"})
    tb = client.get(f"/api/tickets/{b['ticket_id']}").json()
    assert (tb["status"], tb["team"]) == ("open", "IT Support")


EMAIL = b"""From: Jane Doe <jane@example.org>
To: support@acme.test
Subject: Invoice question
Message-ID: <m1@example.org>
Content-Type: multipart/alternative; boundary="b"

--b
Content-Type: text/plain; charset=utf-8

Please send a corrected invoice for my subscription, the credit card receipt is wrong.

Best regards,
Jane Doe
Finance Lead

--b
Content-Type: text/html; charset=utf-8

<p>html</p>
--b--
"""

REPLY = b"""From: Jane Doe <jane@example.org>
Subject: Re: Invoice question
Message-ID: <m2@example.org>
In-Reply-To: <m1@example.org>
References: <m1@example.org>

Any update?

On Mon, 1 Dec 2026 at 10:00, Support <support@acme.test> wrote:
> We are looking into it.
"""


def test_inbound_email_and_reply_threading(client):
    r = client.post("/api/inbound/email", content=EMAIL, headers={"content-type": "message/rfc822"})
    assert r.status_code == 201, r.text
    out = r.json()
    assert out["created"] and out["team"] == "Billing and Payments"
    t = client.get(f"/api/tickets/{out['ticket_id']}").json()
    assert t["source"] == "email" and t["requester"] == "jane@example.org"
    assert "Best regards" not in t["body"] and "Finance Lead" not in t["body"]

    r2 = client.post("/api/inbound/email", content=REPLY).json()
    assert r2 == {**r2, "ticket_id": out["ticket_id"], "created": False}
    events = client.get(f"/api/tickets/{out['ticket_id']}").json()["events"]
    reply = [e for e in events if e["kind"] == "reply"]
    assert len(reply) == 1 and reply[0]["detail"]["body"] == "Any update?"
    assert len(client.get("/api/tickets").json()) == 1


def test_inbound_email_rejects_empty(client):
    assert client.post("/api/inbound/email", content=b"   ").status_code == 400
    assert client.post("/api/inbound/email", content=b"From: a@b.test\n\n").status_code == 422


def gh(client, payload, event="issues", secret="s3cret", sig=None):
    body = json.dumps(payload).encode()
    headers = {"X-GitHub-Event": event, "X-Hub-Signature-256": sig or compute_signature(secret, body),
               "content-type": "application/json"}
    return client.post("/api/inbound/github", content=body, headers=headers)


ISSUE = {
    "action": "opened",
    "issue": {"number": 12, "title": "App crash on startup", "user": {"login": "octo"},
              "body": "Server crash with error 500 after update\n\nTraceback (most recent call last):\n  File \"a.py\", line 1, in <module>\nValueError: boom",
              "labels": [{"name": "bug"}], "html_url": "https://github.com/o/r/issues/12"},
    "repository": {"full_name": "o/r"},
}


def test_github_webhook_signature_required(client):
    assert gh(client, ISSUE, sig="sha256=" + "0" * 64).status_code == 401
    assert gh(client, ISSUE, secret="wrong").status_code == 401
    body = json.dumps(ISSUE).encode()
    assert client.post("/api/inbound/github", content=body, headers={"X-GitHub-Event": "issues"}).status_code == 401


def test_github_webhook_creates_ticket_once(client):
    r = gh(client, ISSUE)
    assert r.status_code == 201, r.text
    tid = r.json()["ticket_id"]
    t = client.get(f"/api/tickets/{tid}").json()
    assert t["source"] == "github" and t["external_id"] == "o/r#12"
    assert t["extracted"]["labels"] == ["bug"] and t["extracted"]["stack_traces"]
    assert t["team"] == "Technical Support"
    again = gh(client, ISSUE)
    assert again.status_code == 200 and again.json() == {"ok": True, "ticket_id": tid, "created": False}


def test_github_ping_and_ignored_events(client):
    assert gh(client, {"zen": "hi"}, event="ping").json()["pong"] is True
    r = gh(client, {**ISSUE, "action": "labeled"})
    assert r.status_code == 202 and r.json()["ignored"] == "issues:labeled"
    assert gh(client, {"action": "created"}, event="issue_comment").status_code == 202


def test_github_webhook_disabled_without_secret(client, app):
    app.state.settings.github_secret = None
    assert gh(client, ISSUE).status_code == 503


def test_sla_sweep_marks_breaches_once(client, service, hook):
    out = post_ticket(client, "Server crash", "error 500 crash system down")
    with service.session_factory() as s:
        t = s.get(Ticket, out["ticket_id"])
        t.sla_due_at = utcnow() - timedelta(minutes=5)
        s.commit()
    assert client.post("/api/sla/sweep").json() == {"breached": [out["ticket_id"]]}
    assert client.post("/api/sla/sweep").json() == {"breached": []}
    assert json.loads(hook.requests[-1].content)["event"] == "sla.breached"
    assert client.get("/api/queues").json()[0]["breached"] >= 1


def test_responded_ticket_never_breaches(client, service):
    out = post_ticket(client, "Server crash", "error 500 crash system down")
    client.patch(f"/api/tickets/{out['ticket_id']}", json={"responded": True})
    with service.session_factory() as s:
        s.get(Ticket, out["ticket_id"]).sla_due_at = utcnow() - timedelta(minutes=5)
        s.commit()
    assert client.post("/api/sla/sweep").json() == {"breached": []}


def test_status_changes_and_filters(client):
    a = post_ticket(client, "Server crash", "error 500 crash")
    client.patch(f"/api/tickets/{a['ticket_id']}", json={"status": "resolved"})
    assert client.get("/api/tickets", params={"status": "resolved"}).json()[0]["id"] == a["ticket_id"]
    assert client.patch(f"/api/tickets/{a['ticket_id']}", json={"status": "bogus"}).status_code == 422


def test_failed_webhook_is_recorded(client, service, hook):
    hook.script = [500, 500, 500]
    post_ticket(client, "Server crash", "error 500 crash")
    with service.session_factory() as s:
        d = s.scalars(select(WebhookDelivery)).one()
        assert (d.status, d.attempts) == ("failed", 3)


def test_dashboard_pages_render(client):
    a = post_ticket(client, "Server crash after update", "error 500 crash. Steps to reproduce:\n1. open\n2. click")
    post_ticket(client, "Zebra purple banana", "quantum lighthouse marmalade")
    for path in ["/", "/queues/review", "/queues/all", "/queues/all?show=all", "/queues/technical-support",
                 f"/tickets/{a['ticket_id']}"]:
        r = client.get(path)
        assert r.status_code == 200, path
    assert client.get("/queues/marketing").status_code == 404
    page = client.get(f"/tickets/{a['ticket_id']}").text
    assert "Why it was routed here" in page and "Server crash after update" in page


def test_dashboard_override_form(client, service):
    a = post_ticket(client, "Zebra purple banana", "quantum lighthouse marmalade")
    r = client.post(f"/tickets/{a['ticket_id']}/override", data={"team": "Human Resources", "priority": "P3",
                    "category": "Request", "note": "leave policy"}, follow_redirects=False)
    assert r.status_code == 303
    with service.session_factory() as s:
        assert s.get(Ticket, a["ticket_id"]).team == "Human Resources"
        assert s.scalars(select(TrainingExample)).one().team == "Human Resources"
    bad = client.post(f"/tickets/{a['ticket_id']}/override", data={"team": "X", "priority": "P3", "category": "Request"})
    assert bad.status_code == 422
