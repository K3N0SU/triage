
from datetime import timedelta

import numpy as np
import pytest
from sqlalchemy import select, text

from triage.audit import verify_chain
from triage.classify.calibration import ConfidenceCalibrator, apply_temperature, expected_calibration_error
from triage.db import RoutingDecision, Ticket, utcnow
from triage.dedup import cluster, find_duplicates
from triage.monitoring import drift_report, informativeness, js_distance, psi
from triage.parsing.language import detect_language
from triage.sla_risk import assess, level_for


def test_temperature_and_isotonic_fix_overconfidence():
    rng = np.random.default_rng(0)
    n, k = 4000, 4
    y = rng.integers(0, k, n)
    pred = np.where(rng.random(n) < 0.55, y, (y + rng.integers(1, k, n)) % k)
    proba = np.full((n, k), 0.05 / (k - 1))
    proba[np.arange(n), pred] = 0.95
    cal = ConfidenceCalibrator.fit(proba[:2000], y[:2000])
    assert cal.temperature > 1.5
    scaled, conf = cal.transform(proba[2000:])
    correct = (scaled.argmax(1) == y[2000:]).astype(float)
    assert expected_calibration_error(proba[2000:].max(1), correct) > 0.3
    assert expected_calibration_error(conf, correct) < 0.05
    assert np.allclose(scaled.sum(1), 1)


def test_apply_temperature_identity():
    p = np.array([[0.7, 0.2, 0.1]])
    assert np.allclose(apply_temperature(p, 1.0), p)


@pytest.mark.parametrize("text,lang", [
    ("I cannot log in to my account and the reset link does not work", "en"),
    ("Ich kann mich nicht anmelden und der Link zum Zurücksetzen funktioniert nicht", "de"),
    ("Je ne peux pas me connecter et le lien ne fonctionne pas, merci", "fr"),
    ("No puedo iniciar sesión y el enlace no funciona, gracias", "es"),
])
def test_detect_language(text, lang):
    assert detect_language(text)[0] == lang


def test_detect_language_short_text():
    assert detect_language("ok")[0] == "unknown"


def test_language_stored_on_ticket(client):
    r = client.post("/api/tickets", json={"subject": "Rechnung", "body": "Bitte schicken Sie mir die Rechnung für den Monat, ich kann sie nicht finden"}).json()
    t = client.get(f"/api/tickets/{r['ticket_id']}").json()
    assert t["extracted"]["language"]["code"] == "de"


def test_every_decision_is_audited_and_chain_verifies(client):
    a = client.post("/api/tickets", json={"subject": "Server crash", "body": "error 500 crash system down"}).json()
    client.post(f"/api/tickets/{a['ticket_id']}/override", json={"team": "IT Support", "actor": "grace"})
    trail = client.get(f"/api/tickets/{a['ticket_id']}/audit").json()
    assert [d["kind"] for d in trail] == ["auto", "override"]
    assert trail[0]["decision"]["team"] == "Technical Support"
    assert trail[1]["decision"]["team"] == "IT Support" and trail[1]["actor"] == "grace"
    assert trail[1]["prev_hash"] == trail[0]["hash"]
    assert trail[0]["context"]["model_version"] == "test" and len(trail[0]["context"]["rules_sha256"]) == 64
    assert "team" in trail[1]["context"]["changed"]
    assert client.get("/api/audit/verify").json() == {"ok": True, "checked": 2, "first_bad_id": None, "reason": None}


def test_audit_detects_edit_and_deletion(client, service):
    for i in range(3):
        client.post("/api/tickets", json={"subject": f"Server crash {i}", "body": f"error 500 crash number {i} unique{i}"})
    with service.session_factory() as s:
        s.execute(text("UPDATE routing_decisions SET decision = json_set(decision, '$.team', 'Security') WHERE id = 2"))
        s.commit()
        rep = verify_chain(s)
        assert not rep.ok and rep.first_bad_id == 2 and "edited" in rep.reason
    with service.session_factory() as s:
        s.execute(text("DELETE FROM routing_decisions WHERE id = 2"))
        s.commit()
        rep = verify_chain(s)
        assert not rep.ok and rep.first_bad_id == 3 and "removed" in rep.reason


def test_duplicate_following_original_is_audited(client):
    a = client.post("/api/tickets", json={"subject": "Zebra purple banana", "body": "quantum lighthouse marmalade orbit"}).json()
    b = client.post("/api/tickets", json={"subject": "Zebra purple banana", "body": "quantum lighthouse marmalade orbit!"}).json()
    client.post(f"/api/tickets/{a['ticket_id']}/override", json={"team": "IT Support"})
    kinds = [d["kind"] for d in client.get(f"/api/tickets/{b['ticket_id']}/audit").json()]
    assert kinds == ["auto", "follow-original"]


def test_websocket_receives_events_after_commit(client):
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "hello"
        r = client.post("/api/tickets", json={"subject": "Server crash", "body": "error 500 crash system down"}).json()
        ev = ws.receive_json()
        assert ev["type"] == "ticket.created" and ev["ticket"]["id"] == r["ticket_id"]
        assert ev["ticket"]["team"] == "Technical Support"
        client.patch(f"/api/tickets/{r['ticket_id']}", json={"status": "resolved"})
        ev = ws.receive_json()
        assert (ev["type"], ev["change"], ev["ticket"]["status"]) == ("ticket.updated", "status", "resolved")


def test_failed_request_publishes_nothing(client, service):
    before = service.broadcaster.published
    assert client.post(f"/api/tickets/9999/override", json={"team": "IT Support"}).status_code == 404
    assert client.post("/api/tickets", json={"subject": ""}).status_code == 422
    assert service.broadcaster.published == before


def test_js_and_psi():
    p = {"a": 0.5, "b": 0.5}
    assert js_distance(p, p) == pytest.approx(0, abs=1e-6) and psi(p, p) == pytest.approx(0, abs=1e-6)
    assert js_distance(p, {"a": 1.0}) > 0.4
    assert psi(p, {"a": 0.9, "b": 0.1}) > 0.25


def test_drift_report_flags_shift(service):
    meta = {"label_distribution": {"team": {"Technical Support": 0.5, "Billing and Payments": 0.5}},
            "test_mean_confidence": {"team": 0.6}}
    with service.session_factory() as s:
        for i in range(30):
            s.add(Ticket(source="api", subject=f"s{i}", body="b", status="open", language="en",
                         predicted={"team": {"label": "Technical Support", "confidence": 0.3}}))
        s.flush()
        rep = drift_report(s, meta)
        assert rep.enough_data and rep.alert
        h = rep.heads["team"]
        assert h.n == 30 and h.js > 0.4 and h.biggest_shifts[0][0] in {"Technical Support", "Billing and Payments"}
        assert rep.mean_confidence == pytest.approx(0.3) and rep.reference_confidence == 0.6
        assert rep.language_mix == {"en": 30}


def test_drift_needs_minimum_data(service):
    with service.session_factory() as s:
        s.add(Ticket(source="api", subject="s", body="b", predicted={"team": {"label": "X"}}))
        s.flush()
        rep = drift_report(s, {"label_distribution": {"team": {"Y": 1.0}}})
        assert not rep.enough_data and not rep.alert


def test_drift_endpoint(client):
    client.post("/api/tickets", json={"subject": "Server crash", "body": "error 500 crash"})
    d = client.get("/api/insights/drift").json()
    assert d["n"] == 1 and d["alert"] is False


def test_informativeness_prefers_small_margin():
    assert informativeness({"team": {"margin": 0.05}}) > informativeness({"team": {"margin": 0.6}})
    assert informativeness({"team": {"probabilities": {"a": 0.5, "b": 0.4, "c": 0.1}}}) == pytest.approx(0.9)
    assert informativeness({}) == 0.0


def test_active_learning_queue_orders_and_excludes_confirmed(client):
    sure = client.post("/api/tickets", json={"subject": "Invoice", "body": "please send a corrected invoice for my subscription payment"}).json()
    unsure = client.post("/api/tickets", json={"subject": "Zebra purple banana", "body": "quantum lighthouse marmalade"}).json()
    q = client.get("/api/active-learning").json()
    ids = [x["ticket_id"] for x in q]
    assert ids.index(unsure["ticket_id"]) < ids.index(sure["ticket_id"])
    client.post(f"/api/tickets/{unsure['ticket_id']}/override", json={"team": "IT Support"})
    assert unsure["ticket_id"] not in [x["ticket_id"] for x in client.get("/api/active-learning").json()]


def test_sla_risk_levels_and_queue_position(service):
    now = utcnow()
    with service.session_factory() as s:
        def add(minutes_left, assignee="A", priority="P2"):
            t = Ticket(source="api", subject="s", body="b", status="open", team="IT Support", priority=priority,
                       assignee=assignee, sla_due_at=now + timedelta(minutes=minutes_left))
            s.add(t)
            s.flush()
            return t
        late = add(-5)
        soon = add(30)
        later = add(600)
        other = add(600, assignee="B")
        risks = assess(s)
        assert risks[late.id].level == "breached" and risks[late.id].risk == 1.0
        assert risks[soon.id].ahead == 1 and risks[later.id].ahead == 2
        assert risks[other.id].ahead == 0
        assert risks[soon.id].risk > risks[later.id].risk
        assert risks[later.id].risk > risks[other.id].risk
        assert risks[soon.id].handling_source == "prior"


def test_sla_risk_uses_history_when_available(service):
    now = utcnow()
    with service.session_factory() as s:
        for _ in range(5):
            s.add(Ticket(source="api", subject="s", body="b", status="resolved", team="IT Support", priority="P2",
                         created_at=now - timedelta(hours=2), first_response_at=now - timedelta(hours=1, minutes=50)))
        t = Ticket(source="api", subject="s", body="b", status="open", team="IT Support", priority="P2",
                   sla_due_at=now + timedelta(minutes=100))
        s.add(t)
        s.flush()
        r = assess(s)[t.id]
        assert r.handling_source == "history" and r.handling_minutes == pytest.approx(10, abs=0.5)
        assert r.level == "low"


def test_level_for():
    assert [level_for(x, False) for x in (0.1, 0.4, 0.7)] == ["low", "medium", "high"]
    assert level_for(0.0, True) == "breached"


def test_semantic_match_catches_what_lexical_misses():
    cands = [(1, "Das Dashboard ist für alle Benutzer nicht erreichbar"), (2, "Invoice copy please")]
    q = np.array([1.0, 0.0], dtype=np.float32)
    mat = np.array([[0.95, np.sqrt(1 - 0.95 ** 2)], [0.1, 0.99]], dtype=np.float32)
    m = find_duplicates("The dashboard is down for all users", cands, embeddings=(q, mat), semantic_threshold=0.7)
    assert [(x.ticket_id, x.method) for x in m] == [(1, "semantic")]
    assert find_duplicates("The dashboard is down for all users", cands) == []


def test_cluster_groups_transitively():
    texts = ["vpn drops every ten minutes on my laptop", "VPN drops every ten minutes on my laptop!",
             "the vpn drops every ten minutes on my laptop today", "printer out of toner"]
    assert cluster(texts) == [[0, 1, 2]]
    emb = np.eye(4, dtype=np.float32)
    emb[3] = emb[0]
    assert cluster(texts, emb) == [[0, 1, 2, 3]]
    assert cluster(["one"]) == []


def test_clusters_endpoint_and_pages(client):
    for body in ["vpn drops every ten minutes on my laptop", "VPN drops every ten minutes on my laptop!"]:
        client.post("/api/tickets", json={"subject": "VPN", "body": body})
    cl = client.get("/api/clusters").json()
    assert cl[0]["size"] == 2
    for path in ("/insights", "/clusters", "/audit", "/label", "/queues/at-risk"):
        assert client.get(path).status_code == 200, path


def test_real_embedder_if_installed():
    from triage.embeddings import Embedder

    if not Embedder.available():
        pytest.skip("embedding model not downloaded")
    e = Embedder()
    v = e.encode(["I cannot log in", "Ich kann mich nicht anmelden", "Please send the invoice"])
    assert v.shape == (3, 384) and np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-4)
    assert v[0] @ v[1] > v[0] @ v[2]


class _SameVector:

    def encode(self, texts):
        v = np.zeros((len(texts), 4), dtype=np.float32)
        v[:, 0] = 1
        return v


def test_semantic_duplicate_is_linked_but_routed_on_its_own(client, service):
    service.embedder = _SameVector()
    a = client.post("/api/tickets", json={"subject": "Zebra purple banana", "body": "quantum lighthouse marmalade orbit"}).json()
    client.post(f"/api/tickets/{a['ticket_id']}/override", json={"team": "Human Resources"})
    b = client.post("/api/tickets", json={"subject": "Server crash", "body": "error 500 crash system down"}).json()
    t = client.get(f"/api/tickets/{b['ticket_id']}").json()
    assert t["duplicate_of_id"] == a["ticket_id"]
    assert t["routing"]["duplicate"]["method"] == "semantic"
    assert t["team"] == "Technical Support"
