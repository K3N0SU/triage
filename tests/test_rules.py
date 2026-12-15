import pytest

from triage.config import ROOT
from triage.routing.rules import RoutingInput, RuleConfigError, RulesEngine


@pytest.fixture(scope="module")
def engine() -> RulesEngine:
    return RulesEngine.from_yaml(ROOT / "config" / "rules.yaml")


def inp(subject="Question", body="", *, team="Customer Service", category="Request", priority="P3",
        conf=0.9, source="api", labels=None, sentiment="neutral", traces=None):
    return RoutingInput(
        subject=subject, body=body, source=source, category=category, priority=priority, team=team,
        confidence={"team": conf, "category": conf, "priority": conf},
        extracted={"sentiment": {"label": sentiment}, "stack_traces": traces or []},
        labels=labels or [],
    )


def test_security_keywords_force_security_p1_and_stop(engine):
    d = engine.evaluate(inp("Possible SQL injection in search", "the q parameter is vulnerable", conf=0.2))
    assert (d.team, d.priority) == ("Security", "P1")
    assert [m.name for m in d.matched] == ["security-report"]
    assert d.review is False
    assert "keywords: sql injection" in d.matched[0].evidence[0]


def test_keyword_match_is_whole_word(engine):
    d = engine.evaluate(inp("Force sync", "the sources view is slow"))
    assert d.team == "Customer Service"


def test_memory_leak_is_not_a_security_report(engine):
    assert engine.evaluate(inp("Memory leak in the desktop app", "RAM grows to 4 GB")).team != "Security"


def test_low_confidence_goes_to_review(engine):
    d = engine.evaluate(inp(conf=0.2))
    assert d.review is True
    assert d.matched[-1].name == "low-confidence-review"
    assert "team confidence 0.20 < 0.50" in d.matched[-1].evidence


def test_confident_prediction_not_reviewed(engine):
    assert engine.evaluate(inp(conf=0.8)).review is False


def test_team_forced_by_rule_skips_review(engine):
    d = engine.evaluate(inp("Charged twice", "I was charged twice this month", conf=0.1))
    assert d.team == "Billing and Payments"
    assert d.review is False
    assert d.matched[0].changes["team"] == {"from": "Customer Service", "to": "Billing and Payments"}


def test_outage_escalates_priority_but_not_planned_maintenance(engine):
    assert engine.evaluate(inp("Site down", "the site is down for all users", priority="P2")).priority == "P1"
    d = engine.evaluate(inp("Maintenance", "during the scheduled maintenance window the site is down", priority="P2"))
    assert d.priority == "P2"


def test_github_enhancement_label(engine):
    d = engine.evaluate(inp("Add dark mode", source="github", labels=["Enhancement"], category="Incident", priority="P1"))
    assert (d.category, d.priority) == ("Change", "P3")
    assert engine.evaluate(inp("Add dark mode", source="api", labels=["enhancement"], category="Incident")).category == "Incident"


def test_stack_trace_routes_to_technical_support(engine):
    d = engine.evaluate(inp("Crash", "see trace", traces=["Traceback ..."], team="Product Support", conf=0.3))
    assert d.team == "Technical Support" and "has-trace" in d.tags and not d.review


def test_upset_customer_bump_only_from_p3(engine):
    assert engine.evaluate(inp(sentiment="negative", priority="P3")).priority == "P2"
    assert engine.evaluate(inp(sentiment="negative", priority="P1")).priority == "P1"


def test_rules_apply_in_order_and_later_rules_see_earlier_changes():
    e = RulesEngine.from_dict({"rules": [
        {"name": "a", "when": {"any_keywords": ["refund"]}, "then": {"team": "Billing and Payments"}},
        {"name": "b", "when": {"predicted_team": ["Billing and Payments"]}, "then": {"priority": "P1"}},
    ]})
    d = e.evaluate(inp("refund please"))
    assert (d.team, d.priority) == ("Billing and Payments", "P1")
    assert [m.name for m in d.matched] == ["a", "b"]


def test_regex_and_all_keywords():
    e = RulesEngine.from_dict({"rules": [
        {"name": "r", "when": {"regex": r"order #?\d{5}", "all_keywords": ["damaged", "order"]}, "then": {"tags": ["order"]}},
    ]})
    assert e.evaluate(inp("Order #55812 arrived damaged")).tags == ["order"]
    assert e.evaluate(inp("Order arrived damaged")).tags == []


@pytest.mark.parametrize("bad", [
    {"rules": [{"name": "x", "when": {"nope": 1}, "then": {}}]},
    {"rules": [{"name": "x", "when": {"any_keywords": ["a"]}, "then": {"explode": True}}]},
    {"rules": [{"name": "x", "when": {}, "then": {"team": "A"}}]},
    {"rules": [{"name": "x", "when": {"any_keywords": ["a"]}, "then": {"priority": "P0"}}]},
    {"rules": [{"name": "x", "when": {"regex": "("}, "then": {}}]},
    {"rules": [{"when": {"any_keywords": ["a"]}}]},
    {"rules": [{"name": "x", "when": {"any_keywords": ["a"]}}, {"name": "x", "when": {"any_keywords": ["b"]}}]},
])
def test_invalid_rule_files_are_rejected(bad):
    with pytest.raises(RuleConfigError):
        RulesEngine.from_dict(bad)


def test_decision_serialises(engine):
    import json

    json.dumps(engine.evaluate(inp("Possible XSS", conf=0.1)).to_dict())
