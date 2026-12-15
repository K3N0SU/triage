import json

import httpx
import pytest

from triage.classify.llm import AnthropicLLM, LLMLabels, MockLLM, OpenAICompatibleLLM, make_llm, parse_reply

CHOICES = {"category": ["Incident", "Request"], "priority": ["P1", "P2", "P3"], "team": ["IT Support", "Security"]}


def test_parse_reply_validates_against_choices():
    r = parse_reply('Sure! {"category": "incident", "priority": "P9", "team": "IT Support", "reason": "vpn"}', CHOICES, "x")
    assert (r.category, r.priority, r.team, r.reason) == ("Incident", None, "IT Support", "vpn")
    assert parse_reply("no json here", CHOICES, "x").team is None


def test_make_llm():
    assert make_llm("none", None, None, None) is None
    assert isinstance(make_llm("mock", None, None, None), MockLLM)
    with pytest.raises(ValueError):
        make_llm("anthropic", None, "m", None)
    with pytest.raises(ValueError):
        make_llm("bogus", "k", "m", None)


def test_anthropic_request_shape():
    seen = {}

    def handler(req):
        seen["url"], seen["headers"], seen["body"] = str(req.url), req.headers, json.loads(req.content)
        return httpx.Response(200, json={"content": [{"type": "text", "text": '{"category": "Request", "priority": "P3", "team": "Security", "reason": "r"}'}]})

    llm = AnthropicLLM("key", "some-model", client=httpx.Client(transport=httpx.MockTransport(handler)))
    out = llm.classify("ticket text", CHOICES)
    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["headers"]["x-api-key"] == "key" and seen["headers"]["anthropic-version"]
    assert seen["body"]["model"] == "some-model" and "ticket text" in seen["body"]["messages"][0]["content"]
    assert (out.team, out.provider) == ("Security", "anthropic")


def test_openai_compatible_request_shape():
    def handler(req):
        assert req.headers["authorization"] == "Bearer k" and str(req.url).endswith("/v1/chat/completions")
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"team": "IT Support"}'}}]})

    llm = OpenAICompatibleLLM("k", "m", base_url="http://local.test/v1", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert llm.classify("t", CHOICES).team == "IT Support"


def test_low_confidence_ticket_uses_llm_and_skips_review(service, client):
    mock = MockLLM(LLMLabels(category="Problem", priority="P2", team="IT Support", reason="mentions vpn", provider="mock"))
    service.llm = mock
    r = client.post("/api/tickets", json={"subject": "Zebra purple banana", "body": "quantum lighthouse marmalade"}).json()
    assert len(mock.calls) == 1
    assert (r["team"], r["status"]) == ("IT Support", "open")
    t = client.get(f"/api/tickets/{r['ticket_id']}").json()
    assert t["predicted"]["team"]["source"] == "mock"
    assert {"field": "team", "from": t["predicted"]["team"]["label"], "to": "IT Support"} in t["routing"]["llm"]["changed"]


def test_confident_ticket_does_not_call_llm(service, client):
    mock = MockLLM()
    service.llm = mock
    client.post("/api/tickets", json={"subject": "Invoice", "body": "please send a corrected invoice for my subscription"})
    assert mock.calls == []


def test_llm_failure_falls_back_to_model(service, client):
    class Broken:
        name = "broken"

        def classify(self, text, choices):
            raise httpx.ConnectError("down")

    service.llm = Broken()
    r = client.post("/api/tickets", json={"subject": "Zebra purple banana", "body": "quantum lighthouse marmalade"}).json()
    assert r["status"] == "review"
    t = client.get(f"/api/tickets/{r['ticket_id']}").json()
    assert "down" in t["routing"]["llm"]["error"]
