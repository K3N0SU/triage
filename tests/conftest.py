
from __future__ import annotations

import itertools
import random
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from triage.classify.model import TicketClassifier
from triage.config import ROOT, Settings
from triage.notify import Notifier

TEMPLATES = {
    ("Technical Support", "Incident", "P1"): [
        "the server crashes with an error after the update",
        "application crash when opening the project, error 500",
        "the system is down and nothing loads, critical error",
        "database connection fails with timeout error on login",
    ],
    ("Billing and Payments", "Request", "P2"): [
        "please send a corrected invoice for my subscription",
        "I was charged on my credit card and need a receipt",
        "question about my invoice and the payment method",
        "update the billing address for future invoices",
    ],
    ("Customer Service", "Request", "P3"): [
        "how do I change my profile name and settings",
        "question about using the product features",
        "can you tell me where to find the user guide",
        "general question about my account preferences",
    ],
    ("IT Support", "Problem", "P2"): [
        "vpn keeps disconnecting on my laptop",
        "printer in the office is not working again",
        "my laptop needs new software installed for onboarding",
        "network drive access problem on the office laptop",
    ],
    ("Sales and Pre-Sales", "Change", "P3"): [
        "we want to upgrade our plan and need a quote",
        "pricing for a larger team and annual discount",
        "interested in the enterprise plan, please contact sales",
        "request a demo and pricing information for our company",
    ],
}


def _training_rows(n_per_template: int = 6, seed: int = 0):
    rng = random.Random(seed)
    fillers = ["", "please help", "thanks", "this is urgent", "regards", "hello team", "asap", "kind regards"]
    rows = []
    for (team, category, priority), sents in TEMPLATES.items():
        for sent, _ in itertools.product(sents, range(n_per_template)):
            rows.append((f"{sent} {rng.choice(fillers)} {rng.choice(fillers)}", category, priority, team))
    return rows


@pytest.fixture(scope="session")
def tiny_classifier() -> TicketClassifier:
    rows = _training_rows()
    texts = [r[0] for r in rows]
    labels = {"category": [r[1] for r in rows], "priority": [r[2] for r in rows], "team": [r[3] for r in rows]}
    return TicketClassifier.fit(texts, labels, version="test", min_df=1, max_features=5000)


class Hook:

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.script: list[int] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        code = self.script.pop(0) if self.script else 200
        return httpx.Response(code, text="ok" if code < 300 else "nope")


@pytest.fixture
def hook() -> Hook:
    return Hook()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        model_path=tmp_path / "unused.joblib",
        rules_path=ROOT / "config" / "rules.yaml",
        teams_path=ROOT / "config" / "teams.yaml",
        github_secret="s3cret",
        webhook_urls=["http://hooks.test/slack"],
        sla_sweep_seconds=0,
        use_embeddings=False,
    )


@pytest.fixture
def app(settings, tiny_classifier, hook):
    from triage.app import create_app

    notifier = Notifier(client=httpx.Client(transport=httpx.MockTransport(hook)), max_attempts=3, sleep=lambda s: None)
    return create_app(settings, classifier=tiny_classifier, notifier=notifier, background_sla=False)


@pytest.fixture
def client(app):
    with TestClient(app) as c:
        yield c


@pytest.fixture
def service(app):
    return app.state.service
