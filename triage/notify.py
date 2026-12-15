
from __future__ import annotations

import time
from typing import Any, Callable

import httpx
from sqlalchemy.orm import Session

from .db import Ticket, WebhookDelivery

PRIORITY_LABEL = {"P1": "P1 urgent", "P2": "P2", "P3": "P3 low"}


def slack_payload(event: str, ticket: Ticket, base_url: str = "") -> dict[str, Any]:
    link = f"{base_url.rstrip('/')}/tickets/{ticket.id}" if base_url else f"/tickets/{ticket.id}"
    rules = [m["name"] for m in (ticket.routing or {}).get("matched_rules", [])]
    headline = {
        "ticket.routed": "New ticket routed",
        "ticket.review": "Ticket needs review",
        "ticket.overridden": "Ticket re-routed by a person",
        "sla.breached": "SLA breached",
    }.get(event, event)
    summary = f"{headline}: #{ticket.id} {ticket.subject}"
    fields = [
        {"type": "mrkdwn", "text": f"*Team*\n{ticket.team or '-'}"},
        {"type": "mrkdwn", "text": f"*Priority*\n{PRIORITY_LABEL.get(ticket.priority or '', ticket.priority or '-')}"},
        {"type": "mrkdwn", "text": f"*Category*\n{ticket.category or '-'}"},
        {"type": "mrkdwn", "text": f"*Assignee*\n{ticket.assignee or 'unassigned'}"},
    ]
    blocks: list[dict[str, Any]] = [
        {"type": "section", "text": {"type": "mrkdwn", "text": f"*{headline}*  <{link}|#{ticket.id} {ticket.subject}>"}},
        {"type": "section", "fields": fields},
    ]
    if rules:
        blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": "Rules: " + ", ".join(rules)}]})
    return {
        "text": summary,
        "blocks": blocks,
        "event": event,
        "ticket": {
            "id": ticket.id,
            "subject": ticket.subject,
            "team": ticket.team,
            "priority": ticket.priority,
            "category": ticket.category,
            "assignee": ticket.assignee,
            "status": ticket.status,
            "source": ticket.source,
        },
    }


class Notifier:
    def __init__(
        self,
        client: httpx.Client | None = None,
        max_attempts: int = 4,
        backoff_seconds: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.client = client or httpx.Client(timeout=10)
        self.max_attempts = max(1, max_attempts)
        self.backoff_seconds = backoff_seconds
        self.sleep = sleep

    def enqueue(self, session: Session, url: str, event: str, ticket: Ticket, payload: dict[str, Any]) -> WebhookDelivery:
        delivery = WebhookDelivery(ticket_id=ticket.id, url=url, event=event, payload=payload, status="pending")
        session.add(delivery)
        session.flush()
        return delivery

    def deliver(self, session: Session, delivery: WebhookDelivery) -> WebhookDelivery:
        for attempt in range(1, self.max_attempts + 1):
            delivery.attempts = attempt
            retryable = True
            try:
                resp = self.client.post(delivery.url, json=delivery.payload)
                delivery.last_status_code = resp.status_code
                if 200 <= resp.status_code < 300:
                    delivery.status = "delivered"
                    delivery.last_error = None
                    session.flush()
                    return delivery
                delivery.last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                retryable = resp.status_code >= 500 or resp.status_code == 429
            except httpx.HTTPError as exc:
                delivery.last_error = f"{type(exc).__name__}: {exc}"[:500]
            if not retryable or attempt == self.max_attempts:
                break
            self.sleep(self.backoff_seconds * (2 ** (attempt - 1)))
        delivery.status = "failed"
        session.flush()
        return delivery
