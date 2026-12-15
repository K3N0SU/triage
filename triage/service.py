
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
from sqlalchemy import event as sa_event
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from .audit import record_decision
from .classify.llm import LLMClassifier
from .classify.model import TicketClassifier
from .db import Ticket, TicketEvent, TrainingExample, WebhookDelivery, utcnow
from .dedup import LEXICAL_THRESHOLD, SEMANTIC_THRESHOLD, find_duplicates
from .live import Broadcaster
from .notify import Notifier, slack_payload
from .parsing.extract import extract
from .parsing.language import detect_language
from .routing.rules import RoutingInput, RulesEngine
from .routing.teams import OPEN_STATUSES, TeamsConfig, choose_assignee

log = logging.getLogger("triage")

DEDUP_WINDOW = 500


@dataclass
class TicketIn:
    subject: str
    body: str
    source: str = "api"
    requester: str | None = None
    external_id: str | None = None
    message_id: str | None = None
    thread_ids: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime | None = None


@dataclass
class IngestResult:
    ticket: Ticket
    created: bool
    deliveries: list[int]


@dataclass
class Analysis:
    extracted: dict[str, Any]
    predicted: dict[str, Any]
    routing: dict[str, Any]
    category: str
    priority: str
    team: str
    review: bool
    model_version: str
    language: str
    embedding: np.ndarray | None = None


def ticket_summary(t: Ticket) -> dict[str, Any]:
    return {
        "id": t.id, "subject": t.subject, "team": t.team, "priority": t.priority, "category": t.category,
        "status": t.status, "assignee": t.assignee, "source": t.source, "duplicate_of": t.duplicate_of_id,
        "confidence": ((t.predicted or {}).get("team") or {}).get("confidence"),
    }


class TriageService:
    def __init__(
        self,
        session_factory: sessionmaker,
        classifier: TicketClassifier,
        rules: RulesEngine,
        teams: TeamsConfig,
        notifier: Notifier,
        webhook_urls: list[str] | None = None,
        llm: LLMClassifier | None = None,
        llm_fallback_below: float = 0.5,
        dedup_threshold: float = LEXICAL_THRESHOLD,
        semantic_threshold: float = SEMANTIC_THRESHOLD,
        public_base_url: str = "",
        embedder: Any = None,
        broadcaster: Broadcaster | None = None,
        config_hashes: dict[str, str] | None = None,
    ):
        self.session_factory = session_factory
        self.classifier = classifier
        self.rules = rules
        self.teams = teams
        self.notifier = notifier
        self.webhook_urls = list(webhook_urls or [])
        self.llm = llm
        self.llm_fallback_below = llm_fallback_below
        self.dedup_threshold = dedup_threshold
        self.semantic_threshold = semantic_threshold
        self.public_base_url = public_base_url
        self.embedder = embedder
        self.broadcaster = broadcaster or Broadcaster()
        self.config_hashes = dict(config_hashes or {})
        sa_event.listen(session_factory, "after_commit", self._after_commit)
        sa_event.listen(session_factory, "after_rollback", lambda s: s.info.pop("live_events", None))


    def _emit(self, session: Session, kind: str, ticket: Ticket, **extra: Any) -> None:
        session.info.setdefault("live_events", []).append({"type": kind, "ticket": ticket_summary(ticket), **extra})

    def _after_commit(self, session: Session) -> None:
        for ev in session.info.pop("live_events", []):
            self.broadcaster.publish(ev)


    def label_choices(self) -> dict[str, list[str]]:
        choices = {h: [str(c) for c in clf.classes_] for h, clf in self.classifier.heads.items()}
        choices["team"] = sorted(set(choices["team"]) | set(self.teams.teams))
        return choices

    def embed(self, text: str) -> np.ndarray | None:
        if self.embedder is None:
            return None
        try:
            return self.embedder.encode([text])[0]
        except Exception as exc:
            log.warning("embedding failed: %s", exc)
            return None

    def analyze(self, subject: str, body: str, source: str = "api", labels: list[str] | None = None) -> Analysis:
        text = f"{subject}\n{body}".strip()
        extracted = extract(text).to_dict()
        language, lang_conf = detect_language(text)
        extracted["language"] = {"code": language, "confidence": lang_conf}
        emb = self.embed(text)
        pred = self.classifier.predict_many([text], embeddings=None if emb is None else emb[None, :])[0]
        predicted: dict[str, Any] = {
            head: {
                "label": hp.label,
                "confidence": round(hp.confidence, 4),
                "raw_confidence": round(hp.raw_confidence, 4),
                "calibrated": hp.calibrated,
                "margin": round(hp.margin, 4),
                "probabilities": hp.probabilities,
                "top_features": hp.top_features,
                "source": "model",
            }
            for head, hp in pred.heads.items()
        }
        labels_now = {h: predicted[h]["label"] for h in predicted}
        confidence = {h: predicted[h]["confidence"] for h in predicted}

        llm_info: dict[str, Any] | None = None
        if self.llm is not None and confidence["team"] < self.llm_fallback_below:
            try:
                answer = self.llm.classify(text, self.label_choices())
                llm_info = {"provider": answer.provider, "reason": answer.reason, "changed": []}
                for head in ("category", "priority", "team"):
                    value = getattr(answer, head)
                    if value and value != labels_now[head]:
                        llm_info["changed"].append({"field": head, "from": labels_now[head], "to": value})
                        labels_now[head] = value
                        predicted[head]["source"] = answer.provider
                    if value:
                        confidence[head] = max(confidence[head], self.llm_fallback_below)
            except Exception as exc:
                log.warning("LLM fallback failed: %s", exc)
                llm_info = {"provider": getattr(self.llm, "name", "llm"), "error": str(exc)[:300], "changed": []}

        decision = self.rules.evaluate(
            RoutingInput(
                subject=subject,
                body=body,
                source=source,
                category=labels_now["category"],
                priority=labels_now["priority"],
                team=labels_now["team"],
                confidence=confidence,
                extracted=extracted,
                labels=labels or [],
            )
        )
        routing = decision.to_dict()
        routing["llm"] = llm_info
        routing["used_embeddings"] = pred.used_embeddings
        return Analysis(
            extracted=extracted,
            predicted=predicted,
            routing=routing,
            category=decision.category,
            priority=decision.priority,
            team=decision.team,
            review=decision.review,
            model_version=pred.model_version,
            language=language,
            embedding=emb,
        )

    def _audit_context(self, ticket: Ticket, **extra: Any) -> dict[str, Any]:
        r = ticket.routing or {}
        return {
            "model_version": ticket.model_version,
            **self.config_hashes,
            "confidence": {h: (v or {}).get("confidence") for h, v in (ticket.predicted or {}).items()},
            "model_labels": {h: (v or {}).get("label") for h, v in (ticket.predicted or {}).items()},
            "matched_rules": [m["name"] for m in r.get("matched_rules", [])],
            "llm": r.get("llm"),
            "duplicate": r.get("duplicate"),
            "used_embeddings": r.get("used_embeddings"),
            **extra,
        }


    def ingest(self, session: Session, data: TicketIn) -> IngestResult:
        if data.thread_ids:
            parent = session.scalars(select(Ticket).where(Ticket.message_id.in_(data.thread_ids))).first()
            if parent is not None:
                parent.events.append(
                    TicketEvent(
                        kind="reply",
                        actor=data.requester or "requester",
                        detail={"subject": data.subject, "body": data.body[:4000], "message_id": data.message_id},
                    )
                )
                if parent.status == "resolved":
                    parent.status = "open"
                parent.updated_at = utcnow()
                session.flush()
                self._emit(session, "ticket.reply", parent)
                return IngestResult(ticket=parent, created=False, deliveries=[])

        a = self.analyze(data.subject, data.body, data.source, data.labels)
        now = data.created_at or utcnow()
        ticket = Ticket(
            source=data.source,
            external_id=data.external_id,
            message_id=data.message_id,
            subject=data.subject[:500],
            body=data.body,
            requester=data.requester,
            created_at=now,
            updated_at=now,
            category=a.category,
            priority=a.priority,
            team=a.team,
            predicted=a.predicted,
            extracted={**a.extracted, "labels": data.labels, "metadata": data.metadata},
            model_version=a.model_version,
            status="review" if a.review else "open",
            language=a.language,
            embedding=a.embedding.astype(np.float32).tobytes() if a.embedding is not None else None,
        )
        routing = dict(a.routing)

        dup = self._find_duplicate(session, ticket, a.embedding)
        if dup is not None:
            original, match = dup
            ticket.duplicate_of_id = original.id
            ticket.duplicate_score = match.score
            routing["duplicate"] = {"of": original.id, "score": match.score, "subject": original.subject,
                                    "method": match.method, "lexical": match.lexical, "semantic": match.semantic}
            routing["tags"] = sorted(set(routing.get("tags", [])) | {"duplicate"})
            if match.method == "lexical" and original.team and original.status != "review":
                ticket.team = original.team
                ticket.status = "open"
                routing["review"] = False

        session.add(ticket)
        session.flush()

        assignment: dict[str, Any] = {"assignee": None}
        if ticket.status == "open":
            if dup is not None and dup[1].method == "lexical" and dup[0].assignee and dup[0].team == ticket.team:
                ticket.assignee = dup[0].assignee
                assignment = {"assignee": ticket.assignee, "strategy": "same as original"}
            else:
                ticket.assignee = choose_assignee(session, self.teams, ticket.team or "")
                tc = self.teams.teams.get(ticket.team or "")
                assignment = {"assignee": ticket.assignee, "strategy": tc.strategy if tc else None}
                if ticket.assignee is None:
                    assignment["note"] = "no member with free capacity" if tc else "team has no members configured"
        routing["assignment"] = assignment
        ticket.routing = routing
        ticket.sla_due_at = self.teams.sla_due(ticket.created_at, ticket.priority)

        ticket.events.append(TicketEvent(kind="created", actor=data.requester or data.source, detail={"source": data.source}))
        ticket.events.append(
            TicketEvent(
                kind="routed",
                detail={
                    "team": ticket.team,
                    "priority": ticket.priority,
                    "category": ticket.category,
                    "assignee": ticket.assignee,
                    "review": ticket.status == "review",
                    "rules": [m["name"] for m in routing.get("matched_rules", [])],
                },
            )
        )
        if dup is not None:
            dup[0].events.append(TicketEvent(kind="duplicate_linked", detail={"ticket": ticket.id, "score": dup[1].score}))
        session.flush()
        record_decision(session, ticket, "auto", "triage", self._audit_context(ticket))
        self._emit(session, "ticket.created", ticket)
        event = "ticket.review" if ticket.status == "review" else "ticket.routed"
        return IngestResult(ticket=ticket, created=True, deliveries=self._queue_webhooks(session, ticket, event))

    def _find_duplicate(self, session: Session, ticket: Ticket, embedding: np.ndarray | None):
        candidates = list(
            session.scalars(
                select(Ticket)
                .where(Ticket.status.in_(OPEN_STATUSES), Ticket.duplicate_of_id.is_(None))
                .order_by(Ticket.created_at.desc())
                .limit(DEDUP_WINDOW)
            )
        )
        if not candidates:
            return None
        emb = None
        if embedding is not None:
            dim = embedding.shape[0]
            mat = np.zeros((len(candidates), dim), dtype=np.float32)
            for i, t in enumerate(candidates):
                if t.embedding:
                    vec = np.frombuffer(t.embedding, dtype=np.float32)
                    if vec.shape[0] == dim:
                        mat[i] = vec
            emb = (embedding.astype(np.float32), mat)
        matches = find_duplicates(ticket.text, [(t.id, t.text) for t in candidates], threshold=self.dedup_threshold,
                                  limit=1, embeddings=emb, semantic_threshold=self.semantic_threshold)
        if not matches:
            return None
        by_id = {t.id: t for t in candidates}
        return by_id[matches[0].ticket_id], matches[0]


    def override(
        self,
        session: Session,
        ticket: Ticket,
        *,
        team: str | None = None,
        priority: str | None = None,
        category: str | None = None,
        assignee: str | None = None,
        actor: str = "agent",
        note: str | None = None,
    ) -> list[int]:
        before = {"team": ticket.team, "priority": ticket.priority, "category": ticket.category, "assignee": ticket.assignee}
        was_review = ticket.status == "review"
        if team:
            ticket.team = team
        if priority:
            ticket.priority = priority
            ticket.sla_due_at = self.teams.sla_due(ticket.created_at, priority)
        if category:
            ticket.category = category
        team_changed = ticket.team != before["team"]
        if assignee:
            ticket.assignee = assignee
        elif team_changed or ticket.assignee is None:
            ticket.assignee = choose_assignee(session, self.teams, ticket.team or "")
        if ticket.status == "review":
            ticket.status = "open"
        ticket.overridden = True
        ticket.updated_at = utcnow()

        changed = [f for f in ("team", "priority", "category") if getattr(ticket, f) != before[f]]
        session.add(
            TrainingExample(
                ticket_id=ticket.id,
                text=ticket.text,
                category=ticket.category or "",
                priority=ticket.priority or "",
                team=ticket.team or "",
                corrected_fields=changed,
            )
        )
        after = {"team": ticket.team, "priority": ticket.priority, "category": ticket.category, "assignee": ticket.assignee}
        ticket.events.append(TicketEvent(kind="override", actor=actor, detail={"before": before, "after": after, "note": note}))
        session.flush()
        record_decision(session, ticket, "override", actor,
                        self._audit_context(ticket, before=before, changed=changed, note=note, was_review=was_review))
        for dup in session.scalars(select(Ticket).where(Ticket.duplicate_of_id == ticket.id, Ticket.status == "review")):
            if (dup.routing or {}).get("duplicate", {}).get("method", "lexical") != "lexical":
                continue
            dup_before = {"team": dup.team, "priority": dup.priority, "category": dup.category, "assignee": dup.assignee}
            dup.team, dup.priority, dup.category, dup.assignee = ticket.team, ticket.priority, ticket.category, ticket.assignee
            dup.sla_due_at = self.teams.sla_due(dup.created_at, dup.priority)
            dup.status = "open"
            dup.events.append(
                TicketEvent(kind="override", actor=actor,
                            detail={"before": dup_before, "after": after, "note": f"follows original #{ticket.id}"})
            )
            session.flush()
            record_decision(session, dup, "follow-original", actor, self._audit_context(dup, original=ticket.id))
            self._emit(session, "ticket.updated", dup)
        self._emit(session, "ticket.updated", ticket, change="override")
        return self._queue_webhooks(session, ticket, "ticket.overridden")

    def set_status(self, session: Session, ticket: Ticket, status: str, actor: str = "agent") -> None:
        if status not in ("open", "review", "resolved"):
            raise ValueError(f"bad status {status}")
        old = ticket.status
        ticket.status = status
        if status == "resolved" and ticket.first_response_at is None:
            ticket.first_response_at = utcnow()
        ticket.updated_at = utcnow()
        ticket.events.append(TicketEvent(kind="status", actor=actor, detail={"from": old, "to": status}))
        session.flush()
        self._emit(session, "ticket.updated", ticket, change="status")

    def record_response(self, session: Session, ticket: Ticket, actor: str = "agent") -> None:
        if ticket.first_response_at is None:
            ticket.first_response_at = utcnow()
            ticket.events.append(TicketEvent(kind="first_response", actor=actor, detail={}))
            session.flush()
            self._emit(session, "ticket.updated", ticket, change="responded")


    def sweep_sla(self, session: Session, now: datetime | None = None) -> tuple[list[Ticket], list[int]]:
        now = now or utcnow()
        due = list(
            session.scalars(
                select(Ticket).where(
                    Ticket.status.in_(OPEN_STATUSES),
                    Ticket.first_response_at.is_(None),
                    Ticket.sla_breached.is_(False),
                    Ticket.sla_due_at.is_not(None),
                    Ticket.sla_due_at < now,
                )
            )
        )
        deliveries: list[int] = []
        for t in due:
            t.sla_breached = True
            t.events.append(TicketEvent(kind="sla_breached", detail={"due": t.sla_due_at.isoformat() if t.sla_due_at else None}))
            session.flush()
            self._emit(session, "sla.breached", t)
            deliveries += self._queue_webhooks(session, t, "sla.breached")
        return due, deliveries


    def _webhook_targets(self, ticket: Ticket) -> list[str]:
        urls = list(self.webhook_urls)
        tc = self.teams.teams.get(ticket.team or "")
        if tc and tc.webhook:
            urls.append(tc.webhook)
        return list(dict.fromkeys(urls))

    def _queue_webhooks(self, session: Session, ticket: Ticket, event: str) -> list[int]:
        ids: list[int] = []
        for url in self._webhook_targets(ticket):
            payload = slack_payload(event, ticket, self.public_base_url)
            ids.append(self.notifier.enqueue(session, url, event, ticket, payload).id)
        return ids

    def deliver(self, delivery_ids: list[int]) -> None:
        if not delivery_ids:
            return
        with self.session_factory() as session:
            for did in delivery_ids:
                d = session.get(WebhookDelivery, did)
                if d is None or d.status != "pending":
                    continue
                self.notifier.deliver(session, d)
                if d.ticket_id:
                    session.add(
                        TicketEvent(
                            ticket_id=d.ticket_id,
                            kind="webhook",
                            detail={"event": d.event, "url": d.url, "status": d.status, "attempts": d.attempts},
                        )
                    )
                session.commit()
