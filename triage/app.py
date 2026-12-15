
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import Iterator

import yaml
from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .audit import file_sha256, verify_chain
from .classify.llm import LLMClassifier, make_llm
from .classify.model import TicketClassifier
from .config import Settings, get_settings
from .db import RoutingDecision, Ticket, TrainingExample, init_db, make_engine, make_session_factory
from .live import Broadcaster
from . import monitoring, sla_risk
from .notify import Notifier
from .parsing.email_parser import parse_email
from .parsing.github import issue_from_payload, verify_signature
from .routing.rules import RulesEngine
from .routing.teams import TeamsConfig, sync_agents
from .schemas import (
    ClassifyRequest,
    IngestResponse,
    OverrideRequest,
    QueueCount,
    StatusUpdate,
    SweepResult,
    TicketCreate,
    TicketOut,
    TicketSummary,
)
from .service import TicketIn, TriageService, ticket_summary

log = logging.getLogger("triage")


def get_service(request: Request) -> TriageService:
    return request.app.state.service


def get_session(request: Request) -> Iterator[Session]:
    session = request.app.state.service.session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _ingest_response(result) -> IngestResponse:
    t = result.ticket
    return IngestResponse(
        ticket_id=t.id,
        created=result.created,
        status=t.status,
        team=t.team,
        priority=t.priority,
        assignee=t.assignee,
        duplicate_of_id=t.duplicate_of_id,
    )


def _commit_then_deliver(session: Session, background: BackgroundTasks, service: TriageService, ids: list[int]) -> None:
    session.commit()
    if ids:
        background.add_task(service.deliver, ids)


api = APIRouter(prefix="/api")


@api.get("/health")
def health(service: TriageService = Depends(get_service)) -> dict:
    return {"ok": True, "model_version": service.classifier.version, "llm": getattr(service.llm, "name", None)}


@api.post("/tickets", response_model=IngestResponse, status_code=201)
def create_ticket(
    body: TicketCreate,
    background: BackgroundTasks,
    session: Session = Depends(get_session),
    service: TriageService = Depends(get_service),
) -> IngestResponse:
    result = service.ingest(
        session,
        TicketIn(subject=body.subject, body=body.body, source="api", requester=body.requester,
                 external_id=body.external_id, labels=body.labels),
    )
    _commit_then_deliver(session, background, service, result.deliveries)
    return _ingest_response(result)


@api.post("/classify")
def classify(body: ClassifyRequest, service: TriageService = Depends(get_service)) -> dict:
    a = service.analyze(body.subject, body.body, body.source, body.labels)
    return {
        "category": a.category,
        "priority": a.priority,
        "team": a.team,
        "review": a.review,
        "predicted": a.predicted,
        "routing": a.routing,
        "extracted": a.extracted,
        "model_version": a.model_version,
    }


@api.get("/tickets", response_model=list[TicketSummary])
def list_tickets(
    team: str | None = None,
    status: str | None = None,
    priority: str | None = None,
    limit: int = Query(100, ge=1, le=1000),
    session: Session = Depends(get_session),
) -> list[Ticket]:
    q = select(Ticket).order_by(Ticket.created_at.desc()).limit(limit)
    if team:
        q = q.where(Ticket.team == team)
    if status:
        q = q.where(Ticket.status == status)
    if priority:
        q = q.where(Ticket.priority == priority)
    return list(session.scalars(q))


def _get_ticket(session: Session, ticket_id: int) -> Ticket:
    t = session.get(Ticket, ticket_id)
    if t is None:
        raise HTTPException(404, "ticket not found")
    return t


@api.get("/tickets/{ticket_id}", response_model=TicketOut)
def get_ticket(ticket_id: int, session: Session = Depends(get_session)) -> Ticket:
    return _get_ticket(session, ticket_id)


@api.patch("/tickets/{ticket_id}", response_model=TicketOut)
def update_ticket(
    ticket_id: int,
    body: StatusUpdate,
    session: Session = Depends(get_session),
    service: TriageService = Depends(get_service),
) -> Ticket:
    t = _get_ticket(session, ticket_id)
    if body.responded:
        service.record_response(session, t, body.actor)
    if body.status:
        service.set_status(session, t, body.status, body.actor)
    return t


@api.post("/tickets/{ticket_id}/override", response_model=TicketOut)
def override_ticket(
    ticket_id: int,
    body: OverrideRequest,
    background: BackgroundTasks,
    session: Session = Depends(get_session),
    service: TriageService = Depends(get_service),
) -> Ticket:
    t = _get_ticket(session, ticket_id)
    if body.team and body.team not in service.label_choices()["team"]:
        raise HTTPException(422, f"unknown team '{body.team}'")
    ids = service.override(session, t, team=body.team, priority=body.priority, category=body.category,
                           assignee=body.assignee, actor=body.actor, note=body.note)
    _commit_then_deliver(session, background, service, ids)
    return t


@api.get("/queues", response_model=list[QueueCount])
def queues(session: Session = Depends(get_session), service: TriageService = Depends(get_service)) -> list[QueueCount]:
    return queue_counts(session, service)


def queue_counts(session: Session, service: TriageService) -> list[QueueCount]:
    rows = session.execute(
        select(Ticket.team, Ticket.status, Ticket.priority, Ticket.sla_breached, func.count())
        .where(Ticket.status.in_(("open", "review")))
        .group_by(Ticket.team, Ticket.status, Ticket.priority, Ticket.sla_breached)
    ).all()
    counts: dict[str, QueueCount] = {
        name: QueueCount(team=name, open=0, review=0, breached=0, p1=0) for name in service.teams.teams
    }
    for team, status, priority, breached, n in rows:
        qc = counts.setdefault(team or "Unassigned", QueueCount(team=team or "Unassigned", open=0, review=0, breached=0, p1=0))
        if status == "review":
            qc.review += n
        else:
            qc.open += n
        if breached:
            qc.breached += n
        if priority == "P1":
            qc.p1 += n
    return sorted(counts.values(), key=lambda q: (-(q.open + q.review), q.team))


@api.post("/sla/sweep", response_model=SweepResult)
def sla_sweep(
    background: BackgroundTasks,
    session: Session = Depends(get_session),
    service: TriageService = Depends(get_service),
) -> SweepResult:
    breached, ids = service.sweep_sla(session)
    _commit_then_deliver(session, background, service, ids)
    return SweepResult(breached=[t.id for t in breached])


@api.get("/feedback")
def feedback(session: Session = Depends(get_session)) -> list[dict]:
    rows = session.scalars(select(TrainingExample).order_by(TrainingExample.id))
    return [
        {"ticket_id": r.ticket_id, "category": r.category, "priority": r.priority, "team": r.team,
         "corrected_fields": r.corrected_fields, "created_at": r.created_at.isoformat(), "text": r.text}
        for r in rows
    ]


@api.post("/inbound/email", response_model=IngestResponse, status_code=201)
async def inbound_email(
    request: Request,
    background: BackgroundTasks,
    session: Session = Depends(get_session),
    service: TriageService = Depends(get_service),
) -> IngestResponse:
    raw = await request.body()
    if not raw.strip():
        raise HTTPException(400, "empty message")
    parsed = parse_email(raw)
    if not parsed.subject and not parsed.body:
        raise HTTPException(422, "message has neither subject nor body")
    result = service.ingest(
        session,
        TicketIn(
            subject=parsed.subject or "(no subject)",
            body=parsed.body,
            source="email",
            requester=parsed.sender,
            message_id=parsed.message_id,
            thread_ids=parsed.thread_ids,
            metadata={"attachments": parsed.attachments, "sender_name": parsed.sender_name, "to": parsed.to},
        ),
    )
    _commit_then_deliver(session, background, service, result.deliveries)
    return _ingest_response(result)


@api.post("/inbound/github")
async def inbound_github(
    request: Request,
    response: Response,
    background: BackgroundTasks,
    x_hub_signature_256: str | None = Header(default=None),
    x_github_event: str | None = Header(default=None),
    session: Session = Depends(get_session),
    service: TriageService = Depends(get_service),
) -> dict:
    secret = request.app.state.settings.github_secret
    if not secret:
        raise HTTPException(503, "GitHub webhook secret is not configured")
    raw = await request.body()
    if not verify_signature(secret, raw, x_hub_signature_256):
        raise HTTPException(401, "invalid signature")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        raise HTTPException(400, "body is not JSON")
    if x_github_event == "ping":
        return {"ok": True, "pong": True}
    action = payload.get("action")
    if x_github_event != "issues" or action not in ("opened", "reopened"):
        response.status_code = 202
        return {"ok": True, "ignored": f"{x_github_event}:{action}"}
    issue = issue_from_payload(payload)
    existing = session.scalars(select(Ticket).where(Ticket.source == "github", Ticket.external_id == issue.external_id)).first()
    if existing is not None:
        if action == "reopened" and existing.status == "resolved":
            service.set_status(session, existing, "open", actor="github")
        return {"ok": True, "ticket_id": existing.id, "created": False}
    result = service.ingest(
        session,
        TicketIn(
            subject=issue.subject,
            body=issue.body,
            source="github",
            requester=issue.requester,
            external_id=issue.external_id,
            labels=issue.labels,
            metadata={"url": issue.url, "repository": issue.repository},
        ),
    )
    _commit_then_deliver(session, background, service, result.deliveries)
    response.status_code = 201
    return {"ok": True, "ticket_id": result.ticket.id, "created": True, "team": result.ticket.team,
            "priority": result.ticket.priority}


@api.get("/tickets/{ticket_id}/audit")
def ticket_audit(ticket_id: int, session: Session = Depends(get_session)) -> list[dict]:
    _get_ticket(session, ticket_id)
    rows = session.scalars(select(RoutingDecision).where(RoutingDecision.ticket_id == ticket_id).order_by(RoutingDecision.id))
    return [{"id": r.id, "created_at": r.created_at.isoformat(), "kind": r.kind, "actor": r.actor,
             "input_sha256": r.input_sha256, "decision": r.decision, "context": r.context,
             "prev_hash": r.prev_hash, "hash": r.hash} for r in rows]


@api.get("/audit/verify")
def audit_verify(session: Session = Depends(get_session)) -> dict:
    r = verify_chain(session)
    return {"ok": r.ok, "checked": r.checked, "first_bad_id": r.first_bad_id, "reason": r.reason}


@api.get("/insights/drift")
def drift(window_days: int = Query(7, ge=1, le=365), session: Session = Depends(get_session),
          service: TriageService = Depends(get_service)) -> dict:
    from dataclasses import asdict

    rep = monitoring.drift_report(session, service.classifier.metadata, window_days)
    return {**asdict(rep), "alert": rep.alert}


@api.get("/active-learning")
def active_learning(limit: int = Query(25, ge=1, le=200), session: Session = Depends(get_session)) -> list[dict]:
    return [{"ticket_id": t.id, "subject": t.subject, "informativeness": score, "team": t.team,
             "status": t.status} for t, score in monitoring.label_queue(session, limit)]


@api.get("/sla/risk")
def sla_risk_endpoint(session: Session = Depends(get_session)) -> list[dict]:
    from dataclasses import asdict

    risks = sorted(sla_risk.assess(session).values(), key=lambda r: -r.risk)
    return [asdict(r) for r in risks]


@api.get("/clusters")
def clusters_endpoint(session: Session = Depends(get_session), service: TriageService = Depends(get_service)) -> list[dict]:
    return [{"size": len(c), "tickets": [ticket_summary(t) for t in c]} for c in open_clusters(session, service)]


def open_clusters(session: Session, service: TriageService, limit: int = 300) -> list[list[Ticket]]:
    import numpy as np

    from .dedup import cluster

    tickets = list(session.scalars(select(Ticket).where(Ticket.status.in_(("open", "review")))
                                   .order_by(Ticket.created_at.desc()).limit(limit)))
    emb = None
    if tickets and all(t.embedding for t in tickets):
        emb = np.stack([np.frombuffer(t.embedding, dtype=np.float32) for t in tickets])
    groups = cluster([t.text for t in tickets], emb, service.dedup_threshold, service.semantic_threshold)
    return [[tickets[i] for i in g] for g in groups]


def build_service(
    settings: Settings,
    classifier: TicketClassifier | None = None,
    notifier: Notifier | None = None,
    llm: LLMClassifier | None = None,
) -> TriageService:
    engine = make_engine(settings.database_url)
    init_db(engine)
    factory = make_session_factory(engine)
    if classifier is None:
        if not settings.model_path.exists():
            raise RuntimeError(
                f"no model at {settings.model_path}. Run `python scripts/download_data.py` and `python scripts/train.py` first."
            )
        classifier = TicketClassifier.load(settings.model_path)
    rules_data = yaml.safe_load(settings.rules_path.read_text(encoding="utf-8")) or {}
    rules = RulesEngine.from_dict(rules_data)
    teams = TeamsConfig.from_yaml(settings.teams_path)
    with factory() as session:
        sync_agents(session, teams)
        session.commit()
    if llm is None:
        llm = make_llm(settings.llm_provider, settings.llm_api_key, settings.llm_model, settings.llm_base_url)
    embedder = None
    if settings.use_embeddings:
        from .embeddings import get_embedder

        embedder = get_embedder()
    return TriageService(
        session_factory=factory,
        classifier=classifier,
        rules=rules,
        teams=teams,
        notifier=notifier or Notifier(max_attempts=settings.webhook_max_attempts, backoff_seconds=settings.webhook_backoff_seconds),
        webhook_urls=settings.webhook_urls,
        llm=llm,
        llm_fallback_below=float(rules_data.get("llm_fallback_below", 0.5)),
        dedup_threshold=settings.dedup_threshold,
        semantic_threshold=settings.semantic_threshold,
        embedder=embedder,
        broadcaster=Broadcaster(),
        config_hashes={"rules_sha256": file_sha256(settings.rules_path), "teams_sha256": file_sha256(settings.teams_path)},
    )


def create_app(
    settings: Settings | None = None,
    classifier: TicketClassifier | None = None,
    notifier: Notifier | None = None,
    llm: LLMClassifier | None = None,
    background_sla: bool = True,
) -> FastAPI:
    settings = settings or get_settings()
    service = build_service(settings, classifier, notifier, llm)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        service.broadcaster.attach(asyncio.get_running_loop())
        task = None
        if background_sla and settings.sla_sweep_seconds > 0:
            task = asyncio.create_task(_sla_loop(service, settings.sla_sweep_seconds))
        yield
        if task:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="Triage", version="0.1.0", lifespan=lifespan)
    app.state.service = service
    app.state.settings = settings
    app.include_router(api)

    @app.websocket("/ws")
    async def live(ws: WebSocket) -> None:
        await ws.accept()
        b = service.broadcaster
        if b.loop is None:
            b.attach(asyncio.get_running_loop())
        q = b.subscribe()
        try:
            await ws.send_json({"type": "hello", "model_version": service.classifier.version})
            while True:
                await ws.send_text(await q.get())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            b.unsubscribe(q)

    from .web.views import router as web_router, STATIC_DIR

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.include_router(web_router)
    return app


async def _sla_loop(service: TriageService, every: int) -> None:
    def sweep_once() -> None:
        with service.session_factory() as session:
            _, ids = service.sweep_sla(session)
            session.commit()
        service.deliver(ids)

    while True:
        try:
            await asyncio.to_thread(sweep_once)
        except Exception:
            log.exception("SLA sweep failed")
        await asyncio.sleep(every)
