
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import Agent, Ticket, TrainingExample, WebhookDelivery, utcnow
from ..service import TriageService

HERE = Path(__file__).resolve().parent
STATIC_DIR = HERE / "static"
templates = Jinja2Templates(directory=HERE / "templates")

router = APIRouter(include_in_schema=False)


def _session(request: Request):
    from ..app import get_session

    yield from get_session(request)


def _service(request: Request) -> TriageService:
    return request.app.state.service


def _duration(seconds: float) -> str:
    seconds = abs(int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes}m"
    hours, minutes = divmod(minutes, 60)
    if hours < 48:
        return f"{hours}h {minutes:02d}m" if minutes else f"{hours}h"
    return f"{hours // 24}d {hours % 24}h"


def reltime(dt: datetime | None) -> str:
    if dt is None:
        return "-"
    delta = (utcnow() - dt).total_seconds()
    return "just now" if 0 <= delta < 45 else (f"{_duration(delta)} ago" if delta > 0 else f"in {_duration(delta)}")


def sla_state(t: Ticket) -> dict:
    if t.status == "resolved":
        return {"label": "resolved", "cls": "muted"}
    if t.first_response_at is not None:
        return {"label": "responded", "cls": "ok"}
    if t.sla_due_at is None:
        return {"label": "-", "cls": "muted"}
    left = (t.sla_due_at - utcnow()).total_seconds()
    if left < 0 or t.sla_breached:
        return {"label": f"breached {_duration(left)} ago", "cls": "bad"}
    if left < 3600:
        return {"label": f"{_duration(left)} left", "cls": "warn"}
    return {"label": f"{_duration(left)} left", "cls": "ok"}


def initials(name: str | None) -> str:
    if not name:
        return "?"
    parts = name.split()
    return (parts[0][0] + (parts[-1][0] if len(parts) > 1 else "")).upper()


def slug(team: str | None) -> str:
    return (team or "none").lower().replace(" ", "-")


templates.env.filters.update(reltime=reltime, initials=initials, slug=slug, duration=_duration)
templates.env.globals.update(sla_state=sla_state)


def _sidebar(session: Session, service: TriageService) -> dict:
    from ..app import queue_counts

    counts = queue_counts(session, service)
    review_total = sum(q.review for q in counts)
    return {"queues": counts, "review_total": review_total}


def _render(request: Request, name: str, session: Session, service: TriageService, **ctx) -> HTMLResponse:
    ctx.update(_sidebar(session, service))
    ctx.setdefault("active", "")
    ctx["model_version"] = service.classifier.version
    return templates.TemplateResponse(request, name, ctx)


@router.get("/", response_class=HTMLResponse)
def overview(request: Request, session: Session = Depends(_session), service: TriageService = Depends(_service)):
    open_q = select(func.count()).select_from(Ticket).where(Ticket.status.in_(("open", "review")))
    stats = {
        "open": session.scalar(open_q.where(Ticket.status == "open")) or 0,
        "review": session.scalar(open_q.where(Ticket.status == "review")) or 0,
        "breached": session.scalar(open_q.where(Ticket.sla_breached.is_(True))) or 0,
        "p1": session.scalar(open_q.where(Ticket.priority == "P1")) or 0,
        "duplicates": session.scalar(select(func.count()).select_from(Ticket).where(Ticket.duplicate_of_id.is_not(None))) or 0,
        "overrides": session.scalar(select(func.count()).select_from(TrainingExample)) or 0,
        "auto_routed": session.scalar(
            select(func.count()).select_from(Ticket).where(Ticket.overridden.is_(False), Ticket.status != "review")
        ) or 0,
        "total": session.scalar(select(func.count()).select_from(Ticket)) or 0,
    }
    sources = dict(session.execute(select(Ticket.source, func.count()).group_by(Ticket.source)).all())
    recent = list(session.scalars(select(Ticket).order_by(Ticket.created_at.desc()).limit(8)))
    members = {}
    for a in session.scalars(select(Agent).where(Agent.active.is_(True))):
        members.setdefault(a.team, []).append(a.name)
    webhooks = dict(session.execute(select(WebhookDelivery.status, func.count()).group_by(WebhookDelivery.status)).all())
    return _render(
        request, "overview.html", session, service,
        active="overview", stats=stats, recent=recent, members=members, sources=sources,
        strategies={n: t.strategy for n, t in service.teams.teams.items()}, webhooks=webhooks,
    )


@router.get("/queues/at-risk", response_class=HTMLResponse, name="at_risk")
def at_risk(request: Request, session: Session = Depends(_session), service: TriageService = Depends(_service)):
    from ..sla_risk import assess

    risks = assess(session)
    order = sorted(risks.values(), key=lambda r: (-r.risk, r.minutes_left))
    tickets = {t.id: t for t in session.scalars(select(Ticket).where(Ticket.id.in_(list(risks))))}
    rows = [(tickets[r.ticket_id], r) for r in order if r.level != "low"]
    return _render(request, "at_risk.html", session, service, active="at-risk", rows=rows,
                   low=sum(1 for r in order if r.level == "low"))


@router.get("/label", response_class=HTMLResponse)
def label_next(request: Request, session: Session = Depends(_session), service: TriageService = Depends(_service)):
    from ..monitoring import label_queue

    rows = label_queue(session, 40)
    return _render(request, "label.html", session, service, active="label", rows=rows)


@router.get("/clusters", response_class=HTMLResponse)
def clusters_page(request: Request, session: Session = Depends(_session), service: TriageService = Depends(_service)):
    from ..app import open_clusters

    return _render(request, "clusters.html", session, service, active="clusters",
                   clusters=open_clusters(session, service), semantic=service.embedder is not None,
                   lex=service.dedup_threshold, sem=service.semantic_threshold)


@router.get("/insights", response_class=HTMLResponse)
def insights(request: Request, days: int = 7, session: Session = Depends(_session),
             service: TriageService = Depends(_service)):
    from ..monitoring import JS_ALERT, PSI_ALERT, drift_report

    days = max(1, min(days, 365))
    rep = drift_report(session, service.classifier.metadata, days)
    metrics = (service.classifier.metadata or {}).get("metrics", {})
    info = (service.classifier.metadata or {}).get("info", {})
    return _render(request, "insights.html", session, service, active="insights", rep=rep, metrics=metrics,
                   info=info, days=days, js_alert=JS_ALERT, psi_alert=PSI_ALERT)


@router.get("/audit", response_class=HTMLResponse)
def audit_page(request: Request, session: Session = Depends(_session), service: TriageService = Depends(_service)):
    from ..audit import verify_chain
    from ..db import RoutingDecision

    rows = list(session.scalars(select(RoutingDecision).order_by(RoutingDecision.id.desc()).limit(200)))
    subjects = dict(session.execute(select(Ticket.id, Ticket.subject).where(Ticket.id.in_({r.ticket_id for r in rows}))).all())
    return _render(request, "audit.html", session, service, active="audit", rows=rows, subjects=subjects,
                   chain=verify_chain(session))


@router.get("/queues/{team_slug}", response_class=HTMLResponse)
def queue(team_slug: str, request: Request, show: str = "open", session: Session = Depends(_session),
          service: TriageService = Depends(_service)):
    q = select(Ticket)
    if team_slug == "review":
        title, team = "Needs review", None
        q = q.where(Ticket.status == "review")
    elif team_slug == "all":
        title, team = "All tickets", None
        if show != "all":
            q = q.where(Ticket.status != "resolved")
    else:
        team = next((n for n in service.label_choices()["team"] if slug(n) == team_slug), None)
        if team is None:
            raise HTTPException(404, "unknown team")
        title = team
        q = q.where(Ticket.team == team)
        if show != "all":
            q = q.where(Ticket.status != "resolved")
    priority_order = func.coalesce(Ticket.priority, "P9")
    tickets = list(session.scalars(q.order_by(priority_order, Ticket.sla_due_at).limit(300)))
    tc = service.teams.teams.get(team or "")
    load: dict[str, int] = {}
    if team:
        from ..routing.teams import open_load

        load = open_load(session, team)
    return _render(
        request, "queue.html", session, service,
        active=team_slug, title=title, team=team, tickets=tickets, team_config=tc, load=load, show=show,
    )


@router.get("/tickets/{ticket_id}", response_class=HTMLResponse)
def ticket_detail(ticket_id: int, request: Request, session: Session = Depends(_session),
                  service: TriageService = Depends(_service)):
    t = session.get(Ticket, ticket_id)
    if t is None:
        raise HTTPException(404, "ticket not found")
    duplicates = list(session.scalars(select(Ticket).where(Ticket.duplicate_of_id == t.id).order_by(Ticket.id)))
    from ..db import RoutingDecision

    audit = list(session.scalars(select(RoutingDecision).where(RoutingDecision.ticket_id == t.id).order_by(RoutingDecision.id)))
    choices = service.label_choices()
    return _render(
        request, "ticket.html", session, service,
        active="review" if t.status == "review" else slug(t.team), t=t, duplicates=duplicates, choices=choices, audit=audit,
        team_members={n: tc.members for n, tc in service.teams.teams.items()},
    )


@router.post("/tickets/{ticket_id}/override")
def ticket_override(
    ticket_id: int,
    background: BackgroundTasks,
    team: str = Form(...),
    priority: str = Form(...),
    category: str = Form(...),
    note: str = Form(""),
    session: Session = Depends(_session),
    service: TriageService = Depends(_service),
):
    t = session.get(Ticket, ticket_id)
    if t is None:
        raise HTTPException(404, "ticket not found")
    choices = service.label_choices()
    if team not in choices["team"] or priority not in ("P1", "P2", "P3") or category not in choices["category"]:
        raise HTTPException(422, "invalid choice")
    ids = service.override(session, t, team=team, priority=priority, category=category, actor="dashboard",
                           note=note.strip() or None)
    session.commit()
    if ids:
        background.add_task(service.deliver, ids)
    return RedirectResponse(f"/tickets/{ticket_id}", status_code=303)


@router.post("/tickets/{ticket_id}/status")
def ticket_status(ticket_id: int, status: str = Form(...), session: Session = Depends(_session),
                  service: TriageService = Depends(_service)):
    t = session.get(Ticket, ticket_id)
    if t is None:
        raise HTTPException(404, "ticket not found")
    if status == "responded":
        service.record_response(session, t, actor="dashboard")
    else:
        try:
            service.set_status(session, t, status, actor="dashboard")
        except ValueError as exc:
            raise HTTPException(422, str(exc))
    return RedirectResponse(f"/tickets/{ticket_id}", status_code=303)

