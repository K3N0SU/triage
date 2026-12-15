
from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sqlalchemy import select

import demo_tickets as demo
from triage.app import build_service
from triage.config import get_settings
from triage.db import Ticket, utcnow
from triage.parsing.email_parser import parse_email
from triage.parsing.github import issue_from_payload
from triage.service import TicketIn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="delete the SQLite database first")
    args = ap.parse_args()
    settings = get_settings()
    if args.reset and settings.database_url.startswith("sqlite:///"):
        db = Path(settings.database_url.removeprefix("sqlite:///"))
        for suffix in ("", "-wal", "-shm"):
            Path(str(db) + suffix).unlink(missing_ok=True)

    service = build_service(settings)
    now = utcnow()
    items: list[tuple[float, TicketIn]] = []
    for t in demo.API_TICKETS:
        items.append((t["hours_ago"], TicketIn(subject=t["subject"], body=t["body"], source="api", requester=t["requester"])))
    for e in demo.EMAILS:
        p = parse_email(e["raw"])
        items.append((e["hours_ago"], TicketIn(subject=p.subject, body=p.body, source="email", requester=p.sender,
                                               message_id=p.message_id, thread_ids=p.thread_ids,
                                               metadata={"attachments": p.attachments, "sender_name": p.sender_name})))
    for g in demo.GITHUB_ISSUES:
        payload = {
            "action": "opened",
            "issue": {"number": g["number"], "title": g["title"], "body": g["body"], "user": {"login": g["user"]},
                      "labels": [{"name": n} for n in g["labels"]],
                      "html_url": f"https://github.com/northwind/desktop/issues/{g['number']}"},
            "repository": {"full_name": "northwind/desktop"},
        }
        i = issue_from_payload(payload)
        items.append((g["hours_ago"], TicketIn(subject=i.subject, body=i.body, source="github", requester=i.requester,
                                               external_id=i.external_id, labels=i.labels,
                                               metadata={"url": i.url, "repository": i.repository})))

    items.sort(key=lambda x: -x[0])
    with service.session_factory() as session:
        for hours_ago, data in items:
            data.created_at = now - timedelta(hours=hours_ago)
            r = service.ingest(session, data)
            t = r.ticket
            for ev in t.events:
                ev.created_at = data.created_at
            print(f"#{t.id:<3} {t.status:6} {t.priority} {t.team:32.32} {t.subject[:60]}")
        reply = parse_email(demo.EMAIL_REPLY)
        r = service.ingest(session, TicketIn(subject=reply.subject, body=reply.body, source="email",
                                             requester=reply.sender, message_id=reply.message_id,
                                             thread_ids=reply.thread_ids))
        print(f"reply attached to #{r.ticket.id} (created={r.created})")

        def find(prefix: str) -> Ticket:
            return session.scalars(select(Ticket).where(Ticket.subject.startswith(prefix)).order_by(Ticket.id)).first()

        for o in demo.OVERRIDES:
            t = find(o["subject"])
            service.override(session, t, team=o["team"], priority=o["priority"], category=o["category"],
                             actor="Grace Liu", note=o["note"])
        for s in demo.RESOLVE:
            service.set_status(session, find(s), "resolved", actor="Hannah Weiss")
        for s in demo.RESPONDED:
            service.record_response(session, find(s), actor="Noah Fischer")
        breached, _ = service.sweep_sla(session)
        print(f"SLA sweep: {len(breached)} breached")
        session.commit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
