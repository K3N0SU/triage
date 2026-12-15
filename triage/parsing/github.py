
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Any


def compute_signature(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


def verify_signature(secret: str | None, body: bytes, header: str | None) -> bool:
    if not secret or not header or not header.startswith("sha256="):
        return False
    return hmac.compare_digest(compute_signature(secret, body), header.strip())


@dataclass
class GitHubIssue:
    external_id: str
    subject: str
    body: str
    requester: str | None
    url: str | None
    labels: list[str]
    repository: str | None


def issue_from_payload(payload: dict[str, Any]) -> GitHubIssue:
    issue = payload.get("issue") or {}
    repo = (payload.get("repository") or {}).get("full_name")
    number = issue.get("number")
    return GitHubIssue(
        external_id=f"{repo}#{number}" if repo else str(issue.get("id", number)),
        subject=str(issue.get("title") or "").strip() or "(no title)",
        body=str(issue.get("body") or "").replace("\r\n", "\n").strip(),
        requester=(issue.get("user") or {}).get("login"),
        url=issue.get("html_url"),
        labels=[str(lab.get("name")) for lab in issue.get("labels") or [] if isinstance(lab, dict)],
        repository=repo,
    )
