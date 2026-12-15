
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import getaddresses, parseaddr

_REPLY_HEADERS = [
    re.compile(r"^\s*On .{0,200}wrote:\s*$", re.I),
    re.compile(r"^\s*-{2,}\s*(?:Original|Forwarded) Message\s*-{2,}\s*$", re.I),
    re.compile(r"^\s*_{10,}\s*$"),
    re.compile(r"^\s*Am .{0,200}schrieb .{0,100}:\s*$", re.I),
    re.compile(r"^\s*Le .{0,200}a écrit\s*:\s*$", re.I),
]
_WRAPPED_ON = re.compile(r"^\s*On .{0,160}$")
_OUTLOOK_FROM = re.compile(r"^\s*From:\s.+$", re.I)

_SIGNATURE_DELIM = re.compile(r"^-- ?$")
_MOBILE_SIGS = re.compile(r"^\s*(?:Sent from my \w+|Sent from (?:Mail|Outlook) for \w+|Get Outlook for \w+)", re.I)
_SIGN_OFFS = re.compile(
    r"^\s*(?:best(?: regards)?|kind regards|regards|warm regards|many thanks|thanks(?: again)?|thank you|cheers|sincerely|br|best wishes|mit freundlichen grüßen|viele grüße)[,.!]?\s*$",
    re.I,
)


@dataclass
class ParsedEmail:
    subject: str
    body: str
    sender: str | None
    sender_name: str | None
    to: list[str]
    message_id: str | None
    in_reply_to: str | None
    references: list[str]
    attachments: list[str] = field(default_factory=list)
    raw_body: str = ""

    @property
    def thread_ids(self) -> list[str]:
        ids = list(self.references)
        if self.in_reply_to and self.in_reply_to not in ids:
            ids.append(self.in_reply_to)
        return ids


def html_to_text(markup: str) -> str:
    markup = re.sub(r"(?is)<(script|style|head)[^>]*>.*?</\1>", "", markup)
    markup = re.sub(r"(?is)<blockquote[^>]*>.*?</blockquote>", "", markup)
    markup = re.sub(r"(?i)<br\s*/?>", "\n", markup)
    markup = re.sub(r"(?i)</(p|div|li|tr|h[1-6])>", "\n", markup)
    markup = re.sub(r"(?i)<li[^>]*>", "- ", markup)
    markup = re.sub(r"<[^>]+>", "", markup)
    text = html.unescape(markup)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n\s*\n+", "\n\n", text).strip()


def strip_quoted_reply(text: str) -> str:
    lines = text.splitlines()
    cut = len(lines)
    for i, line in enumerate(lines):
        if line.lstrip().startswith(">"):
            rest = [ln for ln in lines[i:] if ln.strip()]
            if all(ln.lstrip().startswith(">") for ln in rest):
                cut = i
                break
            continue
        if any(p.match(line) for p in _REPLY_HEADERS):
            cut = i
            break
        if _WRAPPED_ON.match(line) and i + 1 < len(lines) and lines[i + 1].strip().endswith("wrote:"):
            cut = i
            break
        if _OUTLOOK_FROM.match(line):
            window = "\n".join(lines[i + 1 : i + 5])
            if re.search(r"^\s*(?:Sent|Date):", window, re.I | re.M):
                cut = i
                break
    kept = lines[:cut]
    kept = [ln for ln in kept if not ln.lstrip().startswith(">")]
    return "\n".join(kept).rstrip()


def strip_signature(text: str) -> str:
    lines = text.rstrip().splitlines()
    for i, line in enumerate(lines):
        if _SIGNATURE_DELIM.match(line) or _MOBILE_SIGS.match(line):
            return "\n".join(lines[:i]).rstrip()
    tail_start = max(0, len(lines) - 8)
    for i in range(len(lines) - 1, tail_start - 1, -1):
        if _SIGN_OFFS.match(lines[i]):
            after = [ln for ln in lines[i + 1 :] if ln.strip()]
            if len(after) <= 5 and all(len(ln) <= 60 for ln in after):
                return "\n".join(lines[:i]).rstrip()
    return text.rstrip()


def clean_body(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = strip_quoted_reply(text)
    text = strip_signature(text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _get_body(msg: EmailMessage) -> tuple[str, list[str]]:
    attachments: list[str] = []
    plain: str | None = None
    markup: str | None = None
    for part in msg.walk():
        if part.is_multipart():
            continue
        disposition = (part.get_content_disposition() or "").lower()
        filename = part.get_filename()
        if disposition == "attachment" or (filename and disposition != "inline"):
            attachments.append(filename or "unnamed")
            continue
        ctype = part.get_content_type()
        try:
            content = part.get_content()
        except (LookupError, ValueError):
            payload = part.get_payload(decode=True) or b""
            content = payload.decode("utf-8", errors="replace")
        if not isinstance(content, str):
            continue
        if ctype == "text/plain" and plain is None:
            plain = content
        elif ctype == "text/html" and markup is None:
            markup = content
    if plain is not None and plain.strip():
        return plain, attachments
    if markup is not None:
        return html_to_text(markup), attachments
    return "", attachments


def _clean_subject(subject: str) -> str:
    subject = re.sub(r"\s+", " ", subject or "").strip()
    return re.sub(r"^(?:(?:re|fw|fwd|aw|wg|sv)\s*(?:\[\d+\])?\s*:\s*)+", "", subject, flags=re.I).strip()


def _ids(value: str | None) -> list[str]:
    return re.findall(r"<[^<>\s]+>", value or "")


def parse_email(raw: bytes | str) -> ParsedEmail:
    if isinstance(raw, str):
        raw = raw.encode("utf-8", errors="replace")
    msg = BytesParser(policy=policy.default).parsebytes(raw)
    assert isinstance(msg, EmailMessage)
    raw_body, attachments = _get_body(msg)
    name, addr = parseaddr(str(msg.get("From", "")))
    in_reply_to = _ids(msg.get("In-Reply-To"))
    message_ids = _ids(msg.get("Message-ID"))
    return ParsedEmail(
        subject=_clean_subject(str(msg.get("Subject", ""))),
        body=clean_body(raw_body),
        sender=addr.lower() or None,
        sender_name=name or None,
        to=[a.lower() for _, a in getaddresses([str(v) for v in msg.get_all("To", [])]) if a],
        message_id=message_ids[0] if message_ids else None,
        in_reply_to=in_reply_to[0] if in_reply_to else None,
        references=_ids(msg.get("References")),
        attachments=attachments,
        raw_body=raw_body,
    )
