
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

DEFAULT_PRODUCT_AREAS: dict[str, list[str]] = {
    "authentication": ["login", "log in", "sign in", "password", "2fa", "mfa", "sso", "saml", "oauth", "locked out", "session expired"],
    "billing": ["invoice", "charge", "charged", "refund", "billing", "subscription", "payment", "credit card", "receipt", "pricing"],
    "api": ["api", "endpoint", "rate limit", "webhook", "sdk", "rest", "graphql", "status code", "token"],
    "mobile app": ["ios", "android", "mobile app", "iphone", "ipad", "app store", "play store"],
    "data and sync": ["sync", "export", "import", "csv", "backup", "database", "data loss", "migration", "restore"],
    "performance": ["slow", "latency", "timeout", "timed out", "lag", "performance", "high cpu", "memory leak"],
    "integrations": ["slack", "jira", "salesforce", "zapier", "integration", "plugin", "extension", "github"],
    "infrastructure": ["server", "outage", "downtime", "vpn", "network", "dns", "firewall", "cloud", "aws", "azure", "kubernetes"],
    "hardware": ["printer", "laptop", "monitor", "keyboard", "device", "router", "hardware", "battery"],
    "account": ["account", "profile", "email address", "username", "deactivate", "delete my account"],
    "orders and shipping": ["order", "shipping", "delivery", "tracking", "return", "exchange", "warranty"],
}

_ERROR_PATTERNS = [
    re.compile(r"\b(?:[A-Za-z_][\w.]*?(?:Error|Exception|Fault))\b(?::[^\n]{0,200})?"),
    re.compile(r"\b(?:ERR|E)_[A-Z0-9_]{3,}\b"),
    re.compile(r"\b(?:error|err)\s*(?:code)?\s*[:#]?\s*(?:0x[0-9a-fA-F]+|\d{3,})\b", re.I),
    re.compile(r"\b(?:HTTP\s*)?[45]\d{2}\s+(?:Bad Request|Unauthorized|Forbidden|Not Found|Conflict|Too Many Requests|Internal Server Error|Bad Gateway|Service Unavailable|Gateway Timeout)\b", re.I),
    re.compile(r"\b(?:segmentation fault|panic:[^\n]{0,160}|fatal:[^\n]{0,160}|core dumped)", re.I),
    re.compile(r"""(?:error message|error says|error reads|getting the error|shows? (?:an |the )?error)\s*[:\-]?\s*["“']([^"”'\n]{4,200})["”']""", re.I),
]

_TRACE_START = re.compile(
    r"^(?:Traceback \(most recent call last\):|Exception in thread .*|\s*at [\w$.<>]+\(.*\)\s*$|\s*at .+ \(.+:\d+:\d+\)\s*$|goroutine \d+ \[.*\]:)"
)
_TRACE_LINE = re.compile(
    r"^(?:\s+File \".*\", line \d+.*|\s{2,}\S.*|\s*at .+|\s*Caused by: .+|\s*\.\.\. \d+ more|[\w.]+(?:Error|Exception)(?::.*)?|goroutine .*|\S+\.go:\d+.*)$"
)

_VERSION = re.compile(
    r"(?:(?P<name>\b[A-Za-z][\w.+-]{1,30})\s+)?(?:version\s+|ver\.?\s*|v)?(?P<ver>(?<![\d.])\d+\.\d+(?:\.\d+){0,2}(?:[-+][0-9A-Za-z.]+)?\b)",
    re.I,
)
_VERSION_STOP_NAMES = {
    "version", "ver", "v", "is", "to", "from", "on", "of", "and", "the", "with", "about", "costs", "cost",
    "paid", "pay", "us", "usd", "eur", "for", "at", "in", "by", "only", "over", "under", "than", "around", "approx",
    "after", "install", "installed", "installing", "update", "updated", "updating", "upgrade", "upgraded", "since",
    "before", "using", "running", "new", "old", "latest", "to", "into", "back", "release", "build",
}
_OS_NAMES = {"windows", "macos", "ios", "ipados", "android", "ubuntu", "debian", "fedora", "linux", "x"}
_VERSION_CONTEXT = re.compile(r"(?:version|ver\.?|v)\s*$", re.I)

_OS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Windows", re.compile(r"\bWindows\s*(?:11|10|8\.1|8|7|Server\s*\d{4})?\b", re.I)),
    ("macOS", re.compile(r"\b(?:macOS|Mac OS X|OS X)\s*(?:\d+(?:\.\d+)*|Sonoma|Ventura|Monterey|Big Sur|Sequoia|Tahoe)?", re.I)),
    ("iOS", re.compile(r"\biOS\s*\d+(?:\.\d+)*\b|\biOS\b")),
    ("iPadOS", re.compile(r"\biPadOS\s*\d*(?:\.\d+)*", re.I)),
    ("Android", re.compile(r"\bAndroid\s*\d*(?:\.\d+)*\b", re.I)),
    ("Ubuntu", re.compile(r"\bUbuntu\s*\d*(?:\.\d+)*(?:\s*LTS)?\b", re.I)),
    ("Debian", re.compile(r"\bDebian\s*\d*\b", re.I)),
    ("Fedora", re.compile(r"\bFedora\s*\d*\b", re.I)),
    ("ChromeOS", re.compile(r"\bChrome\s?OS\b", re.I)),
    ("Linux", re.compile(r"\bLinux\b", re.I)),
]

_STEPS_HEADER = re.compile(
    r"^\s*(?:#+\s*)?[*_]{0,2}(?:steps to reproduce|steps to repro|repro steps|reproduction steps|how to reproduce|to reproduce)\s*:?\s*[*_]{0,2}\s*:?\s*$",
    re.I,
)
_STEP_LINE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+(.+)$")
_SECTION_HEADER = re.compile(r"^\s*(?:#+\s*\S|(?:expected|actual|environment|additional|logs?|screenshots?)\b.*:?\s*$)", re.I)

_NEGATIVE = {
    "angry": 2, "furious": 3, "unacceptable": 3, "terrible": 2, "awful": 2, "horrible": 2, "frustrated": 2,
    "frustrating": 2, "annoyed": 1, "annoying": 1, "disappointed": 2, "disappointing": 2, "worst": 3,
    "useless": 2, "ridiculous": 2, "broken": 1, "urgent": 1, "urgently": 1, "asap": 1, "immediately": 1,
    "cancel": 1, "refund": 1, "lawyer": 3, "complaint": 2, "still": 1, "again": 1, "never": 1,
    "fed up": 3, "waste": 2, "lost": 1, "crash": 1, "crashes": 1, "nobody": 1, "unhappy": 2,
}
_POSITIVE = {
    "thanks": 1, "thank you": 1, "appreciate": 1, "great": 1, "love": 2, "excellent": 2, "happy": 1,
    "helpful": 1, "awesome": 2, "pleased": 1, "glad": 1, "wonderful": 2,
}
_NEGATORS = re.compile(r"\b(?:not|no|never|n't)\s+$", re.I)


@dataclass
class Sentiment:
    label: str
    score: float
    cues: list[str] = field(default_factory=list)


@dataclass
class Extracted:
    product_area: str | None
    product_area_scores: dict[str, int]
    error_messages: list[str]
    stack_traces: list[str]
    versions: list[str]
    operating_systems: list[str]
    reproduction_steps: list[str]
    sentiment: Sentiment

    def to_dict(self) -> dict:
        return asdict(self)


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        key = it.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(it.strip())
    return out


def _keyword_hits(text_lower: str, keyword: str) -> int:
    return len(re.findall(r"(?<![\w])" + re.escape(keyword.lower()) + r"(?![\w])", text_lower))


def detect_product_area(text: str, areas: dict[str, list[str]] | None = None) -> tuple[str | None, dict[str, int]]:
    areas = areas or DEFAULT_PRODUCT_AREAS
    low = text.lower()
    scores = {area: sum(_keyword_hits(low, kw) for kw in kws) for area, kws in areas.items()}
    scores = {a: s for a, s in scores.items() if s > 0}
    if not scores:
        return None, {}
    best = max(scores.items(), key=lambda kv: (kv[1], -list(areas).index(kv[0])))
    return best[0], dict(sorted(scores.items(), key=lambda kv: -kv[1]))


def extract_stack_traces(text: str) -> list[str]:
    lines = text.splitlines()
    traces: list[str] = []
    i = 0
    while i < len(lines):
        if _TRACE_START.match(lines[i]):
            block = [lines[i]]
            j = i + 1
            while j < len(lines) and lines[j].strip() and _TRACE_LINE.match(lines[j]):
                block.append(lines[j])
                j += 1
            if len(block) >= 2:
                traces.append("\n".join(block).rstrip())
                i = j
                continue
        i += 1
    return traces


def extract_errors(text: str) -> list[str]:
    found: list[str] = []
    for pat in _ERROR_PATTERNS:
        for m in pat.finditer(text):
            val = m.group(1) if pat.groups else m.group(0)
            val = val.strip().rstrip(".,;")
            if len(val) >= 4:
                found.append(val)
    found = _dedupe(found)
    return [f for f in found if not any(f != g and f.lower() in g.lower() for g in found)][:10]


def extract_versions(text: str) -> list[str]:
    out: list[tuple[str, str | None]] = []
    for m in _VERSION.finditer(text):
        ver = m.group("ver")
        name = m.group("name")
        prefix = text[max(0, m.start("ver") - 12) : m.start("ver")]
        has_context = bool(_VERSION_CONTEXT.search(prefix)) or ver.count(".") >= 2
        if re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", ver):
            continue
        if name and name.lower() in _VERSION_STOP_NAMES:
            name = None
        if name and name.lower() in _OS_NAMES:
            continue
        if not has_context and not (name and name[0].isupper()):
            continue
        out.append((ver, name))
    merged: dict[str, str | None] = {}
    for ver, name in out:
        if ver not in merged or (merged[ver] is None and name):
            merged[ver] = name
    return [f"{n} {v}" if n else v for v, n in merged.items()][:10]


def extract_operating_systems(text: str) -> list[str]:
    found: list[str] = []
    for family, pat in _OS_PATTERNS:
        for m in pat.finditer(text):
            found.append(re.sub(r"\s+", " ", m.group(0)).strip())
    found = _dedupe(found)
    return [f for f in found if not any(f != g and g.lower().startswith(f.lower()) for g in found)]


def extract_reproduction_steps(text: str) -> list[str]:
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        if _STEPS_HEADER.match(line):
            steps: list[str] = []
            for nxt in lines[idx + 1 :]:
                if not nxt.strip():
                    if steps:
                        break
                    continue
                m = _STEP_LINE.match(nxt)
                if m:
                    steps.append(m.group(1).strip())
                elif _SECTION_HEADER.match(nxt) and steps:
                    break
                elif not steps:
                    steps.append(nxt.strip())
                else:
                    break
            if steps:
                return steps
    numbered = [m.group(1).strip() for m in (re.match(r"^\s*\d+[.)]\s+(.+)$", ln) for ln in lines) if m]
    return numbered if len(numbered) >= 2 else []


def analyze_sentiment(text: str) -> Sentiment:
    low = text.lower()
    score = 0.0
    cues: list[str] = []
    for lexicon, sign in ((_NEGATIVE, -1), (_POSITIVE, 1)):
        for word, weight in lexicon.items():
            for m in re.finditer(r"(?<![\w])" + re.escape(word) + r"(?![\w])", low):
                negated = bool(_NEGATORS.search(low[max(0, m.start() - 8) : m.start()]))
                s = sign * weight * (-1 if negated else 1)
                score += s
                cues.append(("not " if negated else "") + word)
    exclaim = min(text.count("!"), 5)
    caps = len(re.findall(r"\b[A-Z]{4,}\b", text))
    score -= 0.5 * exclaim + 0.5 * min(caps, 4)
    norm = max(-1.0, min(1.0, score / 6.0))
    label = "negative" if norm <= -0.25 else "positive" if norm >= 0.25 else "neutral"
    return Sentiment(label=label, score=round(norm, 3), cues=_dedupe(cues)[:8])


def extract(text: str, product_areas: dict[str, list[str]] | None = None) -> Extracted:
    traces = extract_stack_traces(text)
    prose = text
    for tr in traces:
        prose = prose.replace(tr, " ")
    area, scores = detect_product_area(prose, product_areas)
    return Extracted(
        product_area=area,
        product_area_scores=scores,
        error_messages=extract_errors(text),
        stack_traces=traces,
        versions=extract_versions(text),
        operating_systems=extract_operating_systems(text),
        reproduction_steps=extract_reproduction_steps(text),
        sentiment=analyze_sentiment(text),
    )
