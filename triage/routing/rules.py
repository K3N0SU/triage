
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CONDITION_KEYS = {
    "any_keywords", "all_keywords", "none_keywords", "regex", "source", "labels_any",
    "predicted_team", "predicted_category", "predicted_priority", "product_area", "sentiment",
    "has_stack_trace", "team_confidence_below", "category_confidence_below", "priority_confidence_below",
}
ACTION_KEYS = {"team", "priority", "category", "review", "tags"}
PRIORITIES = ("P1", "P2", "P3")


class RuleConfigError(ValueError):
    pass


@dataclass
class Rule:
    name: str
    when: dict[str, Any]
    then: dict[str, Any]
    stop: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        unknown = set(self.when) - CONDITION_KEYS
        if unknown:
            raise RuleConfigError(f"rule '{self.name}': unknown condition(s) {sorted(unknown)}")
        unknown = set(self.then) - ACTION_KEYS
        if unknown:
            raise RuleConfigError(f"rule '{self.name}': unknown action(s) {sorted(unknown)}")
        if not self.when:
            raise RuleConfigError(f"rule '{self.name}': empty 'when' block")
        if "priority" in self.then and self.then["priority"] not in PRIORITIES:
            raise RuleConfigError(f"rule '{self.name}': priority must be one of {PRIORITIES}")
        if "regex" in self.when:
            try:
                re.compile(self.when["regex"])
            except re.error as exc:
                raise RuleConfigError(f"rule '{self.name}': bad regex: {exc}") from exc


@dataclass
class RoutingInput:
    subject: str
    body: str
    source: str
    category: str
    priority: str
    team: str
    confidence: dict[str, float]
    extracted: dict[str, Any] = field(default_factory=dict)
    labels: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return f"{self.subject}\n{self.body}"


@dataclass
class MatchedRule:
    name: str
    description: str
    changes: dict[str, Any]
    evidence: list[str]


@dataclass
class Decision:
    category: str
    priority: str
    team: str
    review: bool
    tags: list[str]
    matched: list[MatchedRule]
    set_by_rule: set[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "priority": self.priority,
            "team": self.team,
            "review": self.review,
            "tags": self.tags,
            "matched_rules": [m.__dict__ for m in self.matched],
            "set_by_rule": sorted(self.set_by_rule),
        }


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple, set)) else [value]


def _find_keyword(text_lower: str, kw: str) -> bool:
    return re.search(r"(?<![\w])" + re.escape(kw.lower()) + r"(?![\w])", text_lower) is not None


class RulesEngine:
    def __init__(self, rules: list[Rule]):
        self.rules = rules

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RulesEngine":
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RulesEngine":
        rules: list[Rule] = []
        names: set[str] = set()
        for raw in data.get("rules") or []:
            if "name" not in raw:
                raise RuleConfigError("every rule needs a name")
            if raw["name"] in names:
                raise RuleConfigError(f"duplicate rule name '{raw['name']}'")
            names.add(raw["name"])
            rules.append(
                Rule(
                    name=raw["name"],
                    when=raw.get("when") or {},
                    then=raw.get("then") or {},
                    stop=bool(raw.get("stop", False)),
                    description=str(raw.get("description", "")).strip(),
                )
            )
        return cls(rules)

    def evaluate(self, inp: RoutingInput) -> Decision:
        d = Decision(
            category=inp.category,
            priority=inp.priority,
            team=inp.team,
            review=False,
            tags=[],
            matched=[],
            set_by_rule=set(),
        )
        text_lower = inp.text.lower()
        for rule in self.rules:
            ok, evidence = self._matches(rule, inp, d, text_lower)
            if not ok:
                continue
            changes: dict[str, Any] = {}
            for key in ("team", "priority", "category"):
                if key in rule.then and getattr(d, key) != rule.then[key]:
                    changes[key] = {"from": getattr(d, key), "to": rule.then[key]}
                    setattr(d, key, rule.then[key])
                if key in rule.then:
                    d.set_by_rule.add(key)
            if rule.then.get("review"):
                d.review = True
                changes["review"] = True
            for tag in _as_list(rule.then.get("tags")):
                if tag not in d.tags:
                    d.tags.append(tag)
            d.matched.append(MatchedRule(rule.name, rule.description, changes, evidence))
            if rule.stop:
                break
        return d

    @staticmethod
    def _matches(rule: Rule, inp: RoutingInput, d: Decision, text_lower: str) -> tuple[bool, list[str]]:
        w = rule.when
        evidence: list[str] = []
        if "any_keywords" in w:
            hits = [kw for kw in _as_list(w["any_keywords"]) if _find_keyword(text_lower, kw)]
            if not hits:
                return False, []
            evidence.append("keywords: " + ", ".join(hits[:5]))
        if "all_keywords" in w:
            kws = _as_list(w["all_keywords"])
            if not all(_find_keyword(text_lower, kw) for kw in kws):
                return False, []
            evidence.append("all keywords: " + ", ".join(kws))
        if "none_keywords" in w:
            if any(_find_keyword(text_lower, kw) for kw in _as_list(w["none_keywords"])):
                return False, []
        if "regex" in w:
            m = re.search(w["regex"], inp.text, re.I | re.M)
            if not m:
                return False, []
            evidence.append(f"pattern matched: {m.group(0)[:60]!r}")
        if "source" in w and inp.source not in _as_list(w["source"]):
            return False, []
        if "labels_any" in w:
            wanted = {str(x).lower() for x in _as_list(w["labels_any"])}
            have = [lab for lab in inp.labels if lab.lower() in wanted]
            if not have:
                return False, []
            evidence.append("labels: " + ", ".join(have))
        for key, attr in (("predicted_team", "team"), ("predicted_category", "category"), ("predicted_priority", "priority")):
            if key in w:
                value = getattr(d, attr)
                if value not in _as_list(w[key]):
                    return False, []
                evidence.append(f"{attr} is {value}")
        if "product_area" in w:
            area = inp.extracted.get("product_area")
            if area not in _as_list(w["product_area"]):
                return False, []
            evidence.append(f"product area is {area}")
        if "sentiment" in w:
            label = (inp.extracted.get("sentiment") or {}).get("label")
            if label not in _as_list(w["sentiment"]):
                return False, []
            evidence.append(f"sentiment is {label}")
        if "has_stack_trace" in w:
            has = bool(inp.extracted.get("stack_traces"))
            if has != bool(w["has_stack_trace"]):
                return False, []
            evidence.append("stack trace present" if has else "no stack trace")
        for key, head in (
            ("team_confidence_below", "team"),
            ("category_confidence_below", "category"),
            ("priority_confidence_below", "priority"),
        ):
            if key in w:
                if head in d.set_by_rule:
                    return False, []
                conf = float(inp.confidence.get(head, 0.0))
                if conf >= float(w[key]):
                    return False, []
                evidence.append(f"{head} confidence {conf:.2f} < {float(w[key]):.2f}")
        return True, evidence
