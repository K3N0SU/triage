
from __future__ import annotations

import re

STOPWORDS: dict[str, set[str]] = {
    "en": set("the and to of a in is it that for on with this you not be are have i my was but can we please our your from at as".split()),
    "de": set("der die das und ist nicht ich ein eine zu mit den sie es auf für von dem bitte wir unser ihr sich auch bei wie wenn mein meine".split()),
    "fr": set("le la les et est pas je un une de des du en que pour avec sur nous vous il ce merci mon ma mes dans bonjour".split()),
    "es": set("el la los las y es no yo un una de del en que para con por nosotros usted se mi mis gracias hola pero como".split()),
    "pt": set("o a os as e é não eu um uma de do da em que para com por nós você se meu minha obrigado olá mas como".split()),
}
_TOKEN = re.compile(r"[a-zà-ÿß]+", re.I)


def detect_language(text: str, min_tokens: int = 4) -> tuple[str, float]:
    tokens = [t.lower() for t in _TOKEN.findall(text)]
    if len(tokens) < min_tokens:
        return "unknown", 0.0
    scores = {lang: sum(t in words for t in tokens) / len(tokens) for lang, words in STOPWORDS.items()}
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    (best, s1), (_, s2) = ranked[0], ranked[1]
    if s1 < 0.05:
        return "unknown", 0.0
    confidence = (s1 - s2) / s1
    return best, round(confidence, 3)
