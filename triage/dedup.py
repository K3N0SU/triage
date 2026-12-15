
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

_NOISE = re.compile(r"\b(?:hi|hello|dear|team|support|thanks|thank you|regards|please)\b", re.I)

LEXICAL_THRESHOLD = 0.6
SEMANTIC_THRESHOLD = 0.7


@dataclass
class DuplicateMatch:
    ticket_id: int
    score: float
    lexical: float
    semantic: float | None
    method: str


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+", " url ", text)
    text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", " email ", text)
    text = re.sub(r"\b\d+\b", " ", text)
    text = _NOISE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def lexical_similarity(queries: Sequence[str], corpus: Sequence[str]) -> np.ndarray:
    q = [normalize(t) for t in queries]
    c = [normalize(t) for t in corpus]
    docs = c + q
    if not any(docs):
        return np.zeros((len(q), len(c)))
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    try:
        W = word.fit_transform(docs)
    except ValueError:
        return np.zeros((len(q), len(c)))
    C = char.fit_transform(docs)
    n = len(c)
    return 0.5 * linear_kernel(W[n:], W[:n]) + 0.5 * linear_kernel(C[n:], C[:n])


def find_duplicates(
    text: str,
    candidates: Sequence[tuple[int, str]],
    threshold: float = LEXICAL_THRESHOLD,
    limit: int = 5,
    embeddings: tuple[np.ndarray, np.ndarray] | None = None,
    semantic_threshold: float = SEMANTIC_THRESHOLD,
) -> list[DuplicateMatch]:
    if not candidates or not text.strip() or not normalize(text):
        return []
    lex = lexical_similarity([text], [t for _, t in candidates])[0]
    sem = embeddings[1] @ embeddings[0] if embeddings is not None else None
    out: list[DuplicateMatch] = []
    for i, (tid, _) in enumerate(candidates):
        s = float(sem[i]) if sem is not None else None
        if lex[i] >= threshold:
            out.append(DuplicateMatch(tid, round(float(lex[i]), 4), round(float(lex[i]), 4), s and round(s, 4), "lexical"))
        elif s is not None and s >= semantic_threshold:
            out.append(DuplicateMatch(tid, round(s, 4), round(float(lex[i]), 4), round(s, 4), "semantic"))
    out.sort(key=lambda m: -m.score)
    return out[:limit]


def cluster(
    texts: Sequence[str],
    embeddings: np.ndarray | None = None,
    threshold: float = LEXICAL_THRESHOLD,
    semantic_threshold: float = SEMANTIC_THRESHOLD,
) -> list[list[int]]:
    n = len(texts)
    if n < 2:
        return []
    lex = lexical_similarity(texts, texts)
    adj = lex >= threshold
    if embeddings is not None:
        adj |= (embeddings @ embeddings.T) >= semantic_threshold
    np.fill_diagonal(adj, False)
    _, labels = connected_components(sp.csr_matrix(adj), directed=False)
    groups: dict[int, list[int]] = {}
    for i, lab in enumerate(labels):
        groups.setdefault(int(lab), []).append(i)
    return sorted((g for g in groups.values() if len(g) > 1), key=lambda g: (-len(g), g[0]))
