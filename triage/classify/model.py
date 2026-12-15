
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .calibration import ConfidenceCalibrator

HEADS: tuple[str, ...] = ("category", "priority", "team")


def make_logreg(c: float, max_iter: int = 2000) -> LogisticRegression:
    kwargs = {"max_iter": max_iter, "class_weight": "balanced"}
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1.0 / c, **kwargs)
    return LogisticRegression(C=c, **kwargs)


def make_vectorizer(max_features: int = 60000, min_df: int = 2) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=0.6,
        max_features=max_features,
        sublinear_tf=True,
        strip_accents="unicode",
    )


@dataclass
class HeadPrediction:
    label: str
    confidence: float
    raw_confidence: float
    calibrated: bool
    probabilities: dict[str, float]
    top_features: list[tuple[str, float]]
    margin: float


@dataclass
class Prediction:
    heads: dict[str, HeadPrediction]
    model_version: str
    used_embeddings: bool = False

    def label(self, head: str) -> str:
        return self.heads[head].label

    def confidence(self, head: str) -> float:
        return self.heads[head].confidence


@dataclass
class TicketClassifier:
    vectorizer: TfidfVectorizer
    heads: dict[str, LogisticRegression]
    version: str = "unversioned"
    metadata: dict = field(default_factory=dict)
    embed_heads: dict[str, LogisticRegression] = field(default_factory=dict)
    blend: dict[str, float] = field(default_factory=dict)
    calibrators: dict[str, ConfidenceCalibrator] = field(default_factory=dict)

    make_vectorizer = staticmethod(make_vectorizer)

    @classmethod
    def fit(
        cls,
        texts: Sequence[str],
        labels: dict[str, Sequence[str]],
        c_values: dict[str, float] | None = None,
        version: str = "dev",
        max_features: int = 60000,
        min_df: int = 2,
    ) -> "TicketClassifier":
        vec = make_vectorizer(max_features=max_features, min_df=min_df)
        X = vec.fit_transform(texts)
        heads: dict[str, LogisticRegression] = {}
        for head in HEADS:
            clf = make_logreg((c_values or {}).get(head, 4.0))
            clf.fit(X, list(labels[head]))
            heads[head] = clf
        return cls(vectorizer=vec, heads=heads, version=version)


    def tfidf_proba(self, texts: Sequence[str]):
        X = self.vectorizer.transform(texts)
        return X, {h: clf.predict_proba(X) for h, clf in self.heads.items()}

    def blended_proba(self, texts: Sequence[str], embeddings: np.ndarray | None = None):
        X, probas = self.tfidf_proba(texts)
        if not self.embed_heads:
            return X, probas, False
        if embeddings is None:
            from ..embeddings import get_embedder

            embedder = get_embedder()
            if embedder is None:
                return X, probas, False
            embeddings = embedder.encode(list(texts))
        for head, eclf in self.embed_heads.items():
            w = self.blend.get(head, 1.0)
            if w >= 1.0:
                continue
            probas[head] = w * probas[head] + (1.0 - w) * eclf.predict_proba(embeddings)
        return X, probas, True


    def predict(self, text: str, n_features: int = 6) -> Prediction:
        return self.predict_many([text], n_features=n_features)[0]

    def predict_many(self, texts: Iterable[str], n_features: int = 6, embeddings: np.ndarray | None = None) -> list[Prediction]:
        texts = list(texts)
        X, probas, used = self.blended_proba(texts, embeddings)
        names = self.vectorizer.get_feature_names_out()
        calibrated: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for head, p in probas.items():
            cal = self.calibrators.get(head)
            calibrated[head] = cal.transform(p) if cal else (p, p.max(axis=1))
        out: list[Prediction] = []
        for i in range(len(texts)):
            row = X[i]
            heads: dict[str, HeadPrediction] = {}
            for head, clf in self.heads.items():
                raw = probas[head][i]
                scaled, conf = calibrated[head][0][i], calibrated[head][1][i]
                k = int(np.argmax(scaled))
                classes = [str(c) for c in clf.classes_]
                top2 = np.sort(scaled)[-2:] if len(scaled) > 1 else np.array([0.0, scaled[0]])
                heads[head] = HeadPrediction(
                    label=classes[k],
                    confidence=float(conf),
                    raw_confidence=float(raw.max()),
                    calibrated=head in self.calibrators,
                    probabilities={c: round(float(v), 4) for c, v in zip(classes, scaled)},
                    top_features=_top_features(row, clf.coef_, k, names, n_features),
                    margin=float(top2[-1] - top2[-2]),
                )
            out.append(Prediction(heads=heads, model_version=self.version, used_embeddings=used))
        return out

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: str | Path) -> "TicketClassifier":
        obj = joblib.load(path)
        if not isinstance(obj, TicketClassifier):
            raise TypeError(f"{path} does not contain a TicketClassifier")
        for name, default in (("embed_heads", {}), ("blend", {}), ("calibrators", {})):
            if not hasattr(obj, name):
                setattr(obj, name, default)
        return obj


def _top_features(row, coef: np.ndarray, k: int, names: np.ndarray, n: int) -> list[tuple[str, float]]:
    if row.nnz == 0:
        return []
    if coef.shape[0] == 1:
        weights = coef[0] if k == 1 else -coef[0]
    else:
        weights = coef[k]
    idx = row.indices
    contrib = row.data * weights[idx]
    order = np.argsort(-contrib)[:n]
    return [(str(names[idx[j]]), round(float(contrib[j]), 4)) for j in order if contrib[j] > 0]
