
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

from ..parsing.language import detect_language
from .calibration import ConfidenceCalibrator, apply_temperature, expected_calibration_error
from .model import HEADS, TicketClassifier, make_logreg, make_vectorizer

PRIORITY_MAP = {"high": "P1", "medium": "P2", "low": "P3"}

C_GRID = (2.0, 4.0, 8.0, 16.0, 32.0)
BLEND_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)

GROUP_THRESHOLD = 0.8

COVERAGE_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)

REVIEW_THRESHOLD = 0.5


def ticket_text(subject, body) -> str:
    subject = "" if subject is None or (isinstance(subject, float) and np.isnan(subject)) else str(subject)
    body = "" if body is None or (isinstance(body, float) and np.isnan(body)) else str(body)
    return f"{subject}\n{body}".strip()


def load_dataset(csv_path: str | Path, languages: tuple[str, ...] | None = ("en",)) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["body"] = df["body"].fillna("").str.replace("\\n", "\n", regex=False)
    df["text"] = [ticket_text(s, b) for s, b in zip(df["subject"], df["body"])]
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset="text")
    df["lang"] = [detect_language(t)[0] for t in df["text"]]
    df["lang_tag"] = df["language"]
    if languages is not None:
        df = df[df["lang"].isin(languages)]
    df["category"] = df["type"].astype(str)
    df["priority"] = df["priority"].map(PRIORITY_MAP)
    df["team"] = df["queue"].astype(str)
    df = df.dropna(subset=["category", "priority", "team"])
    return df[["text", "category", "priority", "team", "lang", "lang_tag"]].reset_index(drop=True)


def near_duplicate_groups(texts: list[str], threshold: float = GROUP_THRESHOLD, chunk: int = 2000) -> np.ndarray:
    X = TfidfVectorizer(sublinear_tf=True).fit_transform(texts)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    for start in range(0, X.shape[0], chunk):
        S = (X[start : start + chunk] @ X.T).tocoo()
        keep = S.data >= threshold
        rows.append(S.row[keep] + start)
        cols.append(S.col[keep])
    r = np.concatenate(rows) if rows else np.array([], dtype=int)
    c = np.concatenate(cols) if cols else np.array([], dtype=int)
    graph = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(X.shape[0], X.shape[0]))
    _, labels = connected_components(graph, directed=False)
    return labels


def group_split(df: pd.DataFrame, groups: np.ndarray, n_splits: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr_idx, te_idx = next(skf.split(df, df["team"], groups))
    return df.iloc[tr_idx], df.iloc[te_idx]


@dataclass
class Splits:
    fit: pd.DataFrame
    calib: pd.DataFrame
    test: pd.DataFrame
    groups: np.ndarray


def make_splits(df: pd.DataFrame, seed: int = 42, test_size: float = 0.2, calib_size: float = 0.15) -> Splits:
    df = df.reset_index(drop=True)
    groups = near_duplicate_groups(df["text"].tolist())
    train, test = group_split(df, groups, n_splits=max(2, round(1 / test_size)), seed=seed)
    fit, calib = group_split(train, groups[train.index.to_numpy()], n_splits=max(2, round(1 / calib_size)), seed=seed)
    return Splits(fit=fit, calib=calib, test=test, groups=groups)


def cached_embeddings(texts: list[str], cache_dir: Path) -> np.ndarray | None:
    from ..embeddings import get_embedder

    embedder = get_embedder()
    if embedder is None:
        return None
    key = hashlib.sha256("\x1e".join(texts).encode("utf-8")).hexdigest()[:16]
    path = cache_dir / f"embeddings-{key}.npy"
    if path.exists():
        return np.load(path)
    emb = embedder.encode(texts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    return emb


@dataclass
class HeadMetrics:
    accuracy: float
    macro_f1: float
    baseline_macro_f1: float
    baseline_accuracy: float
    labels: list[str]
    per_class: dict[str, dict[str, float]]
    confusion: list[list[int]]
    chosen_c: float = 16.0
    blend: float = 1.0
    ece_raw: float = 0.0
    ece_temperature: float = 0.0
    ece_calibrated: float = 0.0
    temperature: float = 1.0
    coverage: dict[str, tuple[float, float]] = field(default_factory=dict)
    per_language: dict[str, dict[str, float]] = field(default_factory=dict)


def head_metrics(y_true, y_pred, labels, majority) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    base = np.full(len(y_true), majority, dtype=object)
    return dict(
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        baseline_macro_f1=float(f1_score(y_true, base, labels=labels, average="macro", zero_division=0)),
        baseline_accuracy=float(accuracy_score(y_true, base)),
        labels=list(labels),
        per_class={lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                   for i, lab in enumerate(labels)},
        confusion=confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    )


def _select_c(Xfit, Xcal, fit: pd.DataFrame, calib: pd.DataFrame, grid=C_GRID) -> dict[str, float]:
    chosen: dict[str, float] = {}
    for head in HEADS:
        best = (-1.0, grid[0])
        for c in grid:
            clf = make_logreg(c).fit(Xfit, fit[head])
            score = f1_score(calib[head], clf.predict(Xcal), average="macro")
            if score > best[0]:
                best = (score, c)
        chosen[head] = best[1]
    return chosen


def train_and_evaluate(
    df: pd.DataFrame,
    seed: int = 42,
    test_size: float = 0.2,
    feedback: pd.DataFrame | None = None,
    select_c: bool = True,
    embeddings: np.ndarray | None = None,
    splits: Splits | None = None,
) -> tuple[TicketClassifier, dict[str, HeadMetrics], dict]:
    df = df.reset_index(drop=True)
    splits = splits or make_splits(df, seed=seed, test_size=test_size)
    fit, calib, test = splits.fit, splits.calib, splits.test
    if feedback is not None and len(feedback):
        fit = pd.concat([fit, feedback[["text", "category", "priority", "team"]].assign(lang="feedback")])

    vec = make_vectorizer()
    Xfit = vec.fit_transform(fit["text"])
    Xcal = vec.transform(calib["text"])
    Xte = vec.transform(test["text"])
    c_values = _select_c(Xfit, Xcal, fit, calib) if select_c else {h: 16.0 for h in HEADS}
    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    model = TicketClassifier(vectorizer=vec, heads={}, version=version)
    for head in HEADS:
        model.heads[head] = make_logreg(c_values[head]).fit(Xfit, fit[head])

    use_emb = embeddings is not None
    if use_emb:
        for head in HEADS:
            model.embed_heads[head] = make_logreg(4.0, max_iter=3000).fit(embeddings[splits.fit.index], splits.fit[head])

    metrics: dict[str, HeadMetrics] = {}
    test_conf: dict[str, float] = {}
    for head in HEADS:
        clf = model.heads[head]
        labels = [str(c) for c in clf.classes_]
        p_cal = clf.predict_proba(Xcal)
        p_te = clf.predict_proba(Xte)
        w = 1.0
        if use_emb:
            e_cal = model.embed_heads[head].predict_proba(embeddings[calib.index])
            e_te = model.embed_heads[head].predict_proba(embeddings[test.index])
            scores = {b: f1_score(calib[head], np.array(labels)[(b * p_cal + (1 - b) * e_cal).argmax(1)], average="macro")
                      for b in BLEND_GRID}
            w = max(scores, key=lambda b: (scores[b], b))
            p_cal = w * p_cal + (1 - w) * e_cal
            p_te = w * p_te + (1 - w) * e_te
        model.blend[head] = w

        y_cal = np.array([labels.index(v) for v in calib[head]])
        cal = ConfidenceCalibrator.fit(p_cal, y_cal)
        model.calibrators[head] = cal

        y_true = test[head].to_numpy()
        scaled, conf = cal.transform(p_te)
        test_conf[head] = float(conf.mean())
        y_pred = np.array(labels)[scaled.argmax(axis=1)]
        correct = (y_pred == y_true).astype(float)
        raw_correct = (np.array(labels)[p_te.argmax(1)] == y_true).astype(float)

        coverage = {}
        for t in COVERAGE_THRESHOLDS:
            sel = conf >= t
            coverage[f"{t:.1f}"] = (float(sel.mean()), float(correct[sel].mean()) if sel.any() else 0.0)
        per_lang = {}
        by_lang = test.assign(_pred=y_pred).groupby("lang") if "lang" in test else []
        for lang, sub in by_lang:
            if len(sub) >= 20:
                per_lang[str(lang)] = {
                    "n": int(len(sub)),
                    "accuracy": float((sub["_pred"] == sub[head]).mean()),
                    "macro_f1": float(f1_score(sub[head], sub["_pred"], average="macro", zero_division=0)),
                }
        metrics[head] = HeadMetrics(
            **head_metrics(y_true, y_pred, labels, fit[head].value_counts().idxmax()),
            chosen_c=c_values[head],
            blend=w,
            ece_raw=expected_calibration_error(p_te.max(axis=1), raw_correct),
            ece_temperature=expected_calibration_error(apply_temperature(p_te, cal.temperature).max(axis=1), correct),
            ece_calibrated=expected_calibration_error(conf, correct),
            temperature=cal.temperature,
            coverage=coverage,
            per_language=per_lang,
        )

    info = {
        "version": version,
        "fit_size": int(len(fit)),
        "calibration_size": int(len(calib)),
        "test_size": int(len(test)),
        "languages": {str(k): int(v) for k, v in df["lang"].value_counts().items()} if "lang" in df else {},
        "feedback_rows": int(0 if feedback is None else len(feedback)),
        "seed": seed,
        "split": f"stratified group k-fold, near-duplicate groups at cosine >= {GROUP_THRESHOLD}",
        "groups": int(splits.groups.max() + 1),
        "vocabulary": int(len(vec.vocabulary_)),
        "embeddings": bool(use_emb),
        "review_threshold": REVIEW_THRESHOLD,
    }
    model.metadata = {
        "info": info,
        "metrics": {h: asdict(m) for h, m in metrics.items()},
        "label_distribution": {h: {str(k): float(v) for k, v in fit[h].value_counts(normalize=True).items()} for h in HEADS},
        "test_mean_confidence": test_conf,
    }
    return model, metrics, info


def metrics_markdown(metrics: dict[str, HeadMetrics], info: dict) -> str:
    langs = ", ".join(f"{k}: {v}" for k, v in info.get("languages", {}).items())
    lines = [
        "# Model metrics",
        "",
        f"Model version `{info['version']}`. Fitted on {info['fit_size']} tickets, calibrated on "
        f"{info['calibration_size']}, evaluated on {info['test_size']} held-out tickets. "
        f"Split: {info['split']} ({info['groups']} groups, seed {info['seed']}), so paraphrased variants of a "
        f"test ticket never appear in training. Languages (detected from the text): {langs}. "
        f"TF-IDF vocabulary: {info['vocabulary']} uni/bigrams. Embedding blend: {'yes' if info['embeddings'] else 'no'}.",
        "",
        "| Label | Accuracy | Macro F1 | Majority-class macro F1 | C | TF-IDF weight | ECE raw | ECE temperature | ECE calibrated |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for head, m in metrics.items():
        lines.append(
            f"| {head} | {m.accuracy:.3f} | {m.macro_f1:.3f} | {m.baseline_macro_f1:.3f} | {m.chosen_c} | {m.blend} | "
            f"{m.ece_raw:.3f} | {m.ece_temperature:.3f} (T={m.temperature:.2f}) | {m.ece_calibrated:.3f} |"
        )
    lines += ["", "## Per language", "", "| Label | Language | n | Accuracy | Macro F1 |", "|---|---|---|---|---|"]
    for head, m in metrics.items():
        for lang, row in m.per_language.items():
            lines.append(f"| {head} | {lang} | {row['n']} | {row['accuracy']:.3f} | {row['macro_f1']:.3f} |")
    lines += [
        "",
        "## Calibrated confidence threshold vs accuracy",
        "",
        "Share of held-out tickets whose calibrated confidence is at or above the threshold, and accuracy on that share.",
        f"The review rule sends a ticket to a person when calibrated team confidence is below {info['review_threshold']}.",
        "",
        "| Threshold | " + " | ".join(f"{h} coverage | {h} accuracy" for h in metrics) + " |",
        "|---" * (1 + 2 * len(metrics)) + "|",
    ]
    for t in COVERAGE_THRESHOLDS:
        key = f"{t:.1f}"
        cells = []
        for m in metrics.values():
            cov, acc = m.coverage[key]
            cells += [f"{cov:.2f}", f"{acc:.3f}"]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    for head, m in metrics.items():
        lines += ["", f"## {head}", "", "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
        for lab, row in m.per_class.items():
            lines.append(f"| {lab} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | {row['support']} |")
        lines += ["", "Confusion matrix (rows = true, columns = predicted):", ""]
        short = [_abbrev(lab) for lab in m.labels]
        lines.append("| true \\ pred | " + " | ".join(short) + " |")
        lines.append("|---" * (len(short) + 1) + "|")
        for lab, row in zip(short, m.confusion):
            lines.append(f"| {lab} | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def _abbrev(label: str) -> str:
    words = label.replace("-", " ").split()
    if len(words) == 1:
        return label
    return "".join(w[0].upper() for w in words if w.lower() not in {"and"})


def write_reports(metrics: dict[str, HeadMetrics], info: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps({"info": info, "metrics": {h: asdict(m) for h, m in metrics.items()}}, indent=2), encoding="utf-8"
    )
    (out_dir / "metrics.md").write_text(metrics_markdown(metrics, info), encoding="utf-8")
