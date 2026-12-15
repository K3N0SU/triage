
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
import functools

print = functools.partial(print, flush=True)
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from triage.classify.model import HEADS, make_logreg, make_vectorizer
from triage.classify.training import BLEND_GRID, cached_embeddings, load_dataset, make_splits
from triage.dedup import LEXICAL_THRESHOLD, SEMANTIC_THRESHOLD, lexical_similarity


def scores(y_true, y_pred) -> dict:
    return {"macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y_true, y_pred))}


def compare_models(splits, emb) -> list[dict]:
    fit, calib, test = splits.fit, splits.calib, splits.test
    word = make_vectorizer()
    Wf, Wc, Wt = word.fit_transform(fit.text), word.transform(calib.text), word.transform(test.text)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=150000, sublinear_tf=True)
    Cf, Cc, Ct = char.fit_transform(fit.text), char.transform(calib.text), char.transform(test.text)
    WCf, WCc, WCt = sp.hstack([Wf, Cf]).tocsr(), sp.hstack([Wc, Cc]).tocsr(), sp.hstack([Wt, Ct]).tocsr()

    rows: list[dict] = []

    def record(name: str, note: str, preds: dict[str, np.ndarray], seconds: float) -> None:
        row = {"model": name, "note": note, "seconds": round(seconds, 1)}
        for h in HEADS:
            row[h] = scores(test[h].to_numpy(), preds[h])
            for lang in ("en", "de"):
                sel = (test["lang"] == lang).to_numpy()
                row[f"{h}_{lang}"] = scores(test[h].to_numpy()[sel], preds[h][sel])
        rows.append(row)
        print(f"  {name:34s} " + "  ".join(f"{h} {row[h]['macro_f1']:.3f}" for h in HEADS) + f"  ({seconds:.0f}s)")

    t0 = time.time()
    record("Majority class", "always predicts the most common training label",
           {h: np.full(len(test), fit[h].value_counts().idxmax(), dtype=object) for h in HEADS}, time.time() - t0)

    def fit_predict(name, note, make, Xf, Xt, proba=False):
        t0 = time.time()
        preds, probs = {}, {}
        for h in HEADS:
            clf = make().fit(Xf, fit[h])
            preds[h] = clf.predict(Xt)
            if proba:
                probs[h] = (clf, clf.predict_proba(Xt))
        record(name, note, preds, time.time() - t0)
        return probs

    fit_predict("Complement naive Bayes, word TF-IDF", "alpha 0.3", lambda: ComplementNB(alpha=0.3), Wf, Wt)
    fit_predict("Linear SVM, word TF-IDF", "C 0.5, balanced", lambda: LinearSVC(C=0.5, class_weight="balanced"), Wf, Wt)
    lr_word = fit_predict("Logistic regression, word TF-IDF", "production TF-IDF head, C 16", lambda: make_logreg(16.0), Wf, Wt, proba=True)
    fit_predict("Logistic regression, word + char TF-IDF", "char_wb 2-5 grams added, C 16", lambda: make_logreg(16.0), WCf, WCt)

    if emb is not None:
        Ef, Ec, Et = emb[fit.index], emb[calib.index], emb[test.index]
        lr_emb = fit_predict("Logistic regression, MiniLM embeddings", "frozen multilingual MiniLM-L12, int8 ONNX, C 4",
                             lambda: make_logreg(4.0, max_iter=3000), Ef, Et, proba=True)
        t0 = time.time()
        preds = {}
        weights = {}
        for h in HEADS:
            clf_w, p_w_test = lr_word[h]
            clf_e, p_e_test = lr_emb[h]
            p_w_cal, p_e_cal = clf_w.predict_proba(Wc), clf_e.predict_proba(Ec)
            labels = np.array(clf_w.classes_)
            best = max(BLEND_GRID, key=lambda b: (f1_score(calib[h], labels[(b * p_w_cal + (1 - b) * p_e_cal).argmax(1)], average="macro"), b))
            weights[h] = best
            preds[h] = labels[(best * p_w_test + (1 - best) * p_e_test).argmax(1)]
        record("Blend: word TF-IDF LR + embedding LR", "TF-IDF weight per head chosen on calibration split: "
               + ", ".join(f"{h} {w}" for h, w in weights.items()), preds, time.time() - t0)
    return rows


def active_learning(splits, seeds=(0, 1), start=300, batch=300, rounds=10) -> dict:
    fit, test = splits.fit.reset_index(drop=True), splits.test
    vec = make_vectorizer().fit(fit.text)
    Xp, Xt = vec.transform(fit.text), vec.transform(test.text)
    y = fit["team"].to_numpy()
    curves: dict[str, list[list[float]]] = {"random": [], "margin": [], "entropy": []}
    sizes = [start + batch * r for r in range(rounds + 1)]
    for strategy in curves:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            labelled = list(rng.choice(len(fit), start, replace=False))
            curve = []
            for r in range(rounds + 1):
                clf = make_logreg(16.0).fit(Xp[labelled], y[labelled])
                curve.append(float(f1_score(test["team"], clf.predict(Xt), average="macro")))
                if r == rounds:
                    break
                pool = np.setdiff1d(np.arange(len(fit)), labelled)
                if strategy == "random":
                    pick = rng.choice(pool, batch, replace=False)
                else:
                    p = clf.predict_proba(Xp[pool])
                    if strategy == "margin":
                        s = np.sort(p, axis=1)
                        uncertainty = -(s[:, -1] - s[:, -2])
                    else:
                        uncertainty = -(p * np.log(np.clip(p, 1e-12, 1))).sum(axis=1)
                    pick = pool[np.argsort(-uncertainty)[:batch]]
                labelled.extend(pick.tolist())
            curves[strategy].append(curve)
        print(f"  {strategy:8s} " + " ".join(f"{v:.3f}" for v in np.mean(curves[strategy], axis=0)))
    return {"sizes": sizes, "seeds": list(seeds), "mean": {k: np.mean(v, axis=0).tolist() for k, v in curves.items()},
            "full_pool": len(fit)}


def duplicate_eval(path: Path) -> dict:
    pairs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = sorted({p["a"] for p in pairs} | {p["b"] for p in pairs})
    index = {t: i for i, t in enumerate(texts)}
    lex = lexical_similarity(texts, texts)
    lex_scores = np.array([lex[index[p["a"]], index[p["b"]]] for p in pairs])
    from triage.embeddings import get_embedder

    embedder = get_embedder()
    sem_scores = None
    if embedder is not None:
        E = embedder.encode(texts)
        sem_scores = np.array([float(E[index[p["a"]]] @ E[index[p["b"]]]) for p in pairs])
    y = np.array([p["dup"] for p in pairs])
    cross = np.array([bool(p.get("cross_language")) for p in pairs])

    def prf(pred, mask=None):
        m = np.ones(len(y), bool) if mask is None else mask
        p, r, f, _ = precision_recall_fscore_support(y[m], pred[m], average="binary", zero_division=0)
        return {"precision": float(p), "recall": float(r), "f1": float(f)}

    out = {"pairs": len(pairs), "duplicates": int(y.sum()), "cross_language_pairs": int(cross.sum()), "methods": {}}
    methods = {f"lexical >= {LEXICAL_THRESHOLD}": lex_scores >= LEXICAL_THRESHOLD}
    if sem_scores is not None:
        methods[f"semantic >= {SEMANTIC_THRESHOLD}"] = sem_scores >= SEMANTIC_THRESHOLD
        methods["lexical or semantic (production)"] = (lex_scores >= LEXICAL_THRESHOLD) | (sem_scores >= SEMANTIC_THRESHOLD)
    for name, pred in methods.items():
        out["methods"][name] = {"all": prf(pred), "same_language": prf(pred, ~cross), "cross_language": prf(pred, cross)}
    sweep = {}
    for name, s in (("lexical", lex_scores), ("semantic", sem_scores)):
        if s is None:
            continue
        sweep[name] = {f"{t:.2f}": prf(s >= t)["f1"] for t in np.arange(0.3, 0.96, 0.05)}
    out["sweep_f1"] = sweep
    if sem_scores is not None:
        rng = np.random.default_rng(0)
        grid = np.arange(0.5, 0.91, 0.05)
        f1s, picked = [], []
        for _ in range(200):
            idx = rng.permutation(len(y))
            a, b = idx[: len(y) // 2], idx[len(y) // 2 :]
            t = max(grid, key=lambda g: f1_score(y[a], sem_scores[a] >= g, zero_division=0))
            picked.append(float(t))
            f1s.append(f1_score(y[b], sem_scores[b] >= t, zero_division=0))
        out["semantic_crossfit"] = {"mean_f1": float(np.mean(f1s)), "std_f1": float(np.std(f1s)),
                                    "median_threshold": float(np.median(picked))}
    print("  " + "; ".join(f"{k}: F1 {v['all']['f1']:.2f}" for k, v in out["methods"].items()))
    return out


def llm_eval(splits, n: int) -> dict | None:
    from triage.classify.llm import make_llm
    from triage.config import get_settings

    s = get_settings()
    llm = make_llm(s.llm_provider, s.llm_api_key, s.llm_model, s.llm_base_url)
    if llm is None or llm.name == "mock":
        print("  no real LLM provider configured (TRIAGE_LLM_PROVIDER); skipped")
        return None
    test = splits.test.sample(n=min(n, len(splits.test)), random_state=0)
    choices = {h: sorted(splits.fit[h].unique().tolist()) for h in HEADS}
    preds = {h: [] for h in HEADS}
    for text in test.text:
        try:
            a = llm.classify(text, choices)
        except Exception as exc:
            print("  error:", exc)
            a = None
        for h in HEADS:
            preds[h].append((getattr(a, h) if a else None) or "")
    return {"provider": llm.name, "model": s.llm_model, "n": len(test),
            **{h: scores(test[h].to_numpy(), np.array(preds[h], dtype=object)) for h in HEADS}}


def markdown(res: dict) -> str:
    L = ["# Experiments", "", res["setup"], ""]
    L += ["## Model comparison", "",
          "Macro F1 on the held-out test split (accuracy in brackets). Same split and labels for every row.", "",
          "| Model | Category | Priority | Team | Team, English | Team, German | Fit time | Notes |",
          "|---|---|---|---|---|---|---|---|"]
    for r in res["models"]:
        cell = lambda d: f"{d['macro_f1']:.3f} ({d['accuracy']:.3f})"
        L.append(f"| {r['model']} | {cell(r['category'])} | {cell(r['priority'])} | {cell(r['team'])} | "
                 f"{r['team_en']['macro_f1']:.3f} | {r['team_de']['macro_f1']:.3f} | {r['seconds']}s | {r['note']} |")
    if res.get("llm"):
        x = res["llm"]
        L.append(f"| LLM ({x['provider']}, {x['model']}) on {x['n']} test tickets | {x['category']['macro_f1']:.3f} | "
                 f"{x['priority']['macro_f1']:.3f} | {x['team']['macro_f1']:.3f} | | | | zero-shot, label lists in prompt |")
    else:
        L += ["", "The optional LLM path was not scored: no provider key was available when this was run. "
              "`python scripts/experiments.py --llm-sample 200` scores it once `TRIAGE_LLM_PROVIDER`, "
              "`TRIAGE_LLM_MODEL` and `TRIAGE_LLM_API_KEY` are set."]
    if res.get("active_learning"):
        a = res["active_learning"]
        L += ["", "## Active learning (simulation)", "",
              f"Start from {a['sizes'][0]} random labelled tickets from the fit pool ({a['full_pool']} tickets), "
              f"add {a['sizes'][1] - a['sizes'][0]} per round chosen by each strategy, retrain the team head "
              f"(word TF-IDF logistic regression) and score team macro F1 on the test split. Mean of seeds {a['seeds']}.", "",
              "| Labelled | " + " | ".join(a["mean"]) + " |", "|---" * (1 + len(a["mean"])) + "|"]
        for i, n in enumerate(a["sizes"]):
            L.append(f"| {n} | " + " | ".join(f"{a['mean'][k][i]:.3f}" for k in a["mean"]) + " |")
    d = res["duplicates"]
    L += ["", "## Duplicate detection", "",
          f"Hand-written pair set `eval/duplicate_pairs.jsonl`: {d['pairs']} pairs, {d['duplicates']} duplicates, "
          f"{d['cross_language_pairs']} English/German pairs. Written by the author of this project, small, and the "
          "thresholds were picked by looking at it, so these numbers are optimistic.", "",
          "| Method | Precision | Recall | F1 | Same-language F1 | Cross-language F1 |", "|---|---|---|---|---|---|"]
    for name, m in d["methods"].items():
        L.append(f"| {name} | {m['all']['precision']:.2f} | {m['all']['recall']:.2f} | {m['all']['f1']:.2f} | "
                 f"{m['same_language']['f1']:.2f} | {m['cross_language']['f1']:.2f} |")
    if d.get("semantic_crossfit"):
        c = d["semantic_crossfit"]
        L += ["", f"Because the semantic threshold was tuned on these pairs, a fairer number: choosing the threshold on a random half "
              f"and scoring on the other half (200 repeats) gives F1 {c['mean_f1']:.2f} ± {c['std_f1']:.2f} "
              f"(median chosen threshold {c['median_threshold']:.2f})."]
    L += ["", "F1 by threshold:", "", "| Threshold | " + " | ".join(d["sweep_f1"]) + " |", "|---" * (1 + len(d["sweep_f1"])) + "|"]
    for t in next(iter(d["sweep_f1"].values())):
        L.append(f"| {t} | " + " | ".join(f"{d['sweep_f1'][k][t]:.2f}" for k in d["sweep_f1"]) + " |")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="models,al,dup", help="comma separated: models, al, dup")
    ap.add_argument("--llm-sample", type=int, default=0)
    args = ap.parse_args()
    sections = set(args.sections.split(","))

    out_json = ROOT / "docs" / "experiments.json"
    res: dict = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    if sections & {"models", "al"} or args.llm_sample:
        df = load_dataset(ROOT / "data" / "tickets.csv", languages=("en", "de"))
        splits = make_splits(df)
        emb = cached_embeddings(df["text"].tolist(), ROOT / "data")
        res["setup"] = (f"{len(df)} tickets (detected language: {df['lang'].value_counts().to_dict()}). "
                        f"Group-aware split, seed 42: fit {len(splits.fit)}, calibration {len(splits.calib)}, "
                        f"test {len(splits.test)}.")
        print(res["setup"])
        if "models" in sections:
            print("model comparison")
            res["models"] = compare_models(splits, emb)
        if args.llm_sample:
            res["llm"] = llm_eval(splits, args.llm_sample)
        if "al" in sections:
            print("active learning")
            res["active_learning"] = active_learning(splits)
    if "dup" in sections:
        print("duplicates")
        res["duplicates"] = duplicate_eval(ROOT / "eval" / "duplicate_pairs.jsonl")
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if {"setup", "models", "duplicates"} <= set(res):
        (ROOT / "docs" / "experiments.md").write_text(markdown(res), encoding="utf-8")
        print("wrote docs/experiments.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
