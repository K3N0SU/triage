import numpy as np
import pandas as pd

from triage.classify.model import TicketClassifier
from triage.classify.training import group_split, metrics_markdown, near_duplicate_groups, train_and_evaluate


def synthetic_df(n_groups=60, variants=3, seed=0):
    rng = np.random.default_rng(seed)
    teams = ["Billing and Payments", "Technical Support", "IT Support"]
    words = {
        "Billing and Payments": ["invoice", "refund", "charge", "payment", "receipt", "billing"],
        "Technical Support": ["crash", "error", "server", "bug", "timeout", "exception"],
        "IT Support": ["vpn", "laptop", "printer", "network", "password", "monitor"],
    }
    rows = []
    for g in range(n_groups):
        team = teams[g % 3]
        base = " ".join(rng.choice(words[team], 5)) + f" case{g} unique{g} token{g}"
        for v in range(variants):
            rows.append({"text": base + (" please" * v), "team": team,
                         "category": ["Incident", "Request"][g % 2], "priority": ["P1", "P2", "P3"][g % 3]})
    return pd.DataFrame(rows)


def test_near_duplicate_groups_keep_variants_together():
    df = synthetic_df()
    groups = near_duplicate_groups(df["text"].tolist())
    for start in range(0, len(df), 3):
        assert len(set(groups[start:start + 3])) == 1


def test_group_split_has_no_leakage():
    df = synthetic_df()
    groups = near_duplicate_groups(df["text"].tolist())
    train, test = group_split(df, groups, n_splits=5, seed=1)
    assert set(groups[train.index]) & set(groups[test.index]) == set()
    assert 0.1 < len(test) / len(df) < 0.3


def test_train_and_evaluate_reports_metrics():
    model, metrics, info = train_and_evaluate(synthetic_df(), select_c=False)
    assert set(metrics) == {"category", "priority", "team"}
    m = metrics["team"]
    assert 0.0 <= m.macro_f1 <= 1.0 and m.macro_f1 > m.baseline_macro_f1
    assert np.array(m.confusion).sum() == info["test_size"]
    md = metrics_markdown(metrics, info)
    assert "| team |" in md and "Confusion matrix" in md


def test_model_roundtrip_and_explanations(tmp_path, tiny_classifier):
    path = tmp_path / "m.joblib"
    tiny_classifier.save(path)
    m = TicketClassifier.load(path)
    p = m.predict("I need a corrected invoice for the payment")
    assert p.label("team") == "Billing and Payments"
    feats = [f for f, _ in p.heads["team"].top_features]
    assert "invoice" in feats
    assert abs(sum(p.heads["team"].probabilities.values()) - 1) < 1e-3
    assert m.predict("").heads["team"].top_features == []


def test_splits_are_disjoint_and_blend_uses_embeddings():
    from triage.classify.training import make_splits

    df = synthetic_df(n_groups=90).assign(lang=lambda d: np.where(np.arange(len(d)) % 2, "en", "de"))
    splits = make_splits(df, seed=3)
    g = splits.groups
    fit, cal, test = (set(g[s.index]) for s in (splits.fit, splits.calib, splits.test))
    assert not (fit & cal) and not (fit & test) and not (cal & test)
    teams = sorted(df["team"].unique())
    emb = np.eye(len(teams))[[teams.index(t) for t in df["team"]]] + np.random.default_rng(0).normal(0, 0.3, (len(df), 3))
    model, metrics, info = train_and_evaluate(df, select_c=False, embeddings=emb, splits=splits)
    assert info["embeddings"] and set(model.embed_heads) == {"category", "priority", "team"}
    assert all(0 <= m.blend <= 1 for m in metrics.values())
    assert set(model.calibrators) == {"category", "priority", "team"}
    assert set(metrics["team"].per_language) <= {"en", "de"}
    assert model.metadata["label_distribution"]["team"] and "team" in model.metadata["test_mean_confidence"]
    p = model.predict_many([df.text[0]], embeddings=emb[:1])[0]
    assert p.used_embeddings and p.heads["team"].calibrated
