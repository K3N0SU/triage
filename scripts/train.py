
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from triage.classify.training import cached_embeddings, load_dataset, train_and_evaluate, write_reports


def load_feedback() -> pd.DataFrame:
    from triage.config import get_settings
    from triage.db import make_engine
    from sqlalchemy import text

    engine = make_engine(get_settings().database_url)
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT text, category, priority, team FROM training_examples")).fetchall()
    return pd.DataFrame(rows, columns=["text", "category", "priority", "team"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "tickets.csv"))
    ap.add_argument("--out", default=str(ROOT / "models" / "classifier.joblib"))
    ap.add_argument("--feedback", action="store_true", help="add human overrides to the training split")
    ap.add_argument("--no-select-c", action="store_true", help="skip the regularisation search")
    ap.add_argument("--languages", default="en,de", help="detected languages to keep, comma separated, or 'all'")
    ap.add_argument("--no-embeddings", action="store_true", help="TF-IDF only, even if the embedding model is present")
    args = ap.parse_args()

    t0 = time.time()
    langs = None if args.languages == "all" else tuple(args.languages.split(","))
    df = load_dataset(args.data, languages=langs)
    print(f"loaded {len(df)} tickets: {df['lang'].value_counts().to_dict()}")
    emb = None if args.no_embeddings else cached_embeddings(df["text"].tolist(), ROOT / "data")
    print("embeddings:", "none" if emb is None else emb.shape)
    feedback = load_feedback() if args.feedback else None
    if feedback is not None:
        print(f"feedback rows: {len(feedback)}")
    model, metrics, info = train_and_evaluate(df, feedback=feedback, select_c=not args.no_select_c, embeddings=emb)
    model.save(args.out)
    write_reports(metrics, info, ROOT / "docs")
    for head, m in metrics.items():
        print(f"{head:9s} acc={m.accuracy:.3f} macroF1={m.macro_f1:.3f} (majority {m.baseline_macro_f1:.3f}) C={m.chosen_c} "
              f"tfidf_w={m.blend} ECE {m.ece_raw:.3f}->{m.ece_calibrated:.3f}")
    print(f"saved {args.out} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
