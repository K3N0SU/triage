# Triage

Triage takes support and bug tickets from an API, inbound email and GitHub issue webhooks, pulls structured
fields out of the text, classifies each ticket's category, priority and team with a model trained on a public
ticket dataset, applies YAML routing rules on top of the model, assigns it to a person and tracks its SLA.
Tickets the model is unsure about go to a human review queue, and every human correction is stored as a
training example for the next model.

FastAPI, SQLite (SQLAlchemy), scikit-learn, a small multilingual sentence-embedding model run with ONNX Runtime,
and a server-rendered dashboard with live updates over WebSockets.

![Dashboard overview](docs/screenshot.png)

Ticket detail, with the extracted fields, the routing explanation and the review form:

![Ticket detail](docs/ticket.png)

## What it does

**Ingestion**

- `POST /api/tickets`: JSON.
- `POST /api/inbound/email`: a raw RFC 822 message, as a mail provider's inbound webhook would post it.
  Multipart messages are handled (plain text preferred, HTML converted when that is all there is), quoted replies
  (`On ... wrote:`, Outlook `From:/Sent:` blocks, `>` lines, German and French variants) and signatures are
  removed, and attachments are listed by name. A reply whose `In-Reply-To`/`References` matches an existing ticket is
  attached to that ticket instead of opening a new one.
- `POST /api/inbound/github`: GitHub `issues` webhooks, verified with `X-Hub-Signature-256` (HMAC-SHA256,
  constant-time compare). Redeliveries return the existing ticket.

**Parsing** (`triage/parsing/extract.py`, rule-based): product area, error messages and HTTP status codes, stack
traces (Python, Java, JavaScript/Node, Go), versions, operating systems, reproduction steps, a lexicon sentiment score
with negation handling, and the language (stopword matching for English, German, French, Spanish, Portuguese).

**Duplicates** (`triage/dedup.py`): each new ticket is compared with the 500 most recent open tickets in two ways.
Lexical similarity (TF-IDF over words and character n-grams) catches resubmissions of the same text; those are
routed with the original. Semantic similarity (multilingual MiniLM sentence embeddings) also catches the same
problem described in other words or another language; those are only linked, because on the evaluation pairs about
one in five semantic matches is a different request on a similar topic. A clusters page groups open tickets that
look like the same report.

**Classification** (`triage/classify/`): three logistic-regression heads (category, priority, team) on TF-IDF word
uni- and bigrams, each blended with a logistic regression over the sentence embeddings. Confidences are calibrated
(temperature scaling, then isotonic regression from the top probability to the observed chance of being right), so
"0.6" means tickets at that score were routed correctly about 60% of the time on held-out data. The ticket page shows
the class probabilities and the n-grams that contributed most to the prediction.

There is an optional LLM second opinion (`TRIAGE_LLM_PROVIDER=anthropic` or `openai`, the latter with any OpenAI-compatible base URL),
off by default, used only when the calibrated team confidence is low. Its answer must be one of the known labels or it
is ignored.

**Routing** (`config/rules.yaml`): rules run in order after the model and can set team, priority, category, mark a
ticket for review, add tags or stop evaluation. Conditions include keyword lists, regex, source, GitHub labels,
predicted labels, product area, sentiment, presence of a stack trace and per-head confidence thresholds. The shipped
rules send security reports to the Security team as P1 regardless of the model, escalate multi-user outages to P1,
send payment disputes to Billing, and hold tickets for review when calibrated team confidence is below 0.5.

**Assignment and SLA** (`config/teams.yaml`): round robin or least loaded per team, with a per-person capacity.
First-response SLA per priority (P1 1 h, P2 8 h, P3 48 h); a background sweep flags breaches.
The SLA risk page ranks unanswered tickets by an estimate of missing the deadline (see Limitations).

**Notifications**: Slack-compatible webhooks (global and per team) for routed, review, overridden and SLA-breached
events, sent after the database commit, retried with exponential backoff on 5xx, 429 and network errors.

**Human loop**: overriding or confirming a ticket stores a training example. `scripts/train.py --feedback` adds them to
the training set. The "Label next" page lists unconfirmed tickets the model is least sure about (smallest
margin between its top two teams); see the active-learning result below for how much that helps.

**Audit**: every routing decision, automatic or human, is written to `routing_decisions` with the model version, the
SHA-256 of the rules and teams files, a hash of the input, the confidences and matched rules. Each record includes the
previous record's hash, so `GET /api/audit/verify` detects an edited or deleted record.

**Monitoring**: the Model health page compares the label mix the model predicted over the last 1/7/30 days with the
training mix (Jensen-Shannon distance and PSI), and shows mean confidence against the held-out baseline, the review
rate, the override rate and the language mix.

**Live dashboard**: `/ws` pushes ticket events after each commit. Open pages show a toast and re-render their
content in place.

## Model and measured results

Data: [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets)
(file `aa_dataset-tickets-multi-lang-5-2-50-version.csv`, 26 MB), licensed
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). It is a synthetic dataset of customer support
tickets with a type (used as category), a priority and a queue (used as team, 10 values). The dataset is not
included in this repository; `scripts/download_data.py` fetches it. Because of the license, a model trained on it is
for non-commercial use.

Two things in the data matter for honest evaluation:

1. **Near-duplicates.** Many tickets are paraphrases of each other with the same labels. On the English subset,
   a random split gave team macro F1 0.68; a split that keeps paraphrase groups (TF-IDF cosine >= 0.8, connected
   components) on one side gave 0.47. All numbers below use the group split.
2. **The language column is wrong for about 3,400 rows** tagged German that are English text. Language is
   detected from the text instead. English and German are kept (19,645 and 8,777 tickets); the few French, Spanish
   and Portuguese rows are too small to evaluate.

Split: 19,489 tickets to fit, 3,248 to choose hyperparameters and fit calibration, 5,685 held out for the numbers
below. Full per-class tables and confusion matrices: [docs/metrics.md](docs/metrics.md).

| Head | Accuracy | Macro F1 | Majority-class macro F1 | ECE before / after calibration |
|---|---|---|---|---|
| Category (4 classes) | 0.840 | 0.853 | 0.141 | 0.027 / 0.020 |
| Priority (3 classes) | 0.548 | 0.526 | 0.191 | 0.016 / 0.026 |
| Team (10 classes) | 0.474 | 0.433 | 0.045 | 0.095 / 0.021 |

Team macro F1 is 0.458 on English and 0.376 on German test tickets. Category is easy; priority and team are hard on
this data, and the confusion matrices show why: Technical Support, Product Support, IT Support and Customer Service
overlap heavily in wording. Calibration matters mostly for the team head, whose raw probabilities were too
confident (ECE 0.095).

What the review threshold buys, on the held-out set (calibrated team confidence):

| Auto-route when team confidence >= | Share auto-routed | Accuracy of auto-routed |
|---|---|---|
| 0.4 | 59% | 0.588 |
| 0.5 (shipped) | 31% | 0.710 |
| 0.6 | 19% | 0.777 |
| 0.7 | 12% | 0.838 |

So with the shipped rules about two thirds of tickets from this distribution go to a person. That is the honest
cost of a 10-way team label that the model gets right less than half the time.

### Model comparison

Same split, from `scripts/experiments.py` ([docs/experiments.md](docs/experiments.md)). Macro F1:

| Model | Category | Priority | Team | Team, English | Team, German |
|---|---|---|---|---|---|
| Majority class | 0.141 | 0.191 | 0.045 | 0.046 | 0.044 |
| Complement naive Bayes, word TF-IDF | 0.711 | 0.485 | 0.340 | 0.336 | 0.340 |
| Linear SVM, word TF-IDF | 0.845 | 0.520 | 0.444 | 0.467 | 0.394 |
| Logistic regression, word TF-IDF | 0.851 | 0.523 | 0.432 | 0.458 | 0.374 |
| Logistic regression, word + char TF-IDF | 0.854 | 0.527 | 0.443 | 0.451 | 0.421 |
| Logistic regression, MiniLM embeddings (frozen) | 0.805 | 0.410 | 0.254 | 0.262 | 0.238 |
| Blend of TF-IDF LR and embedding LR | 0.854 | 0.526 | 0.440 | 0.457 | 0.403 |

The differences between the linear TF-IDF models are within about one point, which is about the noise level of a
single split. Frozen sentence embeddings alone are clearly worse than TF-IDF here; blended in, they help German
tickets a little. The shipped model is the blend because it gives calibrated probabilities and per-n-gram
explanations; the linear SVM is as good on team F1 but gives neither directly. Adding character n-grams is the most
promising single change for German, at five times the training time.

Not measured:

- **Fine-tuned transformer.** A DistilBERT-size fine-tune needs PyTorch (about 1 GB installed, more with CUDA) and
  the machine this was built on had under 10 GB of free disk, so it was not attempted. The embedding model is used
  frozen through ONNX Runtime instead (about 120 MB).
- **LLM path.** No API key was available. The client code is tested against a mock and recorded request shapes only.
  `python scripts/experiments.py --sections models --llm-sample 200` scores it on 200 test tickets when a provider is
  configured.

### Active learning (simulation)

Starting from 300 random labelled tickets, adding 300 per round chosen by each strategy and retraining the team head
(word TF-IDF logistic regression), team macro F1 on the test split, mean of two seeds:

| Labelled tickets | Random | Margin sampling | Entropy sampling |
|---|---|---|---|
| 300 | 0.139 | 0.139 | 0.139 |
| 900 | 0.216 | 0.210 | 0.182 |
| 1,500 | 0.252 | 0.244 | 0.237 |
| 2,100 | 0.282 | 0.269 | 0.271 |
| 2,700 | 0.287 | 0.283 | 0.297 |
| 3,300 | 0.305 | 0.289 | 0.312 |

Uncertainty sampling did not beat random selection on this data: margin sampling (what the "Label next" page uses)
is slightly behind random at every step after the first, and entropy only pulls ahead after about 2,400 labels. A
likely reason is label noise between overlapping queues, which uncertainty sampling seeks out. The page is still
useful as a worklist of the tickets the model is least sure about, but this result does not support the claim that it
makes labelling more efficient.

### Duplicate detection

On a hand-written set of 50 ticket pairs ([eval/duplicate_pairs.jsonl](eval/duplicate_pairs.jsonl): 24 duplicates,
11 English/German pairs, including hard negatives such as "password reset email never arrives" vs. "reset link has
expired"): the semantic check at cosine 0.7 gets precision 0.82, recall 0.75, F1 0.78 (0.91 on the cross-language
pairs). The threshold was picked on the same pairs; choosing it on a random half and scoring on the other half gives
F1 0.78 ± 0.07. The lexical check finds none of these pairs, which is intended: it only fires on near-verbatim
resubmissions. The set is small and written by the author of this project, so treat these as a sanity check, not a
benchmark.

## Run it

Requires Python 3.11 or newer. Commands are for Windows (Git Bash or PowerShell); on macOS/Linux use
`.venv/bin/python`.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt

.venv/Scripts/python scripts/download_data.py        # dataset, 26 MB
.venv/Scripts/python scripts/download_embedder.py    # optional, 120 MB; without it everything runs TF-IDF only
.venv/Scripts/python scripts/train.py                # about 10 minutes on a laptop CPU with embeddings
.venv/Scripts/python scripts/seed_demo.py --reset    # 25 hand-written demo tickets (API, raw email, GitHub) through the real pipeline
.venv/Scripts/python -m uvicorn triage.app:create_app --factory --port 8000
```

Open http://127.0.0.1:8000. API docs are at `/docs`.

Try it:

```bash
curl -X POST localhost:8000/api/tickets -H 'content-type: application/json' \
  -d '{"subject": "Invoice shows wrong VAT number", "body": "Our December invoice has our old VAT ID."}'
curl -X POST localhost:8000/api/inbound/email --data-binary @some-message.eml
curl localhost:8000/api/audit/verify
```

Configuration is through environment variables:

| Variable | Default | |
|---|---|---|
| `TRIAGE_DATABASE_URL` | `sqlite:///data/triage.db` | |
| `TRIAGE_GITHUB_SECRET` | unset | GitHub webhook endpoint returns 503 until set |
| `TRIAGE_WEBHOOK_URLS` | unset | comma-separated Slack-compatible webhook URLs |
| `TRIAGE_LLM_PROVIDER` | `none` | `anthropic`, `openai` or `mock` |
| `TRIAGE_LLM_MODEL`, `TRIAGE_LLM_API_KEY`, `TRIAGE_LLM_BASE_URL` | unset | required for a real provider |
| `TRIAGE_EMBEDDINGS` | on | set to `0` to skip the embedding model |
| `TRIAGE_DEDUP_THRESHOLD`, `TRIAGE_SEMANTIC_THRESHOLD` | 0.6, 0.7 | |
| `TRIAGE_SLA_SWEEP_SECONDS` | 60 | 0 disables the background sweep |

Retraining with human corrections: `scripts/train.py --feedback` reads the `training_examples` table and adds those
tickets to the fitting split only (never to calibration or test).

Other scripts: `scripts/experiments.py` (model comparison, active-learning simulation, duplicate evaluation),
`scripts/screenshot.py` (dashboard screenshots with Playwright and the installed Edge or Chrome).

## Tests

```bash
.venv/Scripts/python -m pytest
```

132 tests: field extraction, email parsing (multipart, HTML-only, quoted replies, signatures, threading), GitHub
signature verification, duplicate detection and clustering, every rule condition, assignment strategies and capacity,
webhook retries, calibration, language detection, the audit chain (including detection of an edited and of a deleted
record), WebSocket events (and that failed requests publish nothing), drift statistics, the active-learning ranking,
SLA risk, training and evaluation on synthetic data, and end-to-end API tests against a temporary SQLite database.
The tests use a small classifier trained in the fixture, so they do not need the dataset; one test uses the real
embedding model and is skipped when it is not downloaded.

## Project layout

```
triage/
  app.py               FastAPI app, API routes, WebSocket
  service.py           the pipeline: ingest, analyse, dedup, route, assign, audit, notify
  parsing/             email, GitHub webhook, field extraction, language
  classify/            model, calibration, training and evaluation, LLM clients
  routing/             rules engine, teams and assignment
  dedup.py embeddings.py audit.py live.py monitoring.py sla_risk.py notify.py db.py
  web/                 dashboard views, templates, CSS, live.js
config/                rules.yaml, teams.yaml
scripts/               download, train, experiments, demo seed, screenshots
eval/                  hand-labelled duplicate pairs
docs/                  metrics, experiments, screenshots
```

## Limitations

- **The training data is synthetic** and its labels are partly arbitrary between similar queues. The demo tickets are
  hand-written and look different from the training data, so most of them land in review. A real deployment would
  need training on its own historical tickets; the override-to-training loop exists for that, but no retraining with
  real feedback has been measured.
- **Non-commercial license.** The dataset is CC BY-NC 4.0, so the trained model inherits that restriction.
- **Extraction and sentiment are rules and lexicons**, tested on hand-written examples, not measured on a labelled set.
- **The SLA risk estimate is a heuristic** (queue position times median response time, exponential wait), not a
  trained model, because there is no response-time history to learn from. SLA clocks ignore business hours.
- **LLM clients** are tested against a mock transport only, not against the real APIs.
- **Live updates are single-process.** The broadcaster lives in memory; several server workers would need a shared
  channel such as Redis pub/sub. SQLite is fine for a demo and small teams, not for concurrent heavy writes.
- **Drift alerts** use the predicted label mix, which can move for harmless reasons (a product launch, a quiet
  week); they are a prompt to look, not proof the model got worse.
- **No authentication** on the dashboard or API.
- The audit chain detects tampering by anyone without the ability to recompute every later hash; it is not signed.

## License

MIT. See [LICENSE](LICENSE).
