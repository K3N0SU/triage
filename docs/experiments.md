# Experiments

28422 tickets (detected language: {'en': 19645, 'de': 8777}). Group-aware split, seed 42: fit 19489, calibration 3248, test 5685.

## Model comparison

Macro F1 on the held-out test split (accuracy in brackets). Same split and labels for every row.

| Model | Category | Priority | Team | Team, English | Team, German | Fit time | Notes |
|---|---|---|---|---|---|---|---|
| Majority class | 0.141 (0.391) | 0.191 (0.403) | 0.045 (0.293) | 0.046 | 0.044 | 0.0s | always predicts the most common training label |
| Complement naive Bayes, word TF-IDF | 0.711 (0.780) | 0.485 (0.515) | 0.340 (0.435) | 0.336 | 0.340 | 0.1s | alpha 0.3 |
| Linear SVM, word TF-IDF | 0.845 (0.839) | 0.520 (0.544) | 0.444 (0.466) | 0.467 | 0.394 | 2.2s | C 0.5, balanced |
| Logistic regression, word TF-IDF | 0.851 (0.841) | 0.523 (0.545) | 0.432 (0.469) | 0.458 | 0.374 | 22.7s | production TF-IDF head, C 16 |
| Logistic regression, word + char TF-IDF | 0.854 (0.842) | 0.527 (0.548) | 0.443 (0.475) | 0.451 | 0.421 | 112.3s | char_wb 2-5 grams added, C 16 |
| Logistic regression, MiniLM embeddings | 0.805 (0.779) | 0.410 (0.417) | 0.254 (0.268) | 0.262 | 0.238 | 3.1s | frozen multilingual MiniLM-L12, int8 ONNX, C 4 |
| Blend: word TF-IDF LR + embedding LR | 0.854 (0.842) | 0.526 (0.546) | 0.440 (0.471) | 0.457 | 0.403 | 0.1s | TF-IDF weight per head chosen on calibration split: category 0.75, priority 0.5, team 0.75 |

The optional LLM path was not scored: no provider key was available when this was run. `python scripts/experiments.py --llm-sample 200` scores it once `TRIAGE_LLM_PROVIDER`, `TRIAGE_LLM_MODEL` and `TRIAGE_LLM_API_KEY` are set.

## Active learning (simulation)

Start from 300 random labelled tickets from the fit pool (19489 tickets), add 300 per round chosen by each strategy, retrain the team head (word TF-IDF logistic regression) and score team macro F1 on the test split. Mean of seeds [0, 1].

| Labelled | random | margin | entropy |
|---|---|---|---|
| 300 | 0.139 | 0.139 | 0.139 |
| 600 | 0.181 | 0.189 | 0.156 |
| 900 | 0.216 | 0.210 | 0.182 |
| 1200 | 0.238 | 0.230 | 0.207 |
| 1500 | 0.252 | 0.244 | 0.237 |
| 1800 | 0.267 | 0.261 | 0.256 |
| 2100 | 0.282 | 0.269 | 0.271 |
| 2400 | 0.285 | 0.275 | 0.289 |
| 2700 | 0.287 | 0.283 | 0.297 |
| 3000 | 0.296 | 0.286 | 0.306 |
| 3300 | 0.305 | 0.289 | 0.312 |

## Duplicate detection

Hand-written pair set `eval/duplicate_pairs.jsonl`: 50 pairs, 24 duplicates, 11 English/German pairs. Written by the author of this project, small, and the thresholds were picked by looking at it, so these numbers are optimistic.

| Method | Precision | Recall | F1 | Same-language F1 | Cross-language F1 |
|---|---|---|---|---|---|
| lexical >= 0.6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| semantic >= 0.7 | 0.82 | 0.75 | 0.78 | 0.74 | 0.91 |
| lexical or semantic (production) | 0.82 | 0.75 | 0.78 | 0.74 | 0.91 |

Because the semantic threshold was tuned on these pairs, a fairer number: choosing the threshold on a random half and scoring on the other half (200 repeats) gives F1 0.78 ± 0.07 (median chosen threshold 0.65).

F1 by threshold:

| Threshold | lexical | semantic |
|---|---|---|
| 0.30 | 0.45 | 0.68 |
| 0.35 | 0.39 | 0.71 |
| 0.40 | 0.24 | 0.74 |
| 0.45 | 0.14 | 0.75 |
| 0.50 | 0.14 | 0.74 |
| 0.55 | 0.08 | 0.76 |
| 0.60 | 0.00 | 0.80 |
| 0.65 | 0.00 | 0.82 |
| 0.70 | 0.00 | 0.78 |
| 0.75 | 0.00 | 0.70 |
| 0.80 | 0.00 | 0.63 |
| 0.85 | 0.00 | 0.34 |
| 0.90 | 0.00 | 0.15 |
| 0.95 | 0.00 | 0.00 |
