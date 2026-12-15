# Model metrics

Model version `20261214-061043`. Fitted on 19489 tickets, calibrated on 3248, evaluated on 5685 held-out tickets. Split: stratified group k-fold, near-duplicate groups at cosine >= 0.8 (23527 groups, seed 42), so paraphrased variants of a test ticket never appear in training. Languages (detected from the text): en: 19645, de: 8777. TF-IDF vocabulary: 60000 uni/bigrams. Embedding blend: yes.

| Label | Accuracy | Macro F1 | Majority-class macro F1 | C | TF-IDF weight | ECE raw | ECE temperature | ECE calibrated |
|---|---|---|---|---|---|---|---|---|
| category | 0.840 | 0.853 | 0.141 | 8.0 | 0.75 | 0.027 | 0.022 (T=0.74) | 0.020 |
| priority | 0.548 | 0.526 | 0.191 | 32.0 | 0.5 | 0.016 | 0.010 (T=1.10) | 0.026 |
| team | 0.474 | 0.433 | 0.045 | 32.0 | 1.0 | 0.095 | 0.021 (T=1.30) | 0.021 |

## Per language

| Label | Language | n | Accuracy | Macro F1 |
|---|---|---|---|---|
| category | de | 1736 | 0.851 | 0.851 |
| category | en | 3949 | 0.835 | 0.853 |
| priority | de | 1736 | 0.543 | 0.521 |
| priority | en | 3949 | 0.551 | 0.528 |
| team | de | 1736 | 0.431 | 0.376 |
| team | en | 3949 | 0.493 | 0.458 |

## Calibrated confidence threshold vs accuracy

Share of held-out tickets whose calibrated confidence is at or above the threshold, and accuracy on that share.
The review rule sends a ticket to a person when calibrated team confidence is below 0.5.

| Threshold | category coverage | category accuracy | priority coverage | priority accuracy | team coverage | team accuracy |
|---|---|---|---|---|---|---|
| 0.3 | 1.00 | 0.840 | 0.98 | 0.552 | 0.92 | 0.494 |
| 0.4 | 1.00 | 0.840 | 0.91 | 0.565 | 0.59 | 0.588 |
| 0.5 | 0.98 | 0.847 | 0.50 | 0.639 | 0.31 | 0.710 |
| 0.6 | 0.89 | 0.875 | 0.23 | 0.691 | 0.19 | 0.777 |
| 0.7 | 0.85 | 0.888 | 0.10 | 0.763 | 0.12 | 0.838 |
| 0.8 | 0.59 | 0.961 | 0.03 | 0.878 | 0.05 | 0.965 |

## category

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Change | 0.989 | 0.969 | 0.979 | 580 |
| Incident | 0.803 | 0.796 | 0.799 | 2223 |
| Problem | 0.633 | 0.644 | 0.638 | 1211 |
| Request | 0.990 | 0.996 | 0.993 | 1671 |

Confusion matrix (rows = true, columns = predicted):

| true \ pred | Change | Incident | Problem | Request |
|---|---|---|---|---|
| Change | 562 | 5 | 1 | 12 |
| Incident | 2 | 1769 | 450 | 2 |
| Problem | 1 | 428 | 780 | 2 |
| Request | 3 | 1 | 2 | 1665 |

## priority

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| P1 | 0.598 | 0.599 | 0.599 | 2248 |
| P2 | 0.558 | 0.569 | 0.563 | 2291 |
| P3 | 0.425 | 0.408 | 0.417 | 1146 |

Confusion matrix (rows = true, columns = predicted):

| true \ pred | P1 | P2 | P3 |
|---|---|---|---|
| P1 | 1346 | 636 | 266 |
| P2 | 622 | 1303 | 366 |
| P3 | 281 | 397 | 468 |

## team

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Billing and Payments | 0.720 | 0.654 | 0.686 | 555 |
| Customer Service | 0.403 | 0.464 | 0.432 | 849 |
| General Inquiry | 0.706 | 0.148 | 0.245 | 81 |
| Human Resources | 0.581 | 0.219 | 0.318 | 114 |
| IT Support | 0.374 | 0.352 | 0.363 | 681 |
| Product Support | 0.406 | 0.449 | 0.427 | 1044 |
| Returns and Exchanges | 0.483 | 0.303 | 0.373 | 287 |
| Sales and Pre-Sales | 0.383 | 0.268 | 0.315 | 183 |
| Service Outages and Maintenance | 0.708 | 0.596 | 0.648 | 228 |
| Technical Support | 0.498 | 0.553 | 0.524 | 1663 |

Confusion matrix (rows = true, columns = predicted):

| true \ pred | BP | CS | GI | HR | IS | PS | RE | SPS | SOM | TS |
|---|---|---|---|---|---|---|---|---|---|---|
| BP | 363 | 43 | 1 | 0 | 19 | 47 | 13 | 8 | 4 | 57 |
| CS | 44 | 394 | 0 | 1 | 62 | 128 | 18 | 16 | 6 | 180 |
| GI | 2 | 17 | 12 | 0 | 6 | 22 | 2 | 3 | 0 | 17 |
| HR | 7 | 12 | 0 | 25 | 9 | 20 | 2 | 2 | 1 | 36 |
| IS | 12 | 63 | 0 | 2 | 240 | 86 | 10 | 11 | 8 | 249 |
| PS | 28 | 150 | 1 | 5 | 87 | 469 | 21 | 14 | 8 | 261 |
| RE | 13 | 45 | 1 | 2 | 14 | 56 | 87 | 7 | 1 | 61 |
| SPS | 9 | 51 | 0 | 1 | 9 | 37 | 10 | 49 | 0 | 17 |
| SOM | 0 | 7 | 0 | 0 | 13 | 19 | 2 | 1 | 136 | 50 |
| TS | 26 | 195 | 2 | 7 | 183 | 271 | 15 | 17 | 28 | 919 |
