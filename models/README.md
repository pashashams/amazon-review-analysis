# Model card

Fitted models are not stored in Git. Their vocabularies come from review text, and one command rebuilds them. `data/processed/phase3/`, `phase4/` and `phase5/` hold the local files after a run.

## Models

| Name in the tables | Input | Estimator | Rebuilt by |
|---|---|---|---|
| `text` | Review title and body, TF-IDF words and word pairs, 8,000 terms | Logistic regression, C = 4, balanced classes, threshold 0.45 | `src/phase3_train.py` |
| `all` | Text, catalog, product picture, user history, time | Logistic regression on weighted blocks | `src/phase4_train.py` |
| `starbert_zero_shot` | Review text | Released star-rating BERT, P(4) + P(5) against a threshold chosen on Validation | `src/phase5_train.py` |
| `text+starbert` | TF-IDF text and the five star probabilities | Logistic regression | `src/phase5_train.py` |

Settings and file hashes are in the locked plans of [Phase 3](../reports/phase3/frozen_plan.json), [Phase 4](../reports/phase4/frozen_plan.json) and [Phase 5](../reports/final/frozen_plan.json). Scores are in the [final benchmark](../reports/final/benchmark.csv).

## Pretrained parts

| Part | Source, pinned revision in [configs/phase5.json](../configs/phase5.json) or [configs/phase4.json](../configs/phase4.json) | License stated by the publisher |
|---|---|---|
| Star-rating BERT | `nlptown/bert-base-multilingual-uncased-sentiment`, int8 ONNX export by `Xenova` | MIT |
| Sentence embedding | `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 |
| Picture embedding | CLIP ViT-B/32, ONNX export by `Xenova` | See the original model page |

The star model was trained by its authors on about 150,000 English product reviews. Their card does not name the source, so overlap with our reviews cannot be excluded. Its weights were published on 2020-02-14. [starbert_release_check.csv](../reports/final/starbert_release_check.csv) repeats the comparison on reviews written after that date.

## Intended use

Ordering customer feedback for a person to read, and teaching leakage-safe evaluation.

## Not intended for

Removing or hiding reviews automatically, scoring users, sellers or staff, detecting fake reviews, or judging product safety.

## Known limits

- The sample is a third-party filtered subset of one category in English. It does not represent all Amazon reviews.
- Mixed reviews with three or four stars hold most errors.
- One short added sentence can move a review into or out of the queue. See [robustness.csv](../reports/final/robustness.csv) and [behaviour.csv](../reports/final/behaviour.csv).
- Probabilities need the calibration in the plan before they enter a cost rule.

Load only model files that you built yourself. A joblib file can run code when it is opened.
