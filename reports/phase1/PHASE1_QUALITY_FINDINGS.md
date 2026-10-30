# Phase 1 — Data Quality Findings and Decision Log

**Scope:** Third-party, prefiltered Amazon Reviews'23 `All_Beauty` subset (`debolut/amazon-reviews-2023-all-beauty-sample`). Statistics here come from `quality_summary.json` and `missingness.csv` **before deduplication**. This sample is not a random, representative sample of all Amazon reviews.

## Audited data

| Measure | Result |
|---|---:|
| Review rows | 12,219 |
| Metadata product records | 2,216 |
| Unique users | 2,087 |
| Unique reviewed products | 2,216 |
| Reviews linked to metadata | 100% |
| Invalid ratings | 0 |
| Invalid dates | 0 |
| Date span | 2004–2023 |
| Reviews with missing text | 21 (0.17%) |
| Exact duplicate review rows | 2,027 (16.59%) |
| User–product pairs with more than one review | 943 |
| Duplicate metadata records / product identifiers | 0 / 0 |
| Products lacking usable price | 1,785 / 2,216 (80.55%) |
| Reviews whose linked product has price | 20.9% |
| Metadata missing `store` | 107 / 2,216 (4.83%) |
| Metadata missing `title` | 1 / 2,216 (0.05%) |
| Completely missing fields | `author`, `subtitle`, `bought_together` |

**Original rating frequencies:** 1★ 671, 2★ 521, 3★ 1,269, 4★ 2,756, 5★ 7,002. For a provisional binary task, 4–5★ = 9,758 (79.86%) vs. 1–3★ = 2,461 (20.14%). A majority-class classifier would obtain 79.86% accuracy **on this uncleaned sample**; this is a reference, not a fitted or tested model result. Recompute after deduplication and on the training split.

**Review text:** mean 83.96 words; median 58; 95th percentile 247; 11 reviews above 1,000 words. Do not automatically remove long reviews.

**Product price among nonmissing values:** 431 numeric values, min $0.97, median $18, max $351; no nonpositive or unparseable nonempty values were flagged. This is a conditional summary of the available prices, not of all products.

## Decisions (before modeling)

1. **Exact duplicates:** Keep raw files intact. Create a separate analysis file removing only rows with identical complete JSON content. Expected after deduplication: 10,192 rows, to be verified by rerunning analysis.
2. **Repeated user–product pairs:** Do not discard simply because the same user reviewed the same product more than once; some records may be distinct.
3. **Missing text:** Preserve in the audit. Decide how to handle 21 textless rows only when preparing the text model; do not drop them silently.
4. **Price:** Do not fill 80.55% missing prices indiscriminately with a mean. Assess whether missingness correlates with product metadata/time. Prefer the more widely available product `title` or `store` for the structured-information comparison, subject to the leakage and time checks.
5. **Potential leakage:** Exclude review `rating` and product `average_rating` / `rating_number` from predictors; they may directly encode the target or future information. `helpful_vote` is post-review behavior. Prefer product-group holdout by `item_id`; apply vocabulary building and any imputation on training data only.
6. **Nested metadata:** A column such as `images`, `categories` or `description` can be non-null without offering useful content. The current audit checks whether it is populated, not the validity of image URLs or information quality. Re-evaluate before modeling.
7. **Sampling bias:** The third-party 3-core and recency filters may bias ratings, activity levels and time coverage. Report this explicitly; do not generalize to all Amazon customers. Confirm acceptability of this external prepared subset with teaching staff for final coursework.
8. **Ethics:** Treat user identifiers as pseudonymous analysis keys only. Avoid identification attempts and causal claims from correlations.

## Next checks

- Run `src/prepare_phase1.py` to produce `data/processed/reviews_deduplicated.jsonl.gz` and `reports/phase1/dedup_summary.json`.
- Verify class balance **after** deduplication.
- Perform EDA using the deduplicated analysis data, while keeping raw-data counts in the data quality report.
- Investigate information *content* and missingness patterns in product metadata and design a group-safe evaluation protocol.

**Source files:** `reports/phase1/quality_summary.json` and `reports/phase1/missingness.csv`, supplied from the student's local audit run.
