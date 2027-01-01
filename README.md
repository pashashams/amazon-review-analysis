# Amazon Review Analysis

**A reproducible machine learning study of Amazon Reviews’23 (All_Beauty)**

An end-to-end data analysis course project exploring whether review text, catalog metadata, product images, user history and time help distinguish lower-rated (1–3 star) from higher-rated (4–5 star) reviews on previously unseen products.

`Python` · `scikit-learn` · `pandas` · `NLP` · `TF-IDF` · `Exploratory Data Analysis` · `Multimodal Learning`

## Results at a glance

| 10,192 | 2,216 | 0.8113 | 0.8676 |
| :---: | :---: | :---: | :---: |
| Deduplicated reviews | Products | Test macro-F1, TF-IDF text model | Test macro-F1, with a pretrained star-rating BERT |

![From the majority rule to a pretrained model on reviews of unseen products](figures/final/04_benchmark.png)

- **Extra sources did not help.** Catalog fields, product pictures, user history and time added no reliable macro-F1 to review text. This held for the simple model (−0.0024, 95% interval [−0.0188, +0.0136]) and next to BERT (+0.0062 [−0.0048, +0.0179]).
- **A better text model did help.** A star-rating BERT released by others cut Test errors from 190 to 124. The gain also holds on reviews written after that model was published.
- **Mixed reviews set the limit.** 57% of the text model's errors are reviews that praise and criticise at once. Three-star reviews stay near 37% error with both models.

Test holds 1,615 reviews of 333 products that no model saw in training. All numbers describe a third-party, prefiltered sample of Amazon Reviews’23. They are not claims about all Amazon reviews. Phases 4 and 5 reuse the Phase 3 test holdout, so their results are reused-holdout checks.

**Start here:** [final report (Persian, PDF)](reports/final/final_report.pdf) · [data notebook](notebooks/01_data_and_eda.ipynb) · [model and results notebook](notebooks/02_models_and_results.ipynb) · [model card](models/README.md)

## Project workflow

| Phase | Focus | Deliverables |
| :--- | :--- | :--- |
| 1 | Data provenance, quality audit and exploratory analysis | [EDA results](reports/phase1/) |
| 2 | Train-only feature engineering, dimensionality reduction and clustering | [Clustering results](reports/phase2/) |
| 3 | Product-disjoint predictive modeling and evaluation | [Benchmark](reports/phase3/benchmark.csv) · [Report (FA)](reports/phase3.pdf) |
| 4 | Multimodal ablation, interpretation and decision analysis | [Results](reports/phase4/) · [Report (FA)](reports/phase4.pdf) |
| 5 | Strong baseline, cold start, time shift, robustness, error taxonomy and the final report | [Results](reports/final/) · [Final report (FA)](reports/final/final_report.pdf) |

**What makes the study rigorous:** product-disjoint Train/Validation/Test splits, Train-only transformations, validation-based model selection, frozen experimental plans, paired product bootstrap intervals and automated validation checks. The recorded validators report 74 checks passed for Phase 3, 26 for Phase 4 and 39 for the final phase.

## Reproduce the analysis

```powershell
python -m pip install -r requirements.txt -c configs/phase5_versions.txt
python src/run_all.py --list          # show every step
python src/run_all.py                 # raw download to final report
python src/run_all.py --from phase5   # final phase only, earlier outputs must exist
```

- Python 3.11 on a normal CPU. The run downloads about 800 MB in total: data, product thumbnails and three pretrained encoders, each pinned and hash-checked. The 39 steps took 30 minutes in a clean clone on a 4-core CPU, with pictures, encoder files and most text vectors already in place. Encoding every text again adds up to about an hour.
- Report pages are printed with an installed Chrome or Edge.
- The [data guide](data/README.md) explains the sample. Raw reviews, pictures, fitted models and private example text are excluded from Git.
- Read the [project card](PROJECT_CARD.md) for scope and limitations and the [AI usage record](AI_USAGE.md) for transparency.

---

## Technical documentation

Preserved experimental details, phase results, methodology, limitations and reproduction steps follow.

## Phase 5 · Final experiments

[Final report](reports/final/final_report.pdf) · [Editable report](reports/final/final_report.md) · [Result tables](reports/final/) · [Settings](configs/phase5.json) · [Locked plan](reports/final/frozen_plan.json) · [Checks](reports/final/final_validation.json)

| Model | Validation macro-F1 | Test macro-F1 | ROC-AUC | Lower AP |
|---|---:|---:|---:|---:|
| Sentence embedding (MiniLM) + LR | 0.7525 | 0.7878 | 0.8888 | 0.6702 |
| TF-IDF text + LR (Phase 3) | 0.8097 | 0.8113 | 0.9198 | 0.7451 |
| TF-IDF + sentence embedding | 0.8200 | 0.8144 | 0.9300 | 0.7647 |
| Star-rating BERT as released, threshold only | 0.8792 | 0.8674 | 0.9626 | 0.8624 |
| **TF-IDF + BERT stars (Validation choice)** | 0.8818 | 0.8676 | 0.9629 | 0.8661 |
| Five sources + BERT stars | 0.8795 | 0.8737 | 0.9636 | 0.8672 |

- **Contamination check.** The star model's authors do not name their training source. On 1,322 Test reviews written after its release on 2020-02-14, the released model still beats the Phase 3 model by 0.0538 macro-F1 [0.0271, 0.0832].
- **Cold start.** With equal training size, text loses less than 0.01 ROC-AUC on unseen products or users. Catalog fields fall from 0.605 to 0.517 on unseen products, and user history from 0.603 to 0.489 on unseen users. Both are then no better than chance.
- **Time.** Training on reviews up to 2020 is not clearly worse for 2022-2023 than training on all years (−0.0033 macro-F1 [−0.0231, +0.0175]). Training on recent reviews only is not better either.
- **Errors.** Of 190 text-model errors, 108 are mixed reviews and 65 have a clear tone that the model misread. The pretrained model fixes 56 of those 65 but only half of the mixed ones.
- **Decision.** If a missed low rating costs five needless reads, the new model misses 34 low ratings with 131 needless reads. The Phase 3 model misses 46 with 241.
- **Text changes.** Typos in 20% of the words do not clearly hurt the star-rating BERT (−0.0087 macro-F1 [−0.0242, +0.0074]). Losing 30% of the words does (−0.0618 [−0.0844, −0.0374]). One added negative sentence brings 144 more reviews into the queue of the chosen model. One added positive sentence takes 21 of its 266 out.

The plan was committed at `d7c0322` before the new models scored Test. The search range was widened twice before that, on Validation scores only, because optima sat on its edge. The codes behind the error types are one AI assistant's blinded reading of 250 reviews, not human labels.

## Phase 4 · Interpretation, multimodal ablation and decisions

[Persian report](reports/phase4.pdf) · [Editable report](reports/phase4_report.md) · [Result tables](reports/phase4/) · [Settings](configs/phase4.json) · [Locked plan](reports/phase4/frozen_plan.json) · [Checks](reports/phase4/final_validation.json)

What did the selected text model learn, where does it fail, and does any other source help? Three new sources (product image, user history, time) join review text and catalog fields.

| Input | Validation macro-F1 | Test macro-F1 | ROC-AUC | Lower AP |
|---|---:|---:|---:|---:|
| **Review text (Phase 3 model)** | 0.8097 | 0.8113 | 0.9198 | 0.7451 |
| Catalog + image + history + time, no text | 0.5800 | 0.5507 | 0.6340 | 0.3044 |
| All five sources, early fusion | 0.8095 | 0.8089 | 0.9175 | 0.7420 |
| All five sources, late fusion | 0.8040 | 0.8038 | 0.9215 | 0.7519 |

- **Fusion.** All five sources minus text: −0.0024 macro-F1, 95% interval [−0.0188, +0.0136]. Repeated product-grouped CV on Train + Validation agrees that no added source gives a clear gain.
- **Interpretation.** Negation and contrast drive the model. Removing stop words, which include `not` and `but`, costs 0.0327 macro-F1. Deleting the five strongest terms changes 36.4% of decisions, against 3.2% for five random terms.
- **Failure.** Reviews with contrast words have 9.5 points more error. With the same star mix the gap is 3.0 points and its interval includes zero.
- **Decision.** If one missed low rating costs five needless reads, the calibrated cost rule misses 46 low ratings where the Phase 3 threshold misses 85, for 136 more needless reads. The cost ratio is an assumption. The cost advantage is not conclusive at 5 and is clear at 10.
- **Correction.** Phase 1 reported no usable image URLs because its extractor missed a nested string. Pictures were embedded for 2,201 of 2,216 products.

### Reproduce Phase 4

Run Phase 3 training and evaluation first. The image step downloads about 370 MB (encoder and thumbnails) from Hugging Face and Amazon's image host. Everything else runs offline on CPU, in a few minutes.

```powershell
python -m pip install -r requirements.txt -c configs/phase4_versions.txt
python src/phase4_images.py       # CLIP ViT-B/32 embeddings, SHA-256 checked
python src/phase4_train.py        # Train fit, Validation choice, compares with the locked plan
python src/phase4_devcv.py        # repeated CV without Test
python src/phase4_evaluate.py     # Test tables: benchmark, sensitivity, subgroups, cost
python src/phase4_explain.py      # coefficients, SHAP, permutation, deletion, cases
python src/phase4_language.py     # aspects, disagreement, change over time
python src/phase4_figures.py
python src/render_phase4_report.py
python src/phase4_validate.py
```

The plan was committed at `310a98a` before Phase 4 models scored Test. The paired cost comparison between the two threshold rules was added afterwards. Test had already been opened in Phase 3, so its results are a reused-holdout check. Two tables, `aspect_audit.csv` and `mismatch_audit.csv`, record an AI assistant's reading of Train samples. They are not independent human labels and the scripts do not regenerate them.

## Phase 3 · Predictive modeling on unseen products

[Persian benchmark report](reports/phase3.pdf) · [Editable report](reports/phase3_report.md) · [All results](reports/phase3/benchmark.csv) · [Experiment settings](configs/phase3.json) · [Validation checks](reports/phase3/final_validation.json)

Can review text and product information distinguish 1–3 from 4–5 stars when the recorded rating is hidden? On **1,615 reviews of 333 held-out products**, the validation-selected text logistic regression found **217 of 302** lower-rated reviews and flagged 105 higher-rated ones. Structured information added to text did not give a reliable improvement. The paired difference in macro-F1 was **−0.0057** with a 95% product bootstrap interval of **[−0.0178, +0.0057]**.

| Model | Validation macro-F1 | Test macro-F1 | Lower recall | Lower AP |
|---|---:|---:|---:|---:|
| Train majority | 0.4519 | 0.4484 | 0.0000 | 0.1870 |
| LR, structured product fields | 0.5314 | 0.4923 | 0.1556 | 0.2009 |
| **LR, review text (selected)** | **0.8097** | **0.8113** | **0.7185** | **0.7451** |
| LR, text + structured | 0.8027 | 0.8056 | 0.6689 | 0.7424 |
| LR, text + structured + product copy | 0.8037 | 0.8108 | 0.7152 | 0.7417 |
| Linear SVM, review text | 0.8028 | 0.8127 | 0.7119 | 0.7414 |
| Extra Trees, review text | 0.7768 | 0.7781 | 0.6523 | 0.6865 |

The full benchmark contains the majority rule, 11 tuned models and 3 fixed controls. The slightly higher SVM test score did not change the validation-based choice. The dataset contains repeated users and metadata of uncertain vintage. This is a product cold-start evaluation on a filtered subset. It does not measure future performance or guarantee new-user generalization.

### Reproduce Phase 3 directly

Use Python 3.11 and the two input files described in [the data guide](data/README.md). The existing `amazon_beauty_phase1_sample.zip` supplies both files. For a fresh download use [the Colab notebook](notebooks/get_beauty_sample.ipynb). Only the analysis and reporting packages go into the local environment. Run from the repository root. The fixed manifest is already tracked. Phase 2 caches and the private assignment PDF are unnecessary for Phase 3.

```powershell
python -m pip install -r requirements.txt -c configs/phase3_versions.txt
python src/prepare_phase1.py
python src/phase3_train.py
python src/phase3_evaluate.py
python src/phase3_figures.py
python src/render_phase3_report.py
python src/phase3_validate.py
```

The analytical run was tested with Python 3.11.3 on Windows and CPU. Exact numeric package versions are in [environment.json](reports/phase3/environment.json). Report rendering uses an installed Chrome or Edge with Tahoma, plus ReportLab for page headers and numbering. The PDF is already included. The validator reads the PDF and the local scores produced by evaluation.

### Experimental record

1. The [Phase 1 manifest](configs/product_group_split_v1.csv) separates products. Train has 7,090 reviews, Validation 1,487 and Test 1,615. Training checks full-file hashes and membership counts. Only Train and Validation rows enter development. Ratings 1–3 map to 0, ratings 4–5 to 1. The score threshold applies to class 1. AP and trapezoidal PR-AUC are reported separately for both classes.
2. [Feature construction](src/phase3_data.py) cleans HTML, masks common explicit star expressions and keeps negation. The Train-only blocks are review TF-IDF, categorical and numeric product fields, and optional product TF-IDF. Each nonzero block has unit L2 norm before weighted sparse concatenation. Product title, description and bullets are excluded from the structured-only model. No IDs, aggregate ratings, vote counts, review context, cluster assignments or target-derived variables are features.
3. [Training](src/phase3_train.py) uses seed 42. It scores all [397 validation settings](reports/phase3/validation_grid.csv), including thresholds. Ties use grid order. The [frozen panel](reports/phase3/frozen_plan.json) was committed at `994860e` before test evaluation. A rerun stops if the training files, normalized inputs or chosen parameters disagree with the published lock. Check versions and source bytes if this happens. Do not use the exposed Test results to change the search.
4. [Evaluation](src/phase3_evaluate.py) applies the Train-fitted models unchanged. [Intervals](reports/phase3/intervals.csv) use 2,000 paired product draws with seed 31415. Each review has equal weight within a draw. These intervals condition on the fitted models. They do not account for shared users across products, retraining or multiple comparisons. [Subgroups](reports/phase3/subgroups.csv) omit intervals below 10 products or 10 observations in either class. The small Premium Beauty group has only 8 products.
5. [Overlap checks](reports/phase3/overlap.csv) compare normalized tokens and five-word shingle sets. Excluding five overlapping test reviews gave 0.8107 for text and 0.8049 for fusion. [Errors by star](reports/phase3/errors_by_star.csv) and [anonymous case summaries](reports/phase3/error_cases.csv) support the Persian discussion. A case code records true stars and rank by distance from the threshold. It contains no source row or user key.
6. Fitted models, row scores and private example text are confined to ignored `data/processed/phase3/`. Load only locally generated joblib files. The [figures](figures/phase3/) and public summaries can be rebuilt without publishing the underlying records.

Earlier releases are tagged `phase-1` and `phase-2`. The Phase 2 validator recorded 77 passing checks before release, including a historical check for an absent tag. Its release check predates the creation of `phase-2`. The current Phase 3 validator is independent of that check.

## Source and scope

- Original project: https://amazon-reviews-2023.github.io/main.html
- Subset used in this repository: https://huggingface.co/datasets/debolut/amazon-reviews-2023-all-beauty-sample
- The working subset was downloaded and converted from Parquet to `.jsonl.gz` using a Google Colab notebook. It is a **third-party prefiltered, non-random subset**; do not generalize results to all Amazon reviews. Verify acceptability for Track B with the course team.
- Review-to-product join key in the supplied subset: `item_id` (do not silently replace with `parent_asin` from the original schema).

## Dataset placement (not tracked by Git)

Place source files under `data/`:

```text
data/reviews_sample.jsonl.gz
data/meta_sample.jsonl.gz
```

The processed file `data/processed/reviews_deduplicated.jsonl.gz` is generated by the preparation script. These data files are excluded by `.gitignore`. The sample extraction strategy is controlled by its third-party publisher; the downloaded Colab notebook and its provenance should be retained if required for independent reproduction.

## How to reproduce Phase 1 (Python 3.11+)

From the repository root on Windows PowerShell:

```powershell
python -m pip install matplotlib
python .\src\inspect_sample.py
python .\src\audit_quality.py
python .\src\prepare_phase1.py
python .\src\phase1_eda.py
python .\src\phase1_modality_split_audit.py
python .\src\phase1_text_audit.py
```

The scripts in `src/` read local input files and save auditable results under `reports/phase1/`, plots under `figures/phase1/`, and a product-group split manifest under `configs/`. Raw input files remain unchanged. Phase 3 reuses the committed split.

## Observed Phase-1 findings

- Raw: **12,219 reviews**, **2,216 products**, **2,087 unique users**.
- Removed **2,027 exact duplicate rows**, leaving **10,192 reviews**.
- Rating distribution after dedup: **8,371 (82.13%) high (4-5 stars)** vs **1,821 (17.87%) lower (1-3 stars)**.
- Known product prices: **431 / 2,216 products (19.45%)** and **1,995 / 10,192 reviews (19.57%)**.
- Review text available: **10,182 / 10,192 (99.90%)**; median 68 words.
- Unicode audit: **27 reviews with zero-width/BOM**, **0 replacement chars**, **0 unusual control chars**. Unicode names are not reliable language identification.
- Product-disjoint split: Train 7,090 reviews / 1,551 products; Validation 1,487 / 332; Test 1,615 / 333. The same product is not shared across partitions; users may overlap.
- Category values and image references reported by automated extraction should be interpreted cautiously; nested metadata fields can exist without usable content.

## Phase 2 protocol

The fixed product-disjoint split is never regenerated or modified. All learned text vocabularies, scalers, imputers, dimensionality reducers, cluster models, and parameter choices are fitted or selected on Train only.

| Partition | Reviews | Products | Permitted Phase-2 use |
|---|---:|---:|---|
| Train | 7,090 | 1,551 | Fit transformations; select and fit clusters; descriptive post-hoc interpretation |
| Validation | 1,487 | 332 | Transform and assign to already-frozen clusters only |
| Test | 1,615 | 333 | Locked; IDs may be read only for source-join and split-integrity assertions |

There is zero product overlap between the three partitions. Ratings, `target_high_rating`, product `average_rating`, and `rating_number` never enter the dimensionality-reduction or clustering representations. Train ratings are used only after clustering for descriptive cluster profiles. Validation ratings are not used for selection or metrics, and Test is not fitted, transformed, clustered, tuned, interpreted, or evaluated.

Reproducibility constants:

- Main random seed: `42`.
- K-means stability seeds: `42`, `52`, `62`.
- 80% Train subsample-stability seeds: `142`, `152`, `162`.
- Candidate cluster counts: `2, 3, 4, 5, 6, 8, 10, 12`.

## Phase 2 final feature representations

The final pipeline keeps review and product information separate until explicitly weighted fusion. Exactly four independent `TruncatedSVD` models are fitted on Train—one per feature block—then each block is row-L2-normalized and combined with equal block weights (`1/sqrt(2)` per member of a pair) so feature count or raw numeric scale does not determine dominance. Three additional two-dimensional PCA models are fitted only to draw the Review-side, Product-side, and Combined projections; PCA coordinates are not clustering inputs.

| Block | Train input | Reduced dimensions | Explained variance |
|---|---:|---:|---:|
| Clean review TF-IDF | 8,000 | 64 | 13.3793% |
| Review context | 13 (11 after removing 2 Train-constant columns) | 10 | 99.9609% |
| Product-text TF-IDF | 3,000 | 32 | 21.4801% |
| Structured product features | 204 | 32 | 95.1764% |

The earlier feature-engineering milestone reported 12 Review-context columns. The final rerun added Train-referenced `review_age_days_from_train_max`, bringing the executed input to 13; two Train-constant columns were then removed and the remaining 11 columns were reduced to 10. All final artifacts and results use this `13 → 11 → 10` path.

The resulting representations are Review-side `74`, Product-side `64`, and Combined `138` dimensions. HTML line-break artifacts were removed from review text; the Train artifact rate changed from 28.60% before cleaning to 0%. Price remains missing in 80.08% of Train review rows, so explicit missingness indicators and post-hoc dominance diagnostics are retained rather than treating imputation as observed price.

## Phase 2 final clustering results

`MiniBatchKMeans` was compared across all candidate `k` values using sampled Train silhouette, cluster-size and entropy safeguards, three-seed stability, and an 80% Train subsampling check. Validation was predicted only after each final Train model was frozen.

| Representation | Chosen k | Sampled silhouette | Mean seed ARI | Mean 80% subsample ARI | Train cluster sizes |
|---|---:|---:|---:|---:|---|
| Review-side | 2 | 0.089417 | 0.351053 | 0.637831 | 3,786 / 3,304 |
| Product-side | 2 | 0.151227 | 0.998427 | 0.980207 | 1,917 / 5,173 |
| Combined | 2 | 0.072233 | 0.385368 | 0.325931 | 5,105 / 1,985 |

All three selections occur at the lower boundary of the searched grid, so `k=2` is a defensible result within the evaluated candidates, not a claim of a global optimum. Product-side clusters are highly reproducible but are partly aligned with price availability: price-missingness NMI is 0.2146 with a 42.20 percentage-point cluster spread. Combined clusters show NMI 0.2392 and a 45.32-point spread. These are classified as material, not strong, under the documented heuristic; no strong missingness dominance was detected.

The review-side partition is semantically more interpretable but less seed-stable. Its clusters contrast longer, usage-oriented reviews (median 117 words; post-hoc high-rating share 80.35%) with shorter, strongly positive reviews (37 words; 84.44%). These rating differences are descriptive and were never clustering inputs. Product-side and Combined post-hoc high-rating shares are much closer, while price availability and product vocabulary remain important distinctions.

Combined weight sensitivity is a central limitation. Moving the Review-side squared-norm share from 0.50 to 0.35 preserved almost the same partition (ARI 0.9795 versus equal weighting) and raised silhouette to 0.0945, whereas a 0.65 Review-side share produced a substantially different partition (ARI 0.0056). A higher silhouette is therefore not treated as proof of better semantic clusters.

## Reproducing Phase 2 (Python 3.11+)

Expected local inputs:

```text
data/reviews_sample.jsonl.gz
data/meta_sample.jsonl.gz
data/processed/reviews_deduplicated.jsonl.gz
configs/product_group_split_v1.csv
da_p.pdf  # local official assignment reference; not an analytical input
```

Install the declared dependencies, then run the pipeline from the repository root in Windows PowerShell:

```powershell
python -m pip install -r .\requirements.txt

# Source, schema, feature-availability, and Train EDA audits
python .\src\phase2_input_audit.py
python .\src\phase2_metadata_schema_audit.py
python .\src\phase2_review_feature_inventory.py
python .\src\phase2_eda.py

# Historical baseline cache retained for auditability; final work uses phase2_fe_* artifacts
python .\src\phase2_preprocessing.py

# Final recommended Phase-2 pipeline
python .\src\phase2_feature_engineering.py
python .\src\phase2_feature_quality_audit.py
python .\src\phase2_fe_dimensionality_reduction.py
python .\src\phase2_fe_pattern_discovery.py

# The editable report must exist before rendering
python .\src\render_phase2_report.py

# Strict release validation: both Markdown and PDF are required
python .\src\phase2_final_validation.py
```

PDF rendering additionally requires a locally installed Google Chrome or Microsoft Edge; the renderer performs no browser download and fails with an actionable message if neither executable is available. The Python dependency ranges are recorded in `requirements.txt`.

During report drafting only, `python .\src\phase2_final_validation.py --allow-missing-report` validates every non-report deliverable and records absent report files as warnings. It is not a substitute for the final strict command.

The final code produces:

- Sparse feature caches, Train-fitted transformers, reduced arrays, cluster models, and labels under ignored `data/processed/phase2_fe_*` paths.
- Machine-readable inventories and audits in `reports/phase2/`, including `feature_engineering_inventory.csv`, `fe_dimensionality_reduction_summary.json`, all `final_clustering_*` tables, and final validation logs.
- Dimensionality-reduction and clustering figures `figures/phase2/16_*.png` through `20_*.png`.
- Editable `reports/phase2_report.md` and rendered/verified `reports/phase2.pdf`.

## Phase 2 script status

| Script group | Role | Status |
|---|---|---|
| `phase2_input_audit.py`, `phase2_metadata_schema_audit.py`, `phase2_review_feature_inventory.py`, `phase2_eda.py` | Source/schema audits and Train-only descriptive evidence | Current supporting analyses |
| `phase2_preprocessing.py` | Original TF-IDF/metadata baseline cache and shared loading utilities | Historical baseline retained; not the final engineered representation |
| `phase2_dimensionality_reduction.py`, `phase2_clustering_combined.py`, `phase2_clustering_modality_comparison.py` | Original text/metadata/combined experiments | Historical; results preserved |
| `phase2_cluster_interpretation.py`, `phase2_cluster_diagnostics.py`, `phase2_clustering_sensitivity.py` | HTML, price, missing-brand, and stability diagnostics for the original experiments | Historical evidence retained |
| `phase2_feature_engineering.py`, `phase2_feature_quality_audit.py` | Final Train-fitted feature blocks and integrity audit | Final recommended pipeline |
| `phase2_fe_dimensionality_reduction.py` | Constant removal, SVD, block normalization/weighting, and three final representations | Final recommended pipeline |
| `phase2_fe_pattern_discovery.py` | Final k search, stability/subsampling/weight sensitivity, interpretation, and representative examples | Final recommended pipeline |
| `render_phase2_report.py`, `phase2_final_validation.py` | PDF render/page verification and fail-closed deliverable validation | Final release checks |

## Phase 2 limitations

- The third-party 3-core/recent-interaction subset is non-random and not representative of all Amazon Reviews'23 or necessarily all `All_Beauty` reviews.
- Product metadata are incomplete and not guaranteed to reflect their state at review time; price is absent for roughly four in five Train review rows.
- SVD discards information, silhouette values are low outside Product-side, and centroid-shaped k-means clusters are only one view of the data.
- Product-side fitting is review-frequency weighted because product features are repeated per review; it is not a one-row-per-product clustering study.
- Cluster IDs are arbitrary, the `k` grid is finite, and the selected boundary value does not prove global optimality.
- Stability does not guarantee semantic usefulness: the highly stable Product-side result still reflects missingness structure.
- Phase 2 makes no predictive, causal, or Test-set performance claim. Supervised results are reported separately in Phase 3.

## Files for submission

- `PROJECT_CARD.md` — the 14 required proposal fields, updated with audited decisions.
- `reports/phase1.pdf` — Phase-1 report (review the final PDF before submission).
- `reports/phase2_report.md` and `reports/phase2.pdf` — editable and rendered Phase-2 report.
- `src/` — reproducible code; `reports/phase1/` and `figures/phase1/` — supporting analysis artifacts.
- `reports/phase2/` and `figures/phase2/` — Phase-2 inventories, parameter/stability results, interpretations, validation logs, and figures.
- `AI_USAGE.md` — AI assistance disclosure and independent validation obligations.

- `reports/phase3.pdf`, `reports/phase3_report.md`, `reports/phase3/`, `figures/phase3/`, `configs/phase3*` and the Phase 3 scripts cover the benchmark, experiments and evaluation.

- `reports/phase4.pdf`, `reports/phase4_report.md`, `reports/phase4/`, `figures/phase4/`, `configs/phase4*` and the Phase 4 scripts cover interpretation, ablation, sensitivity, subgroups and decisions.

Release tags are `phase-1`, `phase-2`, `phase-3` and `phase-4`. The course's final CW submission and oral defense are separate from phase releases.
