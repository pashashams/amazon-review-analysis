# AI_USAGE.md — AI Assistance Record (Phases 1–5)

## Scope and disclosure

**Tool:** ChatGPT / Codex (OpenAI); used as an assistant for interpretation of the course project instructions, planning, Python script drafting and review, statistical summaries, visual design, Git/PowerShell troubleshooting, and drafting the Phase-1 and Phase-2 reports and documentation.

**Phase-1 inputs used for assistance:** The course project PDF, user-provided descriptions and command-line outputs, `quality_summary.json`, `missingness.csv`, `eda_summary.json`, `eda_by_rating.csv`, `eda_by_year.csv`, EDA figure archive, source code made available in the conversation, and the text audit's console summary. During the original Phase-1 work, raw review texts were not supplied to the assistant for direct verification.

**Phase-2 access and inputs:** The coding agent had direct access to this local repository, the official `da_p.pdf`, source code, local data files, fixed split manifest, generated JSON/CSV artifacts, and figures. It executed the Phase-2 scripts locally, inspected their outputs, and rendered and visually checked the 13-page PDF. Local execution is evidence that the code ran in this workspace; it is not a substitute for student review or independent replication.

## Key AI-assisted steps

1. **Project framing and methodological design:** Proposed binary grouping 4-5 vs 1-3 stars, majority-class baseline, macro-F1 and balanced accuracy, three comparison conditions (text-only, product-info-only, fused), product-disjoint split, and a leakage-risk audit.
2. **Collection workaround:** Assisted preparation of a Colab notebook for a third-party filtered Amazon Reviews'23 All_Beauty subset. Choice of this subset introduces a major selection/representativeness limitation.
3. **Phase-1 code drafting and troubleshooting:** Assisted scripts for schema inspection, quality/missingness audit, exact duplicate removal, EDA plots and summaries, modality audit / group-split manifest, and unusual Unicode/length audit. The student executed these scripts on their local computer.
4. **Interpretation and writing:** Drafted scientific narrative, tables, presentation charts, project card, README, and Phase-1 PDF from reported numeric outputs and saved figures.
5. **Version control:** Provided instructions for `.gitignore`, `git init`, staging, commits and GitHub push. The first student-reported successful push was commit `78a54f1` on `main`; later Phase-1 updates require a new commit and tag.

## Phase-2 AI-assisted work

1. **Requirement and leakage audit:** Read Section 6 of the official assignment, reconciled it with the existing repository, and enforced Train-only fitting and selection. Validation was limited to transformation and assignment after model freezing. Test membership was read only for source-join and split-integrity checks; Test features, ratings, clusters, and metrics were not analyzed.
2. **Pipeline implementation and repair:** Drafted or revised scripts for source/schema audits, HTML-aware cleaning, missing-value policies, feature engineering, feature-quality checks, Train-fitted dimensionality reduction, block normalization and weighting, unsupervised parameter selection, stability checks, interpretation, and final validation.
3. **Local execution and debugging:** Ran the audit, feature, reduction, clustering, report-rendering, and validation commands against the local workspace. The final strict validator recorded 77 PASS, 0 WARN, and 0 FAIL in `reports/phase2/final_validation.json`.
4. **Scientific interpretation:** Helped compare Review-side, Product-side, and Combined representations; document low silhouette and stability limitations; diagnose price/brand missingness alignment; preserve historical sensitivity results; and keep ratings strictly post-hoc.
5. **Reporting and visual QA:** Drafted the Persian Markdown report, generated a 13-page PDF with locally installed browser tooling, reopened the PDF programmatically, rendered every page to PNG, and visually inspected all pages for clipping and layout defects.
6. **Release safety:** Updated `.gitignore` for local data, temporary render files, and the local assignment PDF. No commit, push, force-push, or `phase-2` tag was created by the assistant; those actions remain subject to explicit user review and authorization.

## Phase 3 · AI-assisted implementation and evaluation

**Tool and task.** OpenAI Codex was asked to complete Phase 3 against the assignment PDF. The user's main instruction was «شروع کن تمامی موارد برای فاز سوم طبق پی دی اف رو انجام بده». The user separately authorized the Git commit, tag and GitHub publication. The assistant read the specification and prior project files, designed the experiment within the existing question, wrote and ran the Python code, reviewed the outputs and drafted the Persian report, figures and documentation.

**Protocol.** Preserve the product split and 1–3 vs 4–5 target. Fit features and models on Train only. Use validation macro-F1 to select among majority, logistic regression, linear SVM and Extra Trees with single-source and fused views. Freeze the panel and fixed controls before testing. Quantify paired uncertainty by product and inspect class, subgroup and high-margin errors. The full configuration, validation log and selection were recorded in commit `994860e` before scoring Test. No LLM or VLM supplied labels, embeddings, features or predictions.

**Access and privacy.** Code ran on the local data. The assistant saw aggregate results, source schemas and selected masked error texts to prepare the five Persian paraphrases. Each example was the largest distance from the frozen threshold within its star rating. This is AI-assisted descriptive interpretation without independent human annotation. The paraphrases are illustrative and did not enter model fitting or metrics. The Phase 3 public deliverables omit original review text, individual identifiers, model pickles and row-level prediction files.

**Checks and limitations.** The assistant replayed preparation and training in a separate folder from the local sample archive, then reran the frozen evaluation. The 10 numeric/configuration files and 5 plots matched byte for byte. The nine-page report was rendered and visually inspected. The Phase 3 validator checks input hashes, Train-fitted transformations, validation choices, model metrics, bootstrap arithmetic, error counts and report tables. A reproducible run cannot rule out sampling bias, incomplete rating masking, common authors, stale metadata, ambiguous reviews or alternative interpretations. The replay used the same machine and package versions. The new download notebook retains the original retrieval and Parquet conversion steps, with export restricted to the two source data files. A live Colab download was not part of this replay.

## Phase 4 · AI-assisted interpretation and extended analysis

**Tool and task.** Claude Code (Anthropic, model Claude Opus 5.6) was asked to complete every Phase 4 requirement in the assignment PDF, including the Track B bonus. It read the specification and prior files, designed the analysis, wrote and ran the Python code, drew the figures and drafted the Persian report and documentation.

**Protocol.** Keep the Phase 1 split and the Phase 3 text model. Fit on Train, choose on Validation, commit the plan (`310a98a`) and then score Test. Use only strictly earlier Train reviews for user history. The paired interval between two cost rules was added after Test results were seen.

**Pretrained components.** CLIP ViT-B/32 supplies frozen picture embeddings. VADER supplies rule-based sentiment. No large language model supplied features, labels or predictions to any model.

**AI reading of samples.** The assistant read 72 Train clauses to judge aspect and tone, and 30 Train reviews where lexicon tone and stars disagree. An earlier draw led to two pattern changes: `pretty` was dropped from appearance, and `breakouts` and `last few months` from durability. The durability stratum was then drawn again. The assistant also paraphrased eight Test cases chosen by a fixed rule. These are unblinded judgments by one AI reader, without human validation.

**Checks and limitations.** `src/phase4_validate.py` recomputes metrics, history values, a bootstrap draw and decision costs, and compares report tables with result files. The assistant inspected all 12 rendered pages. It also replayed Phases 1 (preparation), 3 (training, evaluation) and 4 from a clean clone on the same machine, with cached pictures and encoder weights. Every tracked output matched byte for byte. It cannot vouch for the representativeness of the sample, the assumed cost ratio or the causes of any association.

## Phase 5 · AI-assisted final experiments, report and audit

**Tool and task.** Claude Code (Anthropic, model Claude Opus 5.6) was asked to complete every Phase 5 requirement and to audit the whole project against the assignment PDF, including the Track B bonus. It designed the final experiments, wrote and ran the code, built the notebooks and figures, and drafted the Persian final report and the documentation.

**Protocol.** Keep the Phase 1 split and the Phase 3 and 4 models. Fit on Train, choose on Validation, commit the plan (`d7c0322`), then score Test. The search range for the pretrained models was widened twice before that commit because optima sat on its edge. Only Validation scores were used for this. Cold-start, temporal and learning-curve runs never read Test.

**Pretrained components in the analysis.** Two frozen encoders ran locally on CPU: `all-MiniLM-L6-v2` for sentence vectors and `nlptown/bert-base-multilingual-uncased-sentiment` for star probabilities. Both are ordinary classifiers or encoders. No generative language model produced a feature, label or prediction, so no prompt was part of the method.

**AI reading of errors.** The assistant read 250 Test reviews: all 190 errors of the Phase 3 text model and 60 correct controls, in random order, without stars or predictions. Texts above 165 words were shown with the middle removed. It gave each text a tone and an obstacle code. The rules that turn codes into error types were written before the codes met the labels. This is one AI reader without human validation. The codes are in `reports/final/error_reading_codes.csv`, so a person can correct them and rerun `src/phase5_errors.py summarize`.

**Related work.** The assistant opened the papers or their publisher pages and checked each quoted number there. The CRCNet entry [6] was read through a summary of the publisher page. The student should open every cited paper before the defense.

**Checks.** `src/phase5_validate.py` recomputes metrics, intervals, decision costs, error types and coverage. It also compares the report with the result files and searches public files for user keys and review passages. The assistant inspected every page of the final PDF and every figure.

**Replay.** All 39 steps of `src/run_all.py` were run in a clean clone of commit `a3897c9`. The two source tables were downloaded again and the Test texts were encoded again. Pictures, encoder files and the other text vectors were copied from the first run. Every table, report and notebook came out identical. Only the bytes of the seven Phase 1 figures differ. The outlier table was added after that run and was then rebuilt in the same clone.

**Corrections made with AI help.** Phase 1 had reported that no product pictures were available. That was wrong and is corrected in the final report. Two Phase 2 tables of cluster examples held 56 short review excerpts without user keys. The text column was removed from the current files, but older commits still contain it. An 8-bit model gave wrong scores on this processor until a precision flag was set. The error was found by scoring simple sentences before any result was used.

## Independent validation / student responsibility

- Read `data/processed/phase5/error_reading_private.csv` next to `reports/final/error_reading_codes.csv`. Correct codes you disagree with and rebuild the error table.
- Record the delivery video yourself and be ready to explain each experiment in the final report.

- Read `data/processed/phase4/aspect_audit_private.csv` (72 clauses) and `mismatch_audit_private.csv` (30 reviews) and correct the AI judgments where you disagree. Update the two public audit tables and the report if the counts change.

- Check the generated code and outputs against the actual local `.jsonl.gz` data and reproducible runs; do not treat assistant narratives as independent dataset validation.
- Verify the sampling design and the third-party publisher's release terms; confirm acceptability for course Track B with the instructor when relevant.
- Validate that every table, figure and number in the report matches the local JSON, CSV and image artifacts.
- Review the actual group assignment, its fixed random seed and lack of product overlap before training any model. Keep the test set unused for selection.
- Confirm the released files exclude private data, passwords and unapproved datasets.
- Review the Phase 3 source, paraphrases, threshold trade-off and the limitations of a product-disjoint split. Run `python src/phase3_validate.py` after reproducing the benchmark. The historical Phase 2 validator contains a pre-release tag check.
- Be prepared to explain all analytical decisions and any AI-assisted code at the oral defense.

## Limitations of AI assistance

AI output can contain erroneous assumptions about field names, data coverage, code compatibility, performance, or research interpretations. Earlier draft artifacts contained a provisional 30,000-review plan and `parent_asin` join key, later revised based on the observed dataset (`item_id`, 12,219 raw reviews). Neither Phase 1 nor Phase 2 establishes any supervised predictive model's accuracy. Cluster IDs are arbitrary; silhouette, seed stability, and missingness diagnostics do not by themselves establish semantic truth or causal relationships. Presence of non-ASCII characters is not itself an error; Unicode-script detection is heuristic, not a language classifier.

**Selected source:** https://amazon-reviews-2023.github.io/main.html
