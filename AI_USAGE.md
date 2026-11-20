# AI_USAGE.md — AI Assistance Record (Phase 1 + Phase 2)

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

## Independent validation / student responsibility

- Check the generated code and outputs against the actual local `.jsonl.gz` data and reproducible runs; do not treat assistant narratives as independent dataset validation.
- Verify the sampling design and the third-party publisher's release terms; confirm acceptability for course Track B with the instructor when relevant.
- Validate that every table, figure and number in the report matches the local JSON, CSV and image artifacts.
- Review the actual group assignment, its fixed random seed and lack of product overlap before training any model. Keep the test set unused for selection.
- Confirm there are no private data, passwords or unapproved datasets committed; review the PDF, README and the commit before creating tag `phase-1`.
- Review the Phase-2 source, generated examples, cluster interpretations, Persian report, and Git diff before authorizing the Phase-2 release commit or `phase-2` tag.
- Re-run `python .\src\phase2_final_validation.py` after any change to a required artifact. A passing structural/integrity validator does not prove that every scientific interpretation is uniquely correct.
- Be prepared to explain all analytical decisions and any AI-assisted code at the oral defense.

## Limitations of AI assistance

AI output can contain erroneous assumptions about field names, data coverage, code compatibility, performance, or research interpretations. Earlier draft artifacts contained a provisional 30,000-review plan and `parent_asin` join key, later revised based on the observed dataset (`item_id`, 12,219 raw reviews). Neither Phase 1 nor Phase 2 establishes any supervised predictive model's accuracy. Cluster IDs are arbitrary; silhouette, seed stability, and missingness diagnostics do not by themselves establish semantic truth or causal relationships. Presence of non-ASCII characters is not itself an error; Unicode-script detection is heuristic, not a language classifier.

**Selected source:** https://amazon-reviews-2023.github.io/main.html
