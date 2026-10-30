# AI_USAGE.md — AI Assistance Record (Phase 1)

## Scope and disclosure

**Tool:** ChatGPT (OpenAI); used as an assistant for interpretation of the course project instructions, planning, Python script drafting, statistical summaries, visual design, Git/PowerShell troubleshooting, and drafting the Phase-1 report and documentation.

**Inputs used for assistance:** The course project PDF, user-provided descriptions and command-line outputs, `quality_summary.json`, `missingness.csv`, `eda_summary.json`, `eda_by_rating.csv`, `eda_by_year.csv`, EDA figure archive, source code made available in the conversation, and the text audit's console summary. The raw review texts were not supplied to the assistant for direct verification.

## Key AI-assisted steps

1. **Project framing and methodological design:** Proposed binary grouping 4-5 vs 1-3 stars, majority-class baseline, macro-F1 and balanced accuracy, three comparison conditions (text-only, product-info-only, fused), product-disjoint split, and a leakage-risk audit.
2. **Collection workaround:** Assisted preparation of a Colab notebook for a third-party filtered Amazon Reviews'23 All_Beauty subset. Choice of this subset introduces a major selection/representativeness limitation.
3. **Phase-1 code drafting and troubleshooting:** Assisted scripts for schema inspection, quality/missingness audit, exact duplicate removal, EDA plots and summaries, modality audit / group-split manifest, and unusual Unicode/length audit. The student executed these scripts on their local computer.
4. **Interpretation and writing:** Drafted scientific narrative, tables, presentation charts, project card, README, and Phase-1 PDF from reported numeric outputs and saved figures.
5. **Version control:** Provided instructions for `.gitignore`, `git init`, staging, commits and GitHub push. The first student-reported successful push was commit `78a54f1` on `main`; later Phase-1 updates require a new commit and tag.

## Independent validation / student responsibility

- Check the generated code and outputs against the actual local `.jsonl.gz` data and reproducible runs; do not treat assistant narratives as independent dataset validation.
- Verify the sampling design and the third-party publisher's release terms; confirm acceptability for course Track B with the instructor when relevant.
- Validate that every table, figure and number in the report matches the local JSON, CSV and image artifacts.
- Review the actual group assignment, its fixed random seed and lack of product overlap before training any model. Keep the test set unused for selection.
- Confirm there are no private data, passwords or unapproved datasets committed; review the PDF, README and the commit before creating tag `phase-1`.
- Be prepared to explain all analytical decisions and any AI-assisted code at the oral defense.

## Limitations of AI assistance

AI output can contain erroneous assumptions about field names, data coverage, code compatibility, performance, or research interpretations. Earlier draft artifacts contained a provisional 30,000-review plan and `parent_asin` join key, later revised based on the student-reported dataset (`item_id`, 12,219 raw reviews). None of the Phase-1 steps establish any predictive model's accuracy. Presence of non-ASCII characters is not itself an error; Unicode-script detection is heuristic, not a language classifier.

**Selected source:** https://amazon-reviews-2023.github.io/main.html
