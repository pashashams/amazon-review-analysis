# Data sources and handling

Original dataset: https://amazon-reviews-2023.github.io/main.html
Category: `All_Beauty`

- Reviews: https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz
- Metadata: https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_2023/raw/meta_categories/meta_All_Beauty.jsonl.gz

Both files should be joined by `parent_asin`, as described by the official documentation.
The two raw files are NOT bundled in this starter folder and should not be committed to GitHub.

Dataset audit and subset-generation method will be documented in Phase 1. A fixed random seed (planned: 42) should be recorded along with the exact selection procedure.
