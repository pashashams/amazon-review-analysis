# Data provenance — sampled dataset for Phase 1

- Source subset: https://huggingface.co/datasets/debolut/amazon-reviews-2023-all-beauty-sample
- Original parent collection: https://amazon-reviews-2023.github.io/main.html
- Original category: All_Beauty (Amazon Reviews'23).
- This is a THIRD-PARTY PRE-FILTERED subset, NOT a random 30,000-review sample of all records.
- According to uploader: iterative 3-core filtering, most recent 60,000 interactions, 3-core again.
- Source files: reviews_sample.parquet, meta_sample.parquet; converted here into compressed JSONL.
- Join key in this subset is 'item_id'; original collection uses 'parent_asin'.
- Selection may introduce temporal, activity, and rating distribution bias.
- Do not claim statistics represent the full All_Beauty corpus.
- No model training was performed in this step.
- See original uploader's dataset card for full provenance and license.
