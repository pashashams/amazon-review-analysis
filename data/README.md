# Data sources and handling

## Working sample for Phases 1–4

The project uses the [third-party All Beauty subset](https://huggingface.co/datasets/debolut/amazon-reviews-2023-all-beauty-sample). See [the provenance note](README_SAMPLE.md). Its product key is `item_id`.

1. Use the two compressed JSONL files from the original sample archive, or run [the Colab download notebook](../notebooks/get_beauty_sample.ipynb) in order. It verifies SHA-256 of both Parquet inputs and exports records in source order.
2. Put only `reviews_sample.jsonl.gz` and `meta_sample.jsonl.gz` under `data/`. Keep them out of version control.
3. From the project root run `python src/prepare_phase1.py`. This keeps the first occurrence of each exact JSON record, producing 10,192 reviews from 12,219. Reuse the committed product split.

SHA-256 of decompressed JSONL after replacing CRLF with LF

| File | SHA-256 |
|---|---|
| reviews_sample.jsonl.gz | `4915225c6f981dfa580541c1144b13dec6340e6f65002ef0e3d6a0985ec59c74` |
| meta_sample.jsonl.gz | `f6daf84001ccdaac77d7bc6ab9e94ffa36ffb6a3b11e8d9b0b282bf9e8365b9b` |
| processed/reviews_deduplicated.jsonl.gz | `dd9599b4668d64bdf402ca6bd5c7abf7a2b1819dc3485a108693521e2f8fa4d8` |

Re-exporting with a different serializer may change the bytes. Verify the source and conversion before interpreting any hash difference. The full parent collection below has a different schema and cannot replace the frozen subset.

## Phase 4 pictures and encoder

`python src/phase4_images.py` reads the first `images.large` URL of each product and stores 224-pixel thumbnails, encoder weights and embeddings under ignored `data/processed/phase4/`. The encoder is `Xenova/clip-vit-base-patch32` at a pinned revision with a SHA-256 check. Pictures belong to their owners and must not be committed.

## Parent collection

Original dataset: https://amazon-reviews-2023.github.io/main.html
Category: `All_Beauty`

- Reviews: https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz
- Metadata: https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_2023/raw/meta_categories/meta_All_Beauty.jsonl.gz

Both files should be joined by `parent_asin`, as described by the official documentation.
The two raw files are NOT bundled in this starter folder and should not be committed to GitHub.

The fixed manifest and Phase 1 audit are included in the repository.
