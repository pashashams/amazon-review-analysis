# Data sources and handling

## Working sample for all phases

The project uses the [third-party All Beauty subset](https://huggingface.co/datasets/debolut/amazon-reviews-2023-all-beauty-sample). See [the provenance note](README_SAMPLE.md). Its product key is `item_id`.

1. Run `python src/get_data.py`. It downloads both Parquet files, verifies their SHA-256 and exports records in source order. [The Colab notebook](../notebooks/get_beauty_sample.ipynb) does the same online.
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

## Phase 5 text encoders

`src/phase5_encoder.py` downloads two encoders at pinned revisions into ignored `data/processed/phase5/encoders/` and checks their SHA-256. Together they take about 250 MB. Sources and licenses are in the [model card](../models/README.md).

## License and terms

The publisher of the subset tags it MIT. The page of the original collection states no license. This project therefore redistributes no reviews, pictures or user keys.

## Parent collection

Original dataset: https://amazon-reviews-2023.github.io/main.html
Category: `All_Beauty`

- Reviews: https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz
- Metadata: https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_2023/raw/meta_categories/meta_All_Beauty.jsonl.gz

Both files should be joined by `parent_asin`, as described by the official documentation.
The two raw files are NOT bundled in this starter folder and should not be committed to GitHub.

The fixed manifest and Phase 1 audit are included in the repository.
