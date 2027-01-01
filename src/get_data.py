"""Download the two source tables, check them and write the JSON Lines files used everywhere else.

Same source, hashes and conversion as notebooks/get_beauty_sample.ipynb, without Colab.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parents[1] / "data"
REPO = "debolut/amazon-reviews-2023-all-beauty-sample"
FILES = {
    "reviews_sample": "258be0b054c0e95547cf9e7dbebaf01a238c04286638c4b455a2bae66d4be4fb",
    "meta_sample": "429130c85efb5c5f4244cea98fa6c1479ebec081681a8c5097605d606f7519e2",
}
ROWS = {"reviews_sample": 12219, "meta_sample": 2216}


def fetch(url, path, sha256, tries=8):
    """Resume after a dropped connection. Accept the file only when its hash matches."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    for attempt in range(tries):
        if path.exists():
            with path.open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() == sha256:
                    return path
            raise ValueError(f"{path.name} does not match its published SHA-256. Remove it and retry.")
        start = part.stat().st_size if part.exists() else 0
        try:
            with requests.get(url, stream=True, timeout=(30, 90),
                              headers={"Range": f"bytes={start}-"} if start else {}) as response:
                if response.status_code != 416:  # 416: the partial file is already complete
                    response.raise_for_status()
                    with part.open("ab" if response.status_code == 206 else "wb") as dst:
                        for chunk in response.iter_content(1 << 18):
                            dst.write(chunk)
            part.replace(path)
        except (requests.RequestException, PermissionError) as error:
            print(f"  {path.name}: retry {attempt + 1} after {type(error).__name__}", flush=True)
            time.sleep(3 * (attempt + 1))
    raise ConnectionError(f"Could not download {url}")


def main():
    for name, sha256 in FILES.items():
        target = DATA / f"{name}.jsonl.gz"
        if target.exists():
            print(f"{target.name} is already present and was left unchanged")
            continue
        source = fetch(f"https://huggingface.co/datasets/{REPO}/resolve/main/{name}.parquet",
                       DATA / "source" / f"{name}.parquet", sha256)
        frame = pd.read_parquet(source)
        if len(frame) != ROWS[name]:
            raise ValueError(f"Expected {ROWS[name]} rows in {name}, found {len(frame)}")
        frame.to_json(target, orient="records", lines=True, force_ascii=False, compression="gzip")
        print(f"{target.name}: {len(frame):,} rows, SHA-256 verified")


if __name__ == "__main__":
    main()
