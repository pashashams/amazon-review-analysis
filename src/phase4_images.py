"""Download one product thumbnail per item and store frozen CLIP embeddings locally.

The encoder was pretrained elsewhere and never sees project labels. Pictures, weights and
embeddings stay under ignored data/processed/phase4.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from PIL import Image

from phase3_data import META_PATH, ROOT, SPLIT_PATH, records, require, write_json

CFG4 = json.loads((ROOT / "configs/phase4.json").read_text(encoding="utf-8"))
SPEC = CFG4["image"]
OUT = ROOT / "reports/phase4"
LOCAL = ROOT / "data/processed/phase4"
IMAGES = LOCAL / "images"
EMBED = LOCAL / "image_embeddings.npz"
URL = re.compile(r"https://m\.media-amazon\.com/images/I/([A-Za-z0-9+%_-]+)\.[^'\"\s\\]+")
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def image_id(value):
    """First image in the nested `large` list. The outer field is JSON inside a string."""
    outer = json.loads(value) if isinstance(value, str) else (value or {})
    found = URL.findall(str(outer.get("large")))
    return found[0] if found and found[0] not in SPEC["placeholder_ids"] else None


def download(url, path, tries=4):
    if path.exists():
        return True
    for attempt in range(tries):
        try:
            with requests.get(url, stream=True, timeout=(15, 90)) as response:
                if response.status_code == 404:
                    return False
                response.raise_for_status()
                part = path.with_suffix(path.suffix + ".part")
                with part.open("wb") as dst:
                    for chunk in response.iter_content(1 << 20):
                        dst.write(chunk)
                part.replace(path)
                return True
        except (requests.RequestException, PermissionError):  # Windows scanners can lock a new file
            time.sleep(2 * (attempt + 1))
    return False


def pixels(path):
    """Fit the full packshot on a white square so that no part is cropped."""
    image = Image.open(path).convert("RGB")
    image.thumbnail((224, 224), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (224, 224), "white")
    canvas.paste(image, ((224 - image.width) // 2, (224 - image.height) // 2))
    x = np.asarray(canvas, dtype=np.float32) / 255
    return ((x - MEAN) / STD).transpose(2, 0, 1)


def main():
    import onnxruntime as ort
    IMAGES.mkdir(parents=True, exist_ok=True)
    weights = LOCAL / "clip_vision.onnx"
    require(download(f"https://huggingface.co/{SPEC['encoder_repo']}/resolve/"
                     f"{SPEC['encoder_revision']}/{SPEC['encoder_file']}", weights), "No encoder")
    with weights.open("rb") as src:
        require(hashlib.file_digest(src, "sha256").hexdigest() == SPEC["encoder_sha256"],
                "Unexpected encoder weights")
    ids = {m["item_id"]: image_id(m["images"]) for m in records(META_PATH)}
    names = sorted({i for i in ids.values() if i})
    with ThreadPoolExecutor(8) as pool:
        done = dict(zip(names, pool.map(lambda i: download(
            f"https://m.media-amazon.com/images/I/{i}{SPEC['size_suffix']}",
            IMAGES / f"{i}.jpg"), names)))
    print("Pictures available:", sum(done.values()), "of", len(names), flush=True)

    session = ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"])
    inputs, output = session.get_inputs()[0].name, session.get_outputs()[0].name
    vectors, usable = {}, [n for n in names if done[n]]
    for start in range(0, len(usable), 32):
        batch = usable[start:start + 32]
        values = session.run([output], {inputs: np.stack([pixels(IMAGES / f"{n}.jpg") for n in batch])})[0]
        vectors.update(zip(batch, values / np.linalg.norm(values, axis=1, keepdims=True)))
    items = sorted(ids)
    width = len(next(iter(vectors.values())))
    x = np.stack([vectors.get(ids[i], np.zeros(width)) for i in items]).astype(np.float32)
    available = np.array([ids[i] in vectors for i in items])
    np.savez_compressed(EMBED, items=np.array(items), x=x, available=available)

    split = pd.read_csv(SPLIT_PATH, dtype=str).set_index("item_id").split
    part = split.loc[items].to_numpy()
    shared = {i for i in vectors if len({split[k] for k, v in ids.items() if v == i}) > 1}
    write_json(OUT / "image_coverage.json", dict(
        products=len(items), url_present=sum(v is not None for v in ids.values()),
        placeholder_or_absent=sum(v is None for v in ids.values()),
        embedded=int(available.sum()), dimensions=width,
        embedded_by_split={p: int(available[part == p].sum()) for p in ("train", "val", "test")},
        pictures_shared_across_splits=len(shared)))
    print("Embedded", int(available.sum()), "products,", width, "dimensions")


if __name__ == "__main__":
    main()
