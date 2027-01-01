"""Frozen pretrained text encoders, run on CPU through ONNX. Project labels never reach them."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np

from get_data import fetch
from phase3_data import ROOT

CFG5 = json.loads((ROOT / "configs/phase5.json").read_text(encoding="utf-8"))
OUT = ROOT / "reports/final"
FIG = ROOT / "figures/final"
LOCAL = ROOT / "data/processed/phase5"


def _session(name):
    import onnxruntime as ort
    from tokenizers import Tokenizer, Truncation
    spec, folder = CFG5["encoders"][name], LOCAL / "encoders" / name
    base = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}"
    weights = fetch(f"{base}/{spec['model_file']}", folder / "model.onnx", spec["model_sha256"])
    words = fetch(f"{base}/tokenizer.json", folder / "tokenizer.json", spec["tokenizer_sha256"])
    tokenizer = Tokenizer.from_file(str(words))
    tokenizer.truncation, tokenizer.padding = Truncation(max_length=CFG5["max_tokens"]), None
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    # Without this flag int8 weights saturate on AVX2 processors that lack VNNI. The star model then
    # gave "The cream works great" a 0.40 chance of 4-5 stars. With it the value is 0.96.
    options.add_session_config_entry("session.x64quantprecision", "1")
    return ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"]), tokenizer.compile()


def encode(name, texts):
    """Unit mean-pooled vectors (minilm) or five log-probabilities (starbert), cached on disk.

    Texts run one at a time. Dynamic int8 scales depend on the whole batch, so a batch would let
    one review change the score of another.
    """
    texts = [str(t) for t in texts]
    cache = LOCAL / "vectors" / f"{name}_{joblib.hash(texts)[:20]}.npy"
    if cache.exists():
        return np.load(cache)
    session, tokenizer = _session(name)
    wanted = {i.name for i in session.get_inputs()}

    def one(text):
        item = tokenizer.encode(text)
        feed = dict(input_ids=item.ids, attention_mask=item.attention_mask, token_type_ids=item.type_ids)
        feed = {k: np.array([v], dtype=np.int64) for k, v in feed.items() if k in wanted}
        out = session.run(None, feed)[0][0].astype(np.float64)
        if name == "starbert":
            out = out - out.max()
            return out - np.log(np.exp(out).sum())
        mean = out.mean(axis=0)
        return mean / np.linalg.norm(mean)

    unique = list(dict.fromkeys(texts))
    with ThreadPoolExecutor(6) as pool:
        found = dict(zip(unique, pool.map(one, unique)))
    result = np.stack([found[t] for t in texts]).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, result)
    return result


def zero_shot(log_probabilities):
    """Probability of 4-5 stars read directly from the pretrained star model."""
    return np.exp(log_probabilities[:, 3:]).sum(axis=1)
