"""Phase 4 inputs: five sources per review, all learned statistics fitted on given rows only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import phase3_data as base
from phase3_data import REVIEWS_PATH, SPLIT_PATH, STARS, records, require
from phase2_feature_engineering import clean_html_review
from phase4_images import CFG4, EMBED, LOCAL, OUT

FIG = base.ROOT / "figures/phase4"
DAY = 86400


def load(parts):
    """Phase 3 frames plus timestamp, verified flag, separate title/body and unmasked text."""
    frames = base.load_parts(parts)
    split = dict(pd.read_csv(SPLIT_PATH, dtype=str).itertuples(index=False, name=None))
    extra = {p: [] for p in parts}
    for r in records(REVIEWS_PATH):
        part = split[r["item_id"]]
        if part in extra:
            title, body = (clean_html_review(r[k]) for k in ("title", "text"))
            extra[part].append((r["item_id"], r["user_id"], int(r["timestamp"]),
                                int(r["verified_purchase"]), " ".join(STARS.sub(" ", title).split()),
                                " ".join(STARS.sub(" ", body).split()), f"{title} {body}".strip()))
    for part, rows in extra.items():
        more = pd.DataFrame(rows, columns=["item_id", "user_id", "timestamp", "verified",
                                           "title_only", "body_only", "stars_not_masked"])
        frame = frames[part]
        require(more.item_id.equals(frame.item_id) and more.user_id.equals(frame.user_id),
                "Row order changed")
        when = pd.to_datetime(more.timestamp, unit="s")
        frames[part] = frame.assign(**more.iloc[:, 2:], year=when.dt.year, month=when.dt.month)
    return frames


def history(frame, reference):
    """Past behaviour of the same user in reference rows. Same-time and later rows are excluded."""
    k = CFG4["history"]["smoothing"]
    mean, low = reference.rating.mean(), 1 - reference.y.mean()
    past = {}
    for user, g in reference.sort_values("timestamp", kind="stable").groupby("user_id"):
        past[user] = (g.timestamp.to_numpy(), np.r_[0, g.rating.cumsum()], np.r_[0, (1 - g.y).cumsum()])
    rows = []
    for user, now in zip(frame.user_id, frame.timestamp):
        times, stars, lows = past.get(user, (np.array([]), [0], [0]))
        n = int(np.searchsorted(times, now, side="left"))
        gap = np.log1p((now - times[n - 1]) / DAY) if n else 0.0
        rows.append((float(n > 0), np.log1p(n), gap,
                     (stars[n] + k * mean) / (n + k) - mean, (lows[n] + k * low) / (n + k) - low))
    return np.array(rows, dtype=float)


def time_context(frame):
    angle = 2 * np.pi * frame.month.to_numpy() / 12
    return np.column_stack([frame.timestamp / (365.25 * DAY), np.sin(angle), np.cos(angle), frame.verified])


def pictures(frame):
    with np.load(EMBED) as saved:
        position = {k: i for i, k in enumerate(saved["items"])}
        rows = [position[k] for k in frame.item_id]
        return saved["x"][rows].astype(float), saved["available"][rows]


class Features:
    """Text blocks have unit row norm. Dense blocks have unit mean squared norm on fitting rows."""

    def __init__(self, train):
        self.reference = train[["user_id", "timestamp", "rating", "y"]].copy()
        self.sparse = base.fit_blocks(train)
        x, ok = pictures(train)
        products = ok & ~train.item_id.duplicated().to_numpy()
        self.pca = PCA(CFG4["image"]["pca_components"], random_state=CFG4["seed"],
                       svd_solver="full").fit(x[products])
        z = self.pca.transform(x[ok])
        self.image_scale = 1 / np.sqrt((z ** 2).sum(axis=1).mean())
        self.time = StandardScaler().fit(time_context(train))
        self.history = StandardScaler().fit(history(train, self.reference))

    def transform(self, frame):
        blocks = base.transform(self.sparse, frame)
        x, ok = pictures(frame)
        past = self.history.transform(history(frame, self.reference))
        clock = self.time.transform(time_context(frame))
        dense = dict(image=self.pca.transform(x) * self.image_scale * ok[:, None],
                     history=past / np.sqrt(past.shape[1]), history_nolabel=past[:, :3] / np.sqrt(3),
                     time=clock / np.sqrt(clock.shape[1]))
        catalog = sparse.hstack([blocks["structured"], blocks["product"]], format="csr") / np.sqrt(2)
        return dict(text=blocks["review"], catalog=catalog,
                    **{k: sparse.csr_matrix(v) for k, v in dense.items()})


def matrix(blocks, view, scale):
    first, *others = CFG4["views"][view]
    if not others:
        return blocks[first]
    return sparse.hstack([blocks[first], *(blocks[n] * scale for n in others)], format="csr")
