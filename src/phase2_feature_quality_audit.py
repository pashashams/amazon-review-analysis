"""Phase 2 / independent quality audit of saved engineered features.

Run from repository root:
    python .\\src\\phase2_feature_quality_audit.py

Read-only for training artefacts; writes only two NEW reports under reports/phase2.
Never fits models. Reconstructs nonlearned inputs to check sample alignment and
product-level consistency. No Test features or labels are used for validation.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from phase2_feature_engineering import (
    DATA_OUT,
    REPORT_OUT,
    BR_HTML,
    prepare_features,
)

SEED = 42
PREFIX = "phase2_fe_"
MODALITIES = (
    "review_text",
    "product_text",
    "product_structured",
    "review_context",
)
TRANSFORMER_KEYS = {
    "review_text": "review_tfidf",
    "product_text": "product_text_tfidf",
    "product_structured": "product_structured_transformer",
    "review_context": "review_context_transformer",
}
TEXT_COLUMNS = {
    "review_text": "clean_review_text",
    "product_text": "product_text",
}


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required input not found: {path}")
    return path


def matrix_stats(label, x):
    if not sparse.issparse(x):
        raise TypeError(f"{label} is not a SciPy sparse matrix")
    x = x.tocsr()
    if x.ndim != 2 or min(x.shape) <= 0:
        raise ValueError(f"{label}: invalid shape {x.shape}")
    if x.data.size and not np.isfinite(x.data).all():
        raise ValueError(f"{label}: NaN or infinite stored value")

    row_nnz = np.diff(x.indptr)
    denominator = int(x.shape[0]) * int(x.shape[1])
    return {
        "matrix": label,
        "rows": int(x.shape[0]),
        "features": int(x.shape[1]),
        "nnz": int(x.nnz),
        "density_pct": round(100.0 * x.nnz / denominator, 4),
        "empty_rows": int(np.count_nonzero(row_nnz == 0)),
        "empty_rows_pct": round(100 * np.mean(row_nnz == 0), 3),
        "mean_nonzeros_per_row": round(float(np.mean(row_nnz)), 2),
        "all_finite": True,
    }


def zero_variance_columns(x):
    """Variance of sparse matrix columns without densifying whole matrix."""
    x = x.tocsr()
    mu = np.asarray(x.mean(axis=0)).ravel().astype(np.float64)
    second = np.asarray(x.power(2).mean(axis=0)).ravel().astype(np.float64)
    variance = np.maximum(second - mu**2, 0.0)
    return np.flatnonzero(variance < 1e-10), variance


def deterministic_sample(n, size=32):
    if n <= size:
        return np.arange(n, dtype=int)
    return np.sort(np.random.default_rng(SEED).choice(n, size=size, replace=False))


def regenerate(modality, transformer, source):
    if modality in TEXT_COLUMNS:
        return transformer.transform(source[TEXT_COLUMNS[modality]])
    return transformer.transform(source)


def check_saved_against_transform(modality, stored, source, transformer, split):
    ids = deterministic_sample(len(source))
    if transformer is None:
        if stored.shape[1] != 0:
            raise ValueError(f"{modality}: no fitted transformer but nonempty matrix")
        return 0.0

    reconstructed = sparse.csr_matrix(
        regenerate(modality, transformer, source.iloc[ids])
    )
    if reconstructed.shape != stored[ids].shape:
        raise ValueError(
            f"{modality}/{split}: regenerated {reconstructed.shape} "
            f"!= stored {stored[ids].shape}"
        )
    delta = (stored[ids] - reconstructed).tocsr()
    max_abs = float(np.max(np.abs(delta.data))) if delta.nnz else 0.0
    if max_abs > 2e-4:
        raise ValueError(
            f"{modality}/{split}: cached rows do not match source "
            f"and fitted transformer; maximum difference={max_abs:.6g}"
        )
    return round(max_abs, 8)


def check_product_consistency(x, product_ids, modality, split):
    """Repeated reviews of one product must share product-only features."""
    grouped = pd.Series(np.arange(len(product_ids))).groupby(
        pd.Series(product_ids, dtype="string"), sort=False
    ).agg(list)
    checked_groups = 0
    checked_extra_rows = 0
    for indices in grouped:
        if len(indices) < 2:
            continue
        checked_groups += 1
        checked_extra_rows += len(indices) - 1
        anchor = x[indices[0]]
        for idx in indices[1:]:
            delta = (x[idx] - anchor).tocsr()
            if delta.nnz and float(np.max(np.abs(delta.data))) > 1e-6:
                raise ValueError(
                    f"Product consistency failed for {modality}/{split}: "
                    f"row={idx} does not match another review of the same item_id"
                )
    return {"groups_with_multiple_reviews": checked_groups,
            "extra_reviews_checked": checked_extra_rows}


def main():
    print("=== PHASE 2: ENGINEERED FEATURE QUALITY AUDIT ===")
    print("No fitting | Test: excluded | Original cached features unchanged")

    summary_path = require_file(REPORT_OUT / "feature_engineering_summary.json")
    transformer_path = require_file(DATA_OUT / "phase2_fe_transformers.joblib")
    with summary_path.open("r", encoding="utf-8") as f:
        source_summary = json.load(f)
    fitted = joblib.load(transformer_path)

    # Recreates deterministic, non-learned columns; it DOES NOT fit any model.
    # load_and_join reads Test to check data/split joins, but only Train and Val
    # are retained below and used in these audits.
    rows = prepare_features()
    train = rows.loc[rows["split"].eq("train")].reset_index(drop=True)
    val = rows.loc[rows["split"].eq("val")].reset_index(drop=True)
    del rows

    n_train, n_val = len(train), len(val)
    if n_train != source_summary["train_rows"] or n_val != source_summary["val_rows"]:
        raise ValueError("Dataset row counts disagree with feature-engineering summary")
    if set(train["item_id"]) & set(val["item_id"]):
        raise ValueError("Product-disjoint split check failed")

    records = []
    modality_summary = {}
    for modality in MODALITIES:
        key = TRANSFORMER_KEYS[modality]
        if key not in fitted:
            raise KeyError(f"Missing fitted transformer key: {key}")
        transformer = fitted[key]
        matrices = {}

        for split, frame in (("train", train), ("val", val)):
            filename = f"{PREFIX}{modality}_{split}.npz"
            x = sparse.load_npz(require_file(DATA_OUT / filename)).tocsr()
            matrices[split] = x
            expected = source_summary["train_feature_matrices"][f"{modality}_{split}"]
            if list(x.shape) != list(expected):
                raise ValueError(f"{filename}: unexpected shape {x.shape}; expected {expected}")
            if x.shape[0] != len(frame):
                raise ValueError(f"{filename}: row alignment impossible")

            record = matrix_stats(f"{modality}_{split}", x)
            record["max_sample_transform_delta"] = check_saved_against_transform(
                modality, x, frame, transformer, split
            )
            records.append(record)
            print(
                f"{record['matrix']}: {record['rows']} x {record['features']}, "
                f"density={record['density_pct']}%, "
                f"empty_rows={record['empty_rows']}, alignment=PASS"
            )

        if matrices["train"].shape[1] != matrices["val"].shape[1]:
            raise ValueError(f"{modality}: different train vs val number of columns")

        if modality in ("review_text", "product_text"):
            if transformer is not None:
                if len(transformer.vocabulary_) != matrices["train"].shape[1]:
                    raise ValueError(f"{modality}: vocabulary does not match columns")
                names = np.asarray(transformer.get_feature_names_out())
            else:
                names = np.asarray([], dtype=str)
        else:
            names = np.asarray(transformer.get_feature_names_out())
            if len(names) != matrices["train"].shape[1]:
                raise ValueError(f"{modality}: feature-name count does not match columns")

        zero_idx, variances = zero_variance_columns(matrices["train"])
        constant_names = [str(names[i]) for i in zero_idx[:15]]
        product_consistency = None
        if modality in ("product_text", "product_structured"):
            product_consistency = {}
            for split, frame in (("train", train), ("val", val)):
                product_consistency[split] = check_product_consistency(
                    matrices[split], frame["item_id"].tolist(), modality, split
                )
            print(f"{modality}: repeated-product row consistency PASS")

        modality_summary[modality] = {
            "n_features": int(matrices["train"].shape[1]),
            "constant_train_features": int(len(zero_idx)),
            "constant_train_feature_examples": constant_names,
            "product_consistency": product_consistency,
        }
        print(f"{modality}: constant Train features={len(zero_idx)}")

    old_markup = train["review_text"].fillna("").astype(str).str.contains(BR_HTML)
    clean_markup = train["clean_review_text"].astype(str).str.contains(BR_HTML)
    if clean_markup.any():
        raise ValueError("HTML <br> still present in cleaned Train reviews")

    report = {
        "status": "PASS",
        "fit_performed": False,
        "test_used_for_fitting_or_metrics": False,
        "test_loaded_for_source_join_integrity_only": True,
        "train_rows": n_train,
        "val_rows": n_val,
        "train_unique_products": int(train["item_id"].nunique()),
        "val_unique_products": int(val["item_id"].nunique()),
        "train_markup_before_pct": round(100 * float(old_markup.mean()), 2),
        "train_markup_after_pct": round(100 * float(clean_markup.mean()), 2),
        "modalities": modality_summary,
        "notes": [
            "Numeric feature standardization is fitted on Train only.",
            "Some constant columns are expected for sparse, low-coverage source fields.",
            "Product consistency checks test repeat reviews of the same product.",
            "Reconstructed sample transforms are compared to disk caches, without refitting.",
            "This script does not assess predictive accuracy or semantic cluster quality.",
        ],
    }

    REPORT_OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(
        REPORT_OUT / "feature_engineering_matrix_quality.csv", index=False
    )
    with (REPORT_OUT / "feature_engineering_quality_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)

    print("\nSaved:")
    print(" - reports/phase2/feature_engineering_matrix_quality.csv")
    print(" - reports/phase2/feature_engineering_quality_summary.json")
    print("SUCCESS: feature cache integrity and product consistency verified.")


if __name__ == "__main__":
    main()
