"""Phase 2: reduce and combine the engineered feature blocks reproducibly.

Run from the repository root after feature engineering and its quality audit:

    python .\src\phase2_fe_dimensionality_reduction.py

All reducers and visualization projections are fitted on Train only. Validation
is transform-only. The shared source loader reads Test solely while asserting
join/split integrity; Test rows are immediately discarded and never transformed,
fitted, selected, visualized, or evaluated here.

Ratings and rating-derived fields are not inputs. Historical ``phase2_*``
artifacts are preserved; this script writes only new ``phase2_fe_*`` artifacts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import normalize

from phase2_feature_engineering import DATA_OUT, REPORT_OUT, prepare_features
from phase2_preprocessing import ROOT


FIGURE_OUT = ROOT / "figures" / "phase2"
SEED = 42
PLOT_SAMPLE_SIZE = 1800
CONSTANT_VARIANCE_TOLERANCE = 1e-10
PAIR_WEIGHT = np.float32(1.0 / np.sqrt(2.0))

BLOCK_CONFIG = {
    "review_text": {
        "train": "phase2_fe_review_text_train.npz",
        "val": "phase2_fe_review_text_val.npz",
        "target_dimensions": 64,
    },
    "product_text": {
        "train": "phase2_fe_product_text_train.npz",
        "val": "phase2_fe_product_text_val.npz",
        "target_dimensions": 32,
    },
    "product_structured": {
        "train": "phase2_fe_product_structured_train.npz",
        "val": "phase2_fe_product_structured_val.npz",
        "target_dimensions": 32,
    },
    "review_context": {
        "train": "phase2_fe_review_context_train.npz",
        "val": "phase2_fe_review_context_val.npz",
        "target_dimensions": 10,
    },
}

FINGERPRINT_COLUMNS = (
    "item_id",
    "user_id",
    "timestamp",
    "clean_review_text",
)


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required input not found: {path}")
    return path


def load_sparse(name: str) -> sparse.csr_matrix:
    matrix = sparse.load_npz(require_file(DATA_OUT / name)).tocsr()
    if matrix.ndim != 2 or min(matrix.shape) <= 0:
        raise ValueError(f"Invalid sparse matrix shape for {name}: {matrix.shape}")
    if matrix.data.size and not np.isfinite(matrix.data).all():
        raise ValueError(f"Non-finite value in {name}")
    return matrix.astype(np.float32, copy=False)


def safe_dense(values, label: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or min(array.shape) <= 0:
        raise ValueError(f"{label}: expected nonempty 2D array, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{label}: contains NaN or infinite values")
    return array


def sparse_column_variance(matrix: sparse.csr_matrix) -> np.ndarray:
    """Return population variance per column without densifying the matrix."""
    mean = np.asarray(matrix.mean(axis=0)).ravel().astype(np.float64)
    second = np.asarray(matrix.power(2).mean(axis=0)).ravel().astype(np.float64)
    return np.maximum(second - mean**2, 0.0)


def l2_normalize_rows(values: np.ndarray, label: str) -> np.ndarray:
    normalized = normalize(values, norm="l2", axis=1, copy=True)
    return safe_dense(normalized, f"normalized {label}")


def fit_svd(
    train: sparse.csr_matrix,
    val: sparse.csr_matrix,
    requested_dimensions: int,
    label: str,
) -> tuple[TruncatedSVD, np.ndarray, np.ndarray, dict]:
    if train.shape[1] != val.shape[1]:
        raise ValueError(f"{label}: Train/Validation feature counts differ")
    dimensions = min(
        int(requested_dimensions),
        int(train.shape[0] - 1),
        int(train.shape[1]),
    )
    if dimensions < 1:
        raise ValueError(f"{label}: not enough rows/features for SVD: {train.shape}")

    reducer = TruncatedSVD(
        n_components=dimensions,
        algorithm="randomized",
        n_iter=7,
        random_state=SEED,
    )
    reduced_train_raw = safe_dense(
        reducer.fit_transform(train), f"{label} reduced Train"
    )
    reduced_val_raw = safe_dense(
        reducer.transform(val), f"{label} reduced Validation"
    )
    reduced_train = l2_normalize_rows(reduced_train_raw, f"{label} Train")
    reduced_val = l2_normalize_rows(reduced_val_raw, f"{label} Validation")

    train_norm = np.linalg.norm(reduced_train, axis=1)
    val_norm = np.linalg.norm(reduced_val, axis=1)
    details = {
        "block": label,
        "method": "TruncatedSVD followed by row L2 normalization",
        "input_train_rows": int(train.shape[0]),
        "input_features_after_train_constant_removal": int(train.shape[1]),
        "requested_dimensions": int(requested_dimensions),
        "actual_dimensions": int(dimensions),
        "explained_variance_ratio_sum": float(
            np.sum(reducer.explained_variance_ratio_, dtype=np.float64)
        ),
        "train_zero_norm_rows": int(np.count_nonzero(train_norm == 0)),
        "validation_zero_norm_rows": int(np.count_nonzero(val_norm == 0)),
    }
    return reducer, reduced_train, reduced_val, details


def row_fingerprint(frame: pd.DataFrame) -> str:
    missing = set(FINGERPRINT_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Cannot make row-order fingerprint; missing {sorted(missing)}")
    canonical = frame.loc[:, list(FINGERPRINT_COLUMNS)].astype("string").fillna("<NA>")
    row_hashes = pd.util.hash_pandas_object(canonical, index=False).to_numpy(
        dtype=np.uint64, copy=False
    )
    digest = hashlib.sha256()
    digest.update(np.asarray([len(frame)], dtype=np.int64).tobytes())
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()


def source_integrity(expected_train: int, expected_val: int) -> dict:
    """Recreate nonlearned rows and record their order; never retain Test."""
    rows = prepare_features()
    train = rows.loc[rows["split"].eq("train")].reset_index(drop=True)
    val = rows.loc[rows["split"].eq("val")].reset_index(drop=True)
    del rows

    if len(train) != expected_train or len(val) != expected_val:
        raise ValueError(
            "Source/cache row-count mismatch: "
            f"source Train/Val={len(train)}/{len(val)}, "
            f"cache={expected_train}/{expected_val}"
        )
    if set(train["item_id"]) & set(val["item_id"]):
        raise ValueError("Product-disjoint Train/Validation assertion failed")

    return {
        "fingerprint_algorithm": (
            "SHA-256 over ordered pandas uint64 hashes plus row count"
        ),
        "fingerprint_columns": list(FINGERPRINT_COLUMNS),
        "train_row_order_fingerprint": row_fingerprint(train),
        "validation_row_order_fingerprint": row_fingerprint(val),
        "train_rows": int(len(train)),
        "validation_rows": int(len(val)),
        "train_products": int(train["item_id"].nunique()),
        "validation_products": int(val["item_id"].nunique()),
        "test_usage": (
            "integrity_only: source join/split checks; not_used for "
            "fingerprinting, transformation, fitting, plotting, or metrics"
        ),
    }


def combine_pair(
    left: np.ndarray,
    right: np.ndarray,
    label: str,
    normalize_result: bool,
) -> np.ndarray:
    if left.shape[0] != right.shape[0]:
        raise ValueError(f"{label}: block row counts differ")
    combined = safe_dense(
        np.hstack((left * PAIR_WEIGHT, right * PAIR_WEIGHT)), label
    )
    if normalize_result:
        combined = l2_normalize_rows(combined, label)
    return combined


def fit_plot_projection(
    train: np.ndarray, val: np.ndarray, label: str
) -> tuple[PCA, np.ndarray, np.ndarray, float]:
    if train.shape[1] < 2:
        raise ValueError(f"{label}: fewer than two dimensions for visualization")
    projector = PCA(
        n_components=2,
        svd_solver="randomized",
        random_state=SEED,
    )
    plot_train = safe_dense(projector.fit_transform(train), f"{label} plot Train")
    plot_val = safe_dense(projector.transform(val), f"{label} plot Validation")
    explained = float(np.sum(projector.explained_variance_ratio_, dtype=np.float64))
    return projector, plot_train, plot_val, explained


def save_three_panel_plot(projections: dict[str, np.ndarray]) -> None:
    rng = np.random.default_rng(SEED)
    rows = next(iter(projections.values())).shape[0]
    sample = np.sort(
        rng.choice(rows, size=min(PLOT_SAMPLE_SIZE, rows), replace=False)
    )
    titles = {
        "review_side": "Review-side representation",
        "product_side": "Product-side representation",
        "combined": "Combined representation",
    }
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    for ax, key in zip(axes, ("review_side", "product_side", "combined")):
        values = projections[key][sample]
        ax.scatter(values[:, 0], values[:, 1], s=8, alpha=0.38, linewidths=0)
        ax.set_title(titles[key])
        ax.set_xlabel("PCA component 1 (plot only)")
        ax.set_ylabel("PCA component 2 (plot only)")
        ax.grid(alpha=0.15)
    fig.suptitle(
        "Feature-engineered Train representations (fixed unlabeled sample)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(
        FIGURE_OUT / "16_train_fe_representations_2d.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    print("=== PHASE 2: FEATURE-ENGINEERED DIMENSIONALITY REDUCTION ===")
    print("Fit: Train only | Validation: transform only | Test: integrity loader only")
    print("Ratings/targets: excluded | Historical artifacts: preserved")

    quality_path = require_file(
        REPORT_OUT / "feature_engineering_quality_summary.json"
    )
    with quality_path.open("r", encoding="utf-8") as handle:
        quality = json.load(handle)
    if quality.get("status") != "PASS":
        raise ValueError("Engineered feature quality audit is not PASS")

    transformers = joblib.load(
        require_file(DATA_OUT / "phase2_fe_transformers.joblib")
    )
    matrices: dict[str, dict[str, sparse.csr_matrix]] = {}
    expected_train_rows = None
    expected_val_rows = None
    for block, config in BLOCK_CONFIG.items():
        train_matrix = load_sparse(config["train"])
        val_matrix = load_sparse(config["val"])
        if train_matrix.shape[1] != val_matrix.shape[1]:
            raise ValueError(f"{block}: Train/Validation feature counts differ")
        if expected_train_rows is None:
            expected_train_rows = int(train_matrix.shape[0])
            expected_val_rows = int(val_matrix.shape[0])
        if (
            train_matrix.shape[0] != expected_train_rows
            or val_matrix.shape[0] != expected_val_rows
        ):
            raise ValueError(f"{block}: row count differs from other blocks")
        matrices[block] = {"train": train_matrix, "val": val_matrix}

    assert expected_train_rows is not None and expected_val_rows is not None
    source_check = source_integrity(expected_train_rows, expected_val_rows)

    context_train = matrices["review_context"]["train"]
    context_val = matrices["review_context"]["val"]
    context_transformer = transformers.get("review_context_transformer")
    if context_transformer is None:
        raise KeyError("Missing review_context_transformer")
    context_names = np.asarray(
        context_transformer.get_feature_names_out(), dtype=str
    )
    if len(context_names) != context_train.shape[1]:
        raise ValueError("Review-context feature names do not match cached columns")
    context_variance = sparse_column_variance(context_train)
    context_keep_mask = context_variance >= CONSTANT_VARIANCE_TOLERANCE
    if not np.any(context_keep_mask):
        raise ValueError("Every review-context feature is constant on Train")
    removed_context_names = context_names[~context_keep_mask].tolist()
    kept_context_names = context_names[context_keep_mask].tolist()
    matrices["review_context"] = {
        "train": context_train[:, context_keep_mask].tocsr(),
        "val": context_val[:, context_keep_mask].tocsr(),
    }

    reducers: dict[str, TruncatedSVD] = {}
    reduced: dict[str, dict[str, np.ndarray]] = {}
    block_records: list[dict] = []
    for block, config in BLOCK_CONFIG.items():
        print(
            f"Reducing {block}: {matrices[block]['train'].shape} -> "
            f"target {config['target_dimensions']}"
        )
        reducer, reduced_train, reduced_val, record = fit_svd(
            matrices[block]["train"],
            matrices[block]["val"],
            config["target_dimensions"],
            block,
        )
        reducers[block] = reducer
        reduced[block] = {"train": reduced_train, "val": reduced_val}
        record["input_features_before_train_constant_removal"] = int(
            context_train.shape[1]
            if block == "review_context"
            else matrices[block]["train"].shape[1]
        )
        record["train_constant_features_removed"] = int(
            len(removed_context_names) if block == "review_context" else 0
        )
        block_records.append(record)

    side_arrays: dict[str, dict[str, np.ndarray]] = {
        "review_side": {},
        "product_side": {},
        "combined": {},
    }
    for split in ("train", "val"):
        side_arrays["review_side"][split] = combine_pair(
            reduced["review_text"][split],
            reduced["review_context"][split],
            f"review-side {split}",
            normalize_result=True,
        )
        side_arrays["product_side"][split] = combine_pair(
            reduced["product_text"][split],
            reduced["product_structured"][split],
            f"product-side {split}",
            normalize_result=True,
        )
        side_arrays["combined"][split] = combine_pair(
            side_arrays["review_side"][split],
            side_arrays["product_side"][split],
            f"combined {split}",
            normalize_result=False,
        )

    plot_models = {}
    plot_train = {}
    plot_explained_variance = {}
    for representation in ("review_side", "product_side", "combined"):
        model, projection_train, projection_val, explained = fit_plot_projection(
            side_arrays[representation]["train"],
            side_arrays[representation]["val"],
            representation,
        )
        plot_models[representation] = model
        plot_train[representation] = projection_train
        plot_explained_variance[representation] = explained
        # Validation is deliberately transformed only as an integrity check.
        del projection_val

    DATA_OUT.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.mkdir(parents=True, exist_ok=True)
    FIGURE_OUT.mkdir(parents=True, exist_ok=True)

    for block, split_arrays in reduced.items():
        for split, array in split_arrays.items():
            np.save(
                DATA_OUT / f"phase2_fe_{block}_reduced_{split}.npy", array
            )
    for representation, split_arrays in side_arrays.items():
        for split, array in split_arrays.items():
            np.save(DATA_OUT / f"phase2_fe_{representation}_{split}.npy", array)

    model_bundle = {
        "reducers": reducers,
        "plot_pca": plot_models,
        "review_context_keep_mask": context_keep_mask,
        "review_context_kept_feature_names": kept_context_names,
        "review_context_removed_constant_feature_names": removed_context_names,
        "block_config": BLOCK_CONFIG,
        "pair_weight": float(PAIR_WEIGHT),
        "hierarchical_weighting": (
            "Each reduced block is row-L2 normalized; paired blocks receive "
            "1/sqrt(2), each side is row-L2 normalized, and the two sides "
            "again receive 1/sqrt(2) in Combined."
        ),
        "row_order_integrity": source_check,
        "random_state": SEED,
        "excluded_from_input": [
            "rating",
            "target_high_rating",
            "average_rating",
            "rating_number",
            "helpful_vote",
        ],
    }
    joblib.dump(
        model_bundle, DATA_OUT / "phase2_fe_dimensionality_models.joblib"
    )

    save_three_panel_plot(plot_train)
    records_frame = pd.DataFrame(block_records)
    records_frame.to_csv(
        REPORT_OUT / "fe_dimensionality_reduction_blocks.csv", index=False
    )

    representation_shapes = {
        name: {
            "train": list(values["train"].shape),
            "validation": list(values["val"].shape),
        }
        for name, values in side_arrays.items()
    }
    summary = {
        "status": "PASS",
        "fit_only_on": "train",
        "validation_usage": "transform only; no selection or fitting",
        "test_usage": source_check["test_usage"],
        "random_state": SEED,
        "input_blocks": {
            name: {
                "train_shape_before_constant_removal": [
                    expected_train_rows,
                    int(
                        context_train.shape[1]
                        if name == "review_context"
                        else matrices[name]["train"].shape[1]
                    ),
                ],
                "validation_rows": expected_val_rows,
            }
            for name in BLOCK_CONFIG
        },
        "block_reduction": block_records,
        "review_context_constant_variance_tolerance": (
            CONSTANT_VARIANCE_TOLERANCE
        ),
        "review_context_kept_features": kept_context_names,
        "review_context_removed_constant_features": removed_context_names,
        "representation_shapes": representation_shapes,
        "block_normalization_and_weighting": {
            "block_normalization": "row L2 after Train-fitted SVD",
            "within_review_side": (
                "review_text and review_context each multiplied by 1/sqrt(2)"
            ),
            "within_product_side": (
                "product_text and product_structured each multiplied by 1/sqrt(2)"
            ),
            "side_normalization": "row L2 before final combination",
            "within_combined": (
                "review_side and product_side each multiplied by 1/sqrt(2)"
            ),
            "purpose": (
                "Prevent a block from dominating solely because it has more "
                "features or a larger numeric scale."
            ),
        },
        "plot": {
            "path": "figures/phase2/16_train_fe_representations_2d.png",
            "sample_size": int(min(PLOT_SAMPLE_SIZE, expected_train_rows)),
            "sample_seed": SEED,
            "uses_labels": False,
            "pca_explained_variance_ratio_sum": plot_explained_variance,
            "note": "PCA coordinates are visualization-only, not clustering inputs.",
        },
        "row_order_integrity": source_check,
        "labels_or_ratings_used": False,
        "excluded_from_input": model_bundle["excluded_from_input"],
        "historical_artifacts_overwritten": False,
        "warnings": [
            "Explained variance is representation-specific and not semantic quality.",
            "Equal block weighting is a documented modeling choice and must be checked in clustering sensitivity analysis.",
            "Product-side rows are review-weighted because repeated reviews of a product share the same product features.",
        ],
    }
    with (REPORT_OUT / "fe_dimensionality_reduction_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)

    print("\nReduced block shapes:")
    for record in block_records:
        print(
            f" - {record['block']}: {record['input_train_rows']} x "
            f"{record['actual_dimensions']}, explained variance="
            f"{record['explained_variance_ratio_sum']:.4f}"
        )
    print("Representation shapes:", representation_shapes)
    print("Removed constant review-context columns:", removed_context_names)
    print("Saved new phase2_fe_* arrays/models; historical artifacts unchanged.")
    print("SUCCESS: Train-fitted engineered dimensionality reduction completed.")


if __name__ == "__main__":
    main()
