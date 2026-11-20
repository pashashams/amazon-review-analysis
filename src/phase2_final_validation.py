"""Final, fail-closed validation for the Phase 2 deliverables.

This script is intentionally independent of the modeling code.  It checks the
fixed source data/split contract, validates saved Phase 2 summaries and arrays,
and inventories the human-facing deliverables.  It never fits a transformer or
clusterer and reads Test membership only to verify source/split integrity.

Run before report generation with::

    python src/phase2_final_validation.py --allow-missing-report

The release check is stricter and requires both report formats::

    python src/phase2_final_validation.py
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORT_DIR = ROOT / "reports" / "phase2"
FIGURE_DIR = ROOT / "figures" / "phase2"

RAW_REVIEWS_PATH = DATA_DIR / "reviews_sample.jsonl.gz"
METADATA_PATH = DATA_DIR / "meta_sample.jsonl.gz"
DEDUP_REVIEWS_PATH = PROCESSED_DIR / "reviews_deduplicated.jsonl.gz"
SPLIT_PATH = ROOT / "configs" / "product_group_split_v1.csv"

FEATURE_QUALITY_PATH = REPORT_DIR / "feature_engineering_quality_summary.json"
REDUCTION_SUMMARY_PATH = REPORT_DIR / "fe_dimensionality_reduction_summary.json"
CLUSTERING_SUMMARY_PATH = REPORT_DIR / "final_clustering_summary.json"
MARKDOWN_REPORT_PATH = ROOT / "reports" / "phase2_report.md"
PDF_REPORT_PATH = ROOT / "reports" / "phase2.pdf"

VALIDATION_PATH = REPORT_DIR / "final_validation.json"
CHECKLIST_PATH = REPORT_DIR / "deliverables_checklist.csv"

EXPECTED_ROW_COUNTS = {
    "raw_reviews": 12_219,
    "deduplicated_reviews": 10_192,
    "metadata_products": 2_216,
}
EXPECTED_SPLIT_REVIEW_COUNTS = {
    "train": 7_090,
    "val": 1_487,
    "test": 1_615,
}
EXPECTED_SPLIT_PRODUCT_COUNTS = {
    "train": 1_551,
    "val": 332,
    "test": 333,
}
EXPECTED_SPLITS = set(EXPECTED_SPLIT_REVIEW_COUNTS)

REQUIRED_SOURCE_FILES = [
    SRC_DIR / "phase2_preprocessing.py",
    SRC_DIR / "phase2_feature_engineering.py",
    SRC_DIR / "phase2_feature_quality_audit.py",
    SRC_DIR / "phase2_fe_dimensionality_reduction.py",
    SRC_DIR / "phase2_final_validation.py",
]

FINAL_CLUSTERING_SCRIPT_ALTERNATIVES = [
    SRC_DIR / "phase2_fe_pattern_discovery.py",
    SRC_DIR / "phase2_final_clustering.py",
    SRC_DIR / "phase2_fe_clustering.py",
    SRC_DIR / "phase2_final_pattern_analysis.py",
]

REQUIRED_SUPPORTING_REPORTS = [
    REPORT_DIR / "preprocessing_summary.json",
    REPORT_DIR / "feature_engineering_summary.json",
    REPORT_DIR / "feature_engineering_inventory.csv",
    REPORT_DIR / "feature_engineering_quality_summary.json",
    REDUCTION_SUMMARY_PATH,
    CLUSTERING_SUMMARY_PATH,
]

REQUIRED_ENGINEERED_CACHES = [
    PROCESSED_DIR / f"phase2_fe_{group}_{split}.npz"
    for group in (
        "review_text",
        "product_text",
        "product_structured",
        "review_context",
    )
    for split in ("train", "val")
]

EXPECTED_REDUCED_ARRAYS = [
    PROCESSED_DIR / f"phase2_fe_{representation}_{split}.npy"
    for representation in ("review_side", "product_side", "combined")
    for split in ("train", "val")
]

EXPECTED_BLOCK_REDUCED_ARRAYS = [
    PROCESSED_DIR / f"phase2_fe_{block}_reduced_{split}.npy"
    for block in (
        "review_text",
        "review_context",
        "product_text",
        "product_structured",
    )
    for split in ("train", "val")
]


class ValidationRecorder:
    """Collect machine-readable checks without stopping at the first failure."""

    def __init__(self) -> None:
        self.checks: list[dict[str, str]] = []

    def add(
        self,
        check_id: str,
        category: str,
        requirement: str,
        passed: bool,
        evidence: str,
        path: Path | None = None,
        *,
        status: str | None = None,
    ) -> None:
        final_status = status or ("PASS" if passed else "FAIL")
        self.checks.append(
            {
                "check_id": check_id,
                "category": category,
                "requirement": requirement,
                "status": final_status,
                "evidence": evidence,
                "path": relative_display(path) if path else "",
            }
        )

    @property
    def failures(self) -> list[dict[str, str]]:
        return [row for row in self.checks if row["status"] == "FAIL"]

    @property
    def warnings(self) -> list[dict[str, str]]:
        return [row for row in self.checks if row["status"] == "WARN"]


def relative_display(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except (OSError, ValueError):
        return str(path)


def readable_nonempty_file(path: Path) -> tuple[bool, str]:
    try:
        if not path.is_file():
            return False, "file is missing"
        size = path.stat().st_size
        if size <= 0:
            return False, "file is empty"
        with path.open("rb") as handle:
            handle.read(1)
        return True, f"readable, {size:,} bytes"
    except OSError as exc:
        return False, f"not readable: {exc}"


def validate_python_source(path: Path) -> tuple[bool, str]:
    ok, detail = readable_nonempty_file(path)
    if not ok:
        return ok, detail
    try:
        source = path.read_text(encoding="utf-8-sig")
        compile(source, str(path), "exec")
    except (OSError, UnicodeError, SyntaxError) as exc:
        return False, f"Python source cannot be compiled: {exc}"
    return True, f"readable and syntax-valid, {len(source):,} characters"


def load_json_object(path: Path) -> tuple[dict[str, Any] | None, str]:
    ok, detail = readable_nonempty_file(path)
    if not ok:
        return None, detail
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return None, f"invalid JSON: {exc}"
    if not isinstance(value, dict):
        return None, "JSON root must be an object"
    return value, f"valid JSON object with {len(value)} top-level fields"


def validate_csv(path: Path) -> tuple[bool, str]:
    ok, detail = readable_nonempty_file(path)
    if not ok:
        return ok, detail
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            first_row = next(reader, None)
    except (OSError, UnicodeError, csv.Error) as exc:
        return False, f"invalid CSV: {exc}"
    if not header or any(not str(name).strip() for name in header):
        return False, "CSV has no valid header"
    if first_row is None:
        return False, "CSV has a header but no data rows"
    return True, f"readable CSV with {len(header)} columns"


def validate_png(path: Path) -> tuple[bool, str]:
    ok, detail = readable_nonempty_file(path)
    if not ok:
        return ok, detail
    try:
        with path.open("rb") as handle:
            header = handle.read(24)
    except OSError as exc:
        return False, f"cannot read PNG: {exc}"
    signature = b"\x89PNG\r\n\x1a\n"
    if len(header) < 24 or not header.startswith(signature) or header[12:16] != b"IHDR":
        return False, "invalid PNG signature or IHDR chunk"
    width = int.from_bytes(header[16:20], "big")
    height = int.from_bytes(header[20:24], "big")
    if width < 100 or height < 100:
        return False, f"implausibly small PNG canvas: {width}x{height}"
    return True, f"valid PNG header, {width}x{height} pixels"


def iter_jsonl_gzip(path: Path) -> Iterable[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON at {relative_display(path)}:{line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(
                    f"non-object JSON at {relative_display(path)}:{line_number}"
                )
            yield value


def count_jsonl_rows(path: Path) -> int:
    return sum(1 for _ in iter_jsonl_gzip(path))


def read_split_manifest(path: Path) -> tuple[dict[str, str], Counter[str]]:
    mapping: dict[str, str] = {}
    counts: Counter[str] = Counter()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"item_id", "split"}.issubset(reader.fieldnames):
            raise ValueError("split manifest must contain item_id and split")
        for row_number, row in enumerate(reader, start=2):
            item_id = str(row.get("item_id") or "").strip()
            split = str(row.get("split") or "").strip().lower()
            if not item_id or split not in EXPECTED_SPLITS:
                raise ValueError(
                    f"invalid split row {row_number}: item_id={item_id!r}, split={split!r}"
                )
            previous = mapping.get(item_id)
            if previous is not None:
                raise ValueError(
                    f"duplicate product {item_id!r} in split manifest "
                    f"({previous!r}, {split!r})"
                )
            mapping[item_id] = split
            counts[split] += 1
    return mapping, counts


def check_fixed_data_contract(recorder: ValidationRecorder) -> dict[str, Any]:
    observed: dict[str, Any] = {}
    for key, path in (
        ("raw_reviews", RAW_REVIEWS_PATH),
        ("deduplicated_reviews", DEDUP_REVIEWS_PATH),
        ("metadata_products", METADATA_PATH),
    ):
        try:
            count = count_jsonl_rows(path)
            observed[key] = count
            expected = EXPECTED_ROW_COUNTS[key]
            recorder.add(
                f"data_{key}",
                "data_integrity",
                f"{key} row count is fixed at {expected:,}",
                count == expected,
                f"observed {count:,}; expected {expected:,}",
                path,
            )
        except (OSError, UnicodeError, ValueError) as exc:
            observed[key] = None
            recorder.add(
                f"data_{key}",
                "data_integrity",
                f"{key} is present and parseable",
                False,
                str(exc),
                path,
            )

    try:
        split_map, product_counts = read_split_manifest(SPLIT_PATH)
        observed_product_counts = {
            split: int(product_counts[split]) for split in sorted(EXPECTED_SPLITS)
        }
        observed["split_product_counts"] = observed_product_counts
        recorder.add(
            "split_product_counts",
            "split_integrity",
            "fixed product counts and one unique split per product",
            observed_product_counts == EXPECTED_SPLIT_PRODUCT_COUNTS,
            f"observed {observed_product_counts}; expected {EXPECTED_SPLIT_PRODUCT_COUNTS}",
            SPLIT_PATH,
        )

        review_counts: Counter[str] = Counter()
        review_products: dict[str, set[str]] = {
            split: set() for split in EXPECTED_SPLITS
        }
        missing_item_ids = 0
        unmapped_item_ids: set[str] = set()
        for record in iter_jsonl_gzip(DEDUP_REVIEWS_PATH):
            item_id = str(record.get("item_id") or "").strip()
            if not item_id:
                missing_item_ids += 1
                continue
            split = split_map.get(item_id)
            if split is None:
                unmapped_item_ids.add(item_id)
                continue
            review_counts[split] += 1
            review_products[split].add(item_id)

        observed_review_counts = {
            split: int(review_counts[split]) for split in sorted(EXPECTED_SPLITS)
        }
        observed["split_review_counts"] = observed_review_counts
        recorder.add(
            "split_review_counts",
            "split_integrity",
            "fixed review counts are preserved",
            observed_review_counts == EXPECTED_SPLIT_REVIEW_COUNTS,
            f"observed {observed_review_counts}; expected {EXPECTED_SPLIT_REVIEW_COUNTS}",
            SPLIT_PATH,
        )

        overlaps = {
            "train_val": len(review_products["train"] & review_products["val"]),
            "train_test": len(review_products["train"] & review_products["test"]),
            "val_test": len(review_products["val"] & review_products["test"]),
        }
        observed["product_overlaps"] = overlaps
        observed["unmapped_review_products"] = len(unmapped_item_ids)
        observed["missing_review_item_ids"] = missing_item_ids
        split_ok = (
            not any(overlaps.values())
            and not unmapped_item_ids
            and missing_item_ids == 0
            and set(split_map) == set().union(*review_products.values())
        )
        recorder.add(
            "split_disjoint_complete",
            "split_integrity",
            "split is product-disjoint and covers every deduplicated review product",
            split_ok,
            (
                f"overlaps={overlaps}; unmapped products={len(unmapped_item_ids)}; "
                f"missing review item_id={missing_item_ids}; manifest products={len(split_map):,}"
            ),
            SPLIT_PATH,
        )
    except (OSError, UnicodeError, ValueError, csv.Error) as exc:
        observed["split_error"] = str(exc)
        recorder.add(
            "split_manifest",
            "split_integrity",
            "split manifest is readable and internally valid",
            False,
            str(exc),
            SPLIT_PATH,
        )
    return observed


def normalize_status(value: Any) -> str:
    return str(value or "").strip().upper()


def recursive_items(value: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield path, child
            yield from recursive_items(child, path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            path = f"{prefix}[{index}]"
            yield path, child
            yield from recursive_items(child, path)


def safe_test_policy_value(key_path: str, value: Any) -> bool:
    key = key_path.lower()
    if isinstance(value, bool):
        if value is False:
            return True
        return "integrity" in key or "locked" in key
    if value is None:
        return True
    if isinstance(value, (int, float)):
        return value == 0
    if isinstance(value, str):
        normalized = re.sub(r"[\s-]+", "_", value.strip().lower())
        safe_markers = (
            "not_loaded",
            "not_used",
            "unused",
            "excluded",
            "locked",
            "source_join",
            "integrity_only",
            "integrity_check",
            "no_test",
        )
        return not normalized or any(marker in normalized for marker in safe_markers)
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) == 0
    return False


def validate_test_policy(
    recorder: ValidationRecorder,
    summary_name: str,
    summary_path: Path,
    summary: dict[str, Any],
) -> None:
    policy_items: list[tuple[str, Any]] = []
    risky_terms = ("fit", "select", "evaluat", "metric", "tune", "cluster", "analys", "use")
    for key_path, value in recursive_items(summary):
        leaf_key = re.sub(r".*\.", "", key_path).lower()
        if "test" not in leaf_key:
            continue
        if leaf_key in {"test_used_for", "test_usage", "test_policy", "test_locked"} or any(
            term in leaf_key for term in risky_terms
        ):
            policy_items.append((key_path, value))

    if not policy_items:
        recorder.add(
            f"{summary_name}_test_policy",
            "leakage_control",
            f"{summary_name} explicitly records Test exclusion/lock policy",
            False,
            "no explicit Test policy field found",
            summary_path,
        )
        return

    unsafe = [
        f"{key}={value!r}"
        for key, value in policy_items
        if not safe_test_policy_value(key, value)
    ]
    recorder.add(
        f"{summary_name}_test_policy",
        "leakage_control",
        f"{summary_name} contains no Test fitting, selection, tuning, clustering, or evaluation",
        not unsafe,
        "all explicit Test-use fields are safe" if not unsafe else "; ".join(unsafe),
        summary_path,
    )


def check_summary(
    recorder: ValidationRecorder,
    check_prefix: str,
    path: Path,
) -> dict[str, Any] | None:
    summary, detail = load_json_object(path)
    recorder.add(
        f"{check_prefix}_json",
        "machine_readable_reports",
        f"{check_prefix.replace('_', ' ')} summary is valid JSON",
        summary is not None,
        detail,
        path,
    )
    if summary is None:
        return None
    status = normalize_status(summary.get("status"))
    recorder.add(
        f"{check_prefix}_status",
        "pipeline_status",
        f"{check_prefix.replace('_', ' ')} reports status PASS",
        status == "PASS",
        f"reported status={status or '<missing>'}",
        path,
    )
    validate_test_policy(recorder, check_prefix, path, summary)
    return summary


def artifact_strings(value: Any) -> set[str]:
    suffixes = {".npy", ".npz", ".csv", ".json", ".png", ".pdf", ".md", ".joblib"}
    found: set[str] = set()
    for key_path, child in recursive_items(value):
        candidates: list[str] = []
        if isinstance(child, str):
            candidates.append(child)
        leaf_key = key_path.rsplit(".", 1)[-1]
        if isinstance(leaf_key, str):
            candidates.append(leaf_key)
        for candidate in candidates:
            cleaned = candidate.strip().strip('"\'')
            if Path(cleaned).suffix.lower() in suffixes:
                found.add(cleaned)
    return found


def resolve_artifact(raw_path: str) -> Path | None:
    candidate = Path(raw_path)
    candidates = [candidate] if candidate.is_absolute() else [
        ROOT / candidate,
        PROCESSED_DIR / candidate.name,
        REPORT_DIR / candidate.name,
        FIGURE_DIR / candidate.name,
    ]
    for path in candidates:
        try:
            resolved = path.resolve()
            resolved.relative_to(ROOT.resolve())
        except (OSError, ValueError):
            continue
        if resolved.exists():
            return resolved
    if not candidate.is_absolute():
        preferred = ROOT / candidate
        try:
            preferred.resolve().relative_to(ROOT.resolve())
            return preferred
        except (OSError, ValueError):
            return None
    return None


def finite_in_chunks(array: np.ndarray, chunk_rows: int = 1_024) -> bool:
    if array.ndim == 0:
        return bool(np.isfinite(array))
    for start in range(0, array.shape[0], chunk_rows):
        if not np.isfinite(array[start : start + chunk_rows]).all():
            return False
    return True


def validate_npy(
    path: Path,
    *,
    expected_rows: int,
    labels: bool,
) -> tuple[bool, str]:
    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as exc:
        return False, f"cannot load NumPy array: {exc}"
    expected_ndim = 1 if labels else 2
    problems: list[str] = []
    if array.ndim != expected_ndim:
        problems.append(f"ndim={array.ndim}, expected {expected_ndim}")
    if array.ndim >= 1 and array.shape[0] != expected_rows:
        problems.append(f"rows={array.shape[0]}, expected {expected_rows}")
    if array.size == 0:
        problems.append("array is empty")
    elif not finite_in_chunks(array):
        problems.append("array contains NaN or infinity")
    if labels and array.ndim == 1 and array.size:
        unique_labels = np.unique(array)
        if len(unique_labels) < 2:
            problems.append("fewer than two cluster labels")
        if not np.allclose(array, np.rint(array)):
            problems.append("cluster labels are not integer-valued")
    if problems:
        return False, "; ".join(problems)
    return True, f"shape={list(array.shape)}, dtype={array.dtype}, all finite"


def discover_label_arrays(clustering_summary: dict[str, Any] | None) -> list[Path]:
    paths: set[Path] = set()
    if clustering_summary:
        for raw_path in artifact_strings(clustering_summary):
            if raw_path.lower().endswith(".npy") and "label" in Path(raw_path).name.lower():
                resolved = resolve_artifact(raw_path)
                if resolved is not None:
                    paths.add(resolved)
    for pattern in (
        "phase2_fe_*label*.npy",
        "phase2_final_*label*.npy",
    ):
        paths.update(PROCESSED_DIR.glob(pattern))
    return sorted(paths)


def representation_token(path: Path) -> str | None:
    name = path.name.lower()
    for token in ("review_side", "product_side", "combined"):
        if token in name:
            return token
    return None


def split_token(path: Path) -> str | None:
    name = path.stem.lower()
    if re.search(r"(?:^|_)train(?:_|$)", name):
        return "train"
    if re.search(r"(?:^|_)val(?:_|$)", name):
        return "val"
    return None


def check_arrays(
    recorder: ValidationRecorder,
    clustering_summary: dict[str, Any] | None,
) -> None:
    for path in EXPECTED_BLOCK_REDUCED_ARRAYS + EXPECTED_REDUCED_ARRAYS:
        split = split_token(path)
        expected_rows = EXPECTED_SPLIT_REVIEW_COUNTS[split or "train"]
        ok, detail = validate_npy(path, expected_rows=expected_rows, labels=False)
        recorder.add(
            f"reduced_{path.stem}",
            "reduced_representations",
            "saved reduced array is readable, aligned, and finite",
            ok,
            detail,
            path,
        )

    label_paths = discover_label_arrays(clustering_summary)
    coverage = {
        (representation_token(path), split_token(path))
        for path in label_paths
        if representation_token(path) and split_token(path)
    }
    expected_coverage = {
        (representation, split)
        for representation in ("review_side", "product_side", "combined")
        for split in ("train", "val")
    }
    recorder.add(
        "cluster_label_coverage",
        "clustering_artifacts",
        "saved Train and Validation labels exist for all three final representations",
        expected_coverage.issubset(coverage),
        f"found coverage={sorted(coverage)}; expected={sorted(expected_coverage)}",
        PROCESSED_DIR,
    )
    for path in label_paths:
        split = split_token(path)
        if split is None:
            recorder.add(
                f"labels_{path.stem}",
                "clustering_artifacts",
                "cluster-label filename identifies Train or Validation",
                False,
                "cannot infer split from filename",
                path,
            )
            continue
        expected_rows = EXPECTED_SPLIT_REVIEW_COUNTS[split]
        ok, detail = validate_npy(path, expected_rows=expected_rows, labels=True)
        recorder.add(
            f"labels_{path.stem}",
            "clustering_artifacts",
            "saved cluster labels are readable, aligned, finite, and integer-valued",
            ok,
            detail,
            path,
        )


def check_declared_artifacts(
    recorder: ValidationRecorder,
    summary_name: str,
    summary_path: Path,
    summary: dict[str, Any] | None,
) -> None:
    if summary is None:
        return
    declared = artifact_strings(summary)
    figures = sorted(path for path in declared if path.lower().endswith(".png"))
    recorder.add(
        f"{summary_name}_declared_figures",
        "figures",
        f"{summary_name} declares at least one figure",
        bool(figures),
        f"declared {len(figures)} PNG figure(s)",
        summary_path,
    )
    for raw_path in figures:
        resolved = resolve_artifact(raw_path)
        if resolved is None:
            recorder.add(
                f"figure_{summary_name}_{Path(raw_path).stem}",
                "figures",
                "declared figure stays inside the repository",
                False,
                f"unsafe or unresolvable path: {raw_path}",
                summary_path,
            )
            continue
        ok, detail = validate_png(resolved)
        recorder.add(
            f"figure_{summary_name}_{resolved.stem}",
            "figures",
            "declared figure exists and has a valid PNG structure",
            ok,
            detail,
            resolved,
        )


def validate_markdown_report(path: Path) -> tuple[bool, str]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        return False, f"cannot read UTF-8 Markdown: {exc}"
    headings = re.findall(r"(?m)^#{1,6}\s+\S", text)
    persian_chars = re.findall(r"[\u0600-\u06ff]", text)
    problems: list[str] = []
    if len(text) < 8_000:
        problems.append(f"only {len(text):,} characters")
    if len(headings) < 10:
        problems.append(f"only {len(headings)} Markdown headings")
    if len(persian_chars) < 500:
        problems.append(f"only {len(persian_chars)} Persian/Arabic characters")
    if problems:
        return False, "; ".join(problems)
    return True, (
        f"UTF-8 report with {len(text):,} characters, {len(headings)} headings, "
        f"and {len(persian_chars):,} Persian/Arabic characters"
    )


def validate_pdf_report(path: Path) -> tuple[bool, str]:
    ok, detail = readable_nonempty_file(path)
    if not ok:
        return ok, detail
    try:
        data = path.read_bytes()
    except OSError as exc:
        return False, f"cannot read PDF: {exc}"
    if len(data) < 10_000 or not data.startswith(b"%PDF-") or b"%%EOF" not in data[-2_048:]:
        return False, "file does not have a complete, nontrivial PDF structure"
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except ImportError:
        return False, "pypdf is required to reopen and validate the final PDF"
    try:
        reader = PdfReader(path)
        page_count = len(reader.pages)
        for page in reader.pages:
            _ = page.mediabox
    except Exception as exc:  # pypdf exposes several parser-specific exceptions.
        return False, f"pypdf could not reopen every page: {exc}"
    if page_count < 5:
        return False, f"unexpectedly short final PDF: {page_count} pages"
    return True, f"pypdf reopened all {page_count} pages; {len(data):,} bytes"


def check_reports(
    recorder: ValidationRecorder,
    *,
    allow_missing_report: bool,
) -> None:
    report_specs = (
        ("phase2_markdown_report", MARKDOWN_REPORT_PATH, validate_markdown_report),
        ("phase2_pdf_report", PDF_REPORT_PATH, validate_pdf_report),
    )
    for check_id, path, validator in report_specs:
        if not path.is_file() and allow_missing_report:
            recorder.add(
                check_id,
                "final_report",
                "final Phase 2 report exists and is readable",
                True,
                "temporarily skipped by --allow-missing-report",
                path,
                status="WARN",
            )
            continue
        ok, detail = validator(path)
        recorder.add(
            check_id,
            "final_report",
            "final Phase 2 report exists and is readable",
            ok,
            detail,
            path,
        )


def check_git_tag(recorder: ValidationRecorder) -> None:
    try:
        result = subprocess.run(
            ["git", "tag", "--list", "phase-2"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        tags = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        recorder.add(
            "phase2_tag_absent",
            "release_safety",
            "official phase-2 tag is absent pending explicit user authorization",
            not tags,
            "phase-2 tag is absent" if not tags else f"unexpected tag(s): {tags}",
            ROOT / ".git",
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        recorder.add(
            "phase2_tag_absent",
            "release_safety",
            "official phase-2 tag is absent pending explicit user authorization",
            False,
            f"cannot query Git tags: {exc}",
            ROOT / ".git",
        )


def check_files(recorder: ValidationRecorder) -> None:
    for path in REQUIRED_SOURCE_FILES:
        ok, detail = validate_python_source(path)
        recorder.add(
            f"source_{path.stem}",
            "reproducible_code",
            "mandatory Phase 2 source file exists and is syntax-valid",
            ok,
            detail,
            path,
        )

    clustering_source = next(
        (path for path in FINAL_CLUSTERING_SCRIPT_ALTERNATIVES if path.is_file()),
        None,
    )
    if clustering_source is None:
        recorder.add(
            "source_final_clustering",
            "reproducible_code",
            "a final feature-engineered clustering script exists",
            False,
            "none of the accepted final clustering script names exists: "
            + ", ".join(relative_display(path) for path in FINAL_CLUSTERING_SCRIPT_ALTERNATIVES),
        )
    else:
        ok, detail = validate_python_source(clustering_source)
        recorder.add(
            "source_final_clustering",
            "reproducible_code",
            "final feature-engineered clustering script exists and is syntax-valid",
            ok,
            detail,
            clustering_source,
        )

    for path in REQUIRED_SUPPORTING_REPORTS:
        if path.suffix.lower() == ".json":
            value, detail = load_json_object(path)
            ok = value is not None
        else:
            ok, detail = validate_csv(path)
        recorder.add(
            f"report_{path.stem}",
            "supporting_reports",
            "mandatory supporting report exists and is readable",
            ok,
            detail,
            path,
        )

    for path in REQUIRED_ENGINEERED_CACHES:
        ok, detail = readable_nonempty_file(path)
        recorder.add(
            f"cache_{path.stem}",
            "engineered_features",
            "engineered Train/Validation cache exists and is readable",
            ok,
            detail,
            path,
        )

    detail_csvs = sorted(REPORT_DIR.glob("final_clustering_*.csv"))
    recorder.add(
        "final_clustering_detail_csv_count",
        "clustering_reports",
        "final clustering exports detailed parameter, stability, sensitivity, and interpretation tables",
        len(detail_csvs) >= 4,
        f"found {len(detail_csvs)} final_clustering_*.csv file(s); minimum is 4",
        REPORT_DIR,
    )
    for path in detail_csvs:
        ok, detail = validate_csv(path)
        recorder.add(
            f"clustering_csv_{path.stem}",
            "clustering_reports",
            "final clustering detail CSV is readable",
            ok,
            detail,
            path,
        )


def write_outputs(
    recorder: ValidationRecorder,
    observed_data: dict[str, Any],
    *,
    allow_missing_report: bool,
) -> dict[str, Any]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # The two validation outputs themselves are deliverables of this run.
    recorder.add(
        "output_final_validation",
        "validation_outputs",
        "machine-readable final validation report is generated",
        True,
        "generated by this validation run",
        VALIDATION_PATH,
    )
    recorder.add(
        "output_deliverables_checklist",
        "validation_outputs",
        "deliverables checklist is generated",
        True,
        "generated by this validation run",
        CHECKLIST_PATH,
    )

    fieldnames = [
        "check_id",
        "category",
        "requirement",
        "status",
        "evidence",
        "path",
    ]
    with CHECKLIST_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(recorder.checks)

    result = {
        "status": "PASS" if not recorder.failures else "FAIL",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": relative_display(Path(__file__)),
        "protocol": (
            "No fitting or model selection. Test membership is read only for fixed "
            "source/split-integrity counts; Test features, labels, clusters, and metrics "
            "are never loaded or evaluated."
        ),
        "allow_missing_report": allow_missing_report,
        "expected_counts": {
            "rows": EXPECTED_ROW_COUNTS,
            "split_reviews": EXPECTED_SPLIT_REVIEW_COUNTS,
            "split_products": EXPECTED_SPLIT_PRODUCT_COUNTS,
        },
        "observed_data_integrity": observed_data,
        "check_counts": {
            "total": len(recorder.checks),
            "pass": sum(row["status"] == "PASS" for row in recorder.checks),
            "warn": len(recorder.warnings),
            "fail": len(recorder.failures),
        },
        "checks": recorder.checks,
    }
    VALIDATION_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate all mandatory Phase 2 deliverables without fitting models."
    )
    parser.add_argument(
        "--allow-missing-report",
        action="store_true",
        help=(
            "Temporarily record missing reports/phase2_report.md and reports/phase2.pdf "
            "as warnings. All other checks remain strict."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    recorder = ValidationRecorder()

    check_files(recorder)
    observed_data = check_fixed_data_contract(recorder)

    feature_quality = check_summary(
        recorder,
        "feature_engineering_quality",
        FEATURE_QUALITY_PATH,
    )
    reduction_summary = check_summary(
        recorder,
        "fe_dimensionality_reduction",
        REDUCTION_SUMMARY_PATH,
    )
    clustering_summary = check_summary(
        recorder,
        "final_clustering",
        CLUSTERING_SUMMARY_PATH,
    )

    if feature_quality is not None:
        expected_quality = {
            "train_rows": EXPECTED_SPLIT_REVIEW_COUNTS["train"],
            "val_rows": EXPECTED_SPLIT_REVIEW_COUNTS["val"],
        }
        actual_quality = {
            key: feature_quality.get(key) for key in expected_quality
        }
        recorder.add(
            "feature_quality_alignment",
            "engineered_features",
            "engineered feature audit uses the fixed Train/Validation rows",
            actual_quality == expected_quality,
            f"observed {actual_quality}; expected {expected_quality}",
            FEATURE_QUALITY_PATH,
        )

    check_declared_artifacts(
        recorder,
        "fe_dimensionality_reduction",
        REDUCTION_SUMMARY_PATH,
        reduction_summary,
    )
    check_declared_artifacts(
        recorder,
        "final_clustering",
        CLUSTERING_SUMMARY_PATH,
        clustering_summary,
    )
    check_arrays(recorder, clustering_summary)
    check_reports(recorder, allow_missing_report=args.allow_missing_report)
    check_git_tag(recorder)

    result = write_outputs(
        recorder,
        observed_data,
        allow_missing_report=args.allow_missing_report,
    )

    print("\n=== PHASE 2 FINAL VALIDATION ===")
    print(f"Status: {result['status']}")
    print(
        "Checks: "
        f"{result['check_counts']['pass']} PASS, "
        f"{result['check_counts']['warn']} WARN, "
        f"{result['check_counts']['fail']} FAIL"
    )
    print(f"JSON: {relative_display(VALIDATION_PATH)}")
    print(f"Checklist: {relative_display(CHECKLIST_PATH)}")
    if recorder.failures:
        print("\nFailed checks:")
        for row in recorder.failures:
            print(f" - {row['check_id']}: {row['evidence']}")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
