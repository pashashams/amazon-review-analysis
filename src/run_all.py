"""Rebuild the project from the raw download to the final report with one command.

    python src/run_all.py                 every phase
    python src/run_all.py --from phase3   start at a later phase, earlier outputs must exist
    python src/run_all.py --list          show the steps

Each step is an ordinary script that can also run alone. The first failure stops the run.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = {
    "data": ["get_data.py", "prepare_phase1.py"],
    "phase1": ["inspect_sample.py", "audit_quality.py", "phase1_eda.py", "phase1_modality_split_audit.py",
               "phase1_text_audit.py"],
    "phase2": ["phase2_input_audit.py", "phase2_metadata_schema_audit.py", "phase2_review_feature_inventory.py",
               "phase2_eda.py", "phase2_preprocessing.py", "phase2_feature_engineering.py",
               "phase2_feature_quality_audit.py", "phase2_fe_dimensionality_reduction.py",
               "phase2_fe_pattern_discovery.py"],
    "phase3": ["phase3_train.py", "phase3_evaluate.py", "phase3_figures.py", "phase3_validate.py"],
    "phase4": ["phase4_images.py", "phase4_train.py", "phase4_devcv.py", "phase4_evaluate.py", "phase4_explain.py",
               "phase4_language.py", "phase4_figures.py", "phase4_validate.py"],
    "phase5": ["phase5_audit.py", "phase5_train.py", "phase5_representation.py", "phase5_shift.py",
               "phase5_evaluate.py", "phase5_errors.py export", "phase5_errors.py summarize", "phase5_figures.py"],
    "report": ["run_notebooks.py", "render_final_report.py", "phase5_validate.py"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="start", choices=STEPS, default="data")
    parser.add_argument("--to", dest="end", choices=STEPS, default="report")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    names = list(STEPS)
    chosen = names[names.index(args.start):names.index(args.end) + 1]
    steps = [(group, step) for group in chosen for step in STEPS[group]]
    if args.list:
        print("\n".join(f"{g:8} python src/{s}" for g, s in steps))
        return
    environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    begin = time.time()
    for i, (group, step) in enumerate(steps, 1):
        print(f"[{i}/{len(steps)}] {group}: {step}", flush=True)
        start = time.time()
        script, *options = step.split()
        code = subprocess.run([sys.executable, str(ROOT / "src" / script), *options], cwd=ROOT,
                              env=environment).returncode
        if code:
            sys.exit(f"Stopped: {step} returned {code}")
        print(f"    finished in {time.time() - start:.0f} s", flush=True)
    print(f"Complete in {(time.time() - begin) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
