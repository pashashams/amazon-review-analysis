"""Run both notebooks from a clean kernel and store their outputs in place."""
from __future__ import annotations

import asyncio
import sys

import nbformat
from nbclient import NotebookClient

from phase3_data import ROOT

NAMES = ["01_data_and_eda.ipynb", "02_models_and_results.ipynb"]


def main():
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    for name in NAMES:
        path = ROOT / "notebooks" / name
        book = nbformat.read(path, as_version=4)
        NotebookClient(book, timeout=600, kernel_name="python3",
                       resources={"metadata": {"path": str(path.parent)}}).execute()
        for cell in book.cells:
            cell.metadata.pop("execution", None)  # timestamps would change on every run
        nbformat.write(book, path)
        print("Ran", name, flush=True)


if __name__ == "__main__":
    main()
