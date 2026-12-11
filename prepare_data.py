"""Materialize the directory structure expected by GALA training."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
COMPACT = ROOT / "data"
TARGET = ROOT / "NLC-main" / "dataset" / "dataset_NLC_AAAI2024"
RATES = ("0.00", "0.10", "0.20", "0.30", "0.40", "0.50")


def link_or_copy(source: Path, destination: Path) -> None:
    """Prefer a space-saving hard link; copy on filesystems that disallow it."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> None:
    datasets = sorted(path for path in COMPACT.iterdir() if path.is_dir())
    for dataset_dir in datasets:
        for rate in RATES:
            destination = TARGET / dataset_dir.name / f"IDN-{rate}"
            link_or_copy(dataset_dir / "X.pkl", destination / "X.pkl")
            link_or_copy(dataset_dir / "Y_true.pkl", destination / "Y_true.pkl")
            link_or_copy(
                dataset_dir / f"Y_noisy_IDN-{rate}.pkl",
                destination / "Y_noisy.pkl",
            )
    print(f"Prepared {len(datasets)} datasets at {TARGET}")


if __name__ == "__main__":
    main()
