"""Download helper for CIC-IDS2017 and UNSW-NB15 datasets.

Provides instructions and download URLs since these datasets
require manual acceptance of terms.

Usage:
    python scripts/download_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src/ is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent

    print("=" * 60)
    print("  HALO — Dataset Download Guide")
    print("=" * 60)

    print("""
╔══════════════════════════════════════════════════════════╗
║  📁 CIC-IDS2017 Dataset                                 ║
╠══════════════════════════════════════════════════════════╣
║                                                          ║
║  1. Visit: https://www.unb.ca/cic/datasets/ids-2017.html║
║  2. Download "MachineLearningCSV.zip"                    ║
║  3. Extract CSVs to:                                     ║
║     data/raw/cic-ids2017/                                ║
║                                                          ║
║  Alternative (Kaggle - pre-cleaned):                     ║
║  Search "CICIDS2017" on kaggle.com                       ║
║                                                          ║
╠══════════════════════════════════════════════════════════╣
║  Expected files:                                         ║
║  - Friday-WorkingHours-*.csv                             ║
║  - Thursday-WorkingHours-*.csv                           ║
║  - Wednesday-workingHours.pcap_ISCX.csv                  ║
║  - Tuesday-WorkingHours.pcap_ISCX.csv                    ║
║  - Monday-WorkingHours.pcap_ISCX.csv                     ║
╚══════════════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════════════╗
║  📁 UNSW-NB15 Dataset (Validation)                      ║
╠══════════════════════════════════════════════════════════╣
║                                                          ║
║  1. Visit: https://research.unsw.edu.au/projects/        ║
║     unsw-nb15-dataset                                    ║
║  2. Download the CSV files                               ║
║  3. Extract to:                                          ║
║     data/raw/unsw-nb15/                                  ║
║                                                          ║
║  Alternative (Kaggle):                                   ║
║  Search "UNSW-NB15" on kaggle.com                        ║
║                                                          ║
╠══════════════════════════════════════════════════════════╣
║  Expected files:                                         ║
║  - UNSW_NB15_training-set.csv                            ║
║  - UNSW_NB15_testing-set.csv                             ║
║  - UNSW-NB15_features.csv                                ║
╚══════════════════════════════════════════════════════════╝
""")

    # Create directories
    cic_dir = project_root / "data" / "raw" / "cic-ids2017"
    unsw_dir = project_root / "data" / "raw" / "unsw-nb15"

    cic_dir.mkdir(parents=True, exist_ok=True)
    unsw_dir.mkdir(parents=True, exist_ok=True)

    print(f"📂 Created directory: {cic_dir}")
    print(f"📂 Created directory: {unsw_dir}")

    # Check if data exists
    cic_csvs = list(cic_dir.glob("*.csv"))
    unsw_csvs = list(unsw_dir.glob("*.csv"))

    print()
    if cic_csvs:
        print(f"✅ CIC-IDS2017: {len(cic_csvs)} CSV files found")
    else:
        print("⚠️  CIC-IDS2017: No CSV files found. Please download manually.")

    if unsw_csvs:
        print(f"✅ UNSW-NB15: {len(unsw_csvs)} CSV files found")
    else:
        print("⚠️  UNSW-NB15: No CSV files found. Please download manually.")

    print()
    print("💡 Tip: If you don't have the datasets, the simulation runner")
    print("   will generate synthetic data for testing purposes.")
    print()
    print("   Run: python scripts/run_simulation.py")


if __name__ == "__main__":
    main()
