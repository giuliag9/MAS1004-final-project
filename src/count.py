"""Count the photos in each category, by where they came from.

Usage:
    python src/count.py                  # counts data/raw
    python src/count.py --folder data/clean
"""

import argparse
from pathlib import Path

from sources import load_categories

SUFFIXES = {".jpg", ".jpeg", ".png"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="data/raw")
    args = parser.parse_args()
    root = Path(args.folder)

    print(f"Photos in {root}\n")
    print(f"{'category':20s} {'Food-101':>9s} {'web':>6s} {'total':>6s}")
    total = 0
    for category in load_categories():
        files = [f for f in (root / category).glob("*") if f.suffix.lower() in SUFFIXES]
        f101 = sum(f.name.startswith("f101_") for f in files)
        web = sum(f.name.startswith("web_") for f in files)
        print(f"{category:20s} {f101:9d} {web:6d} {len(files):6d}")
        total += len(files)
    print(f"{'all':20s} {'':9s} {'':6s} {total:6d}")


if __name__ == "__main__":
    main()
