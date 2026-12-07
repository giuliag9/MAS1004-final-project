"""Copy photos from Food-101 into data/raw/<category>/, as sources.json says.

Usage (on Colab):
    python src/food101.py --download-to /content/food101

Food-101 (about 5 GB) is downloaded to --download-to, which on Colab should be
the temporary disk, not Drive. Only the photos that are picked are copied into
--out. For each category, food101_n photos are picked at random, spread evenly
over its dishes. The same photos are picked every time (fixed seed).

A category that already has Food-101 photos in --out is skipped, so this can
be run again safely.
"""

import argparse
import random
import shutil
from pathlib import Path

from sources import load_categories


def download(root):
    """Download and unpack Food-101 into root, unless it is already there."""
    images = Path(root) / "food-101" / "images"
    if images.is_dir():
        print(f"Food-101 is already in {images}")
        return images
    from torchvision.datasets import Food101

    print("Downloading Food-101 (about 5 GB). This takes several minutes...")
    Food101(root=str(root), download=True)
    return images


def split_evenly(total, parts):
    """How many to take from each of `parts` dishes so that they add up to total."""
    base, extra = divmod(total, parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-to", default="/content/food101")
    parser.add_argument("--out", default="data/raw")
    args = parser.parse_args()

    categories = load_categories()
    wanted = {c: s for c, s in categories.items() if s["food101"] and s["food101_n"] > 0}
    out = Path(args.out)

    todo = {c: s for c, s in wanted.items()
            if not any((out / c).glob("f101_*.jpg"))}
    for c in wanted:
        if c not in todo:
            print(f"{c}: already has Food-101 photos, skipped")
    if not todo:
        return

    images = download(args.download_to)

    for category, source in todo.items():
        target = out / category
        target.mkdir(parents=True, exist_ok=True)
        counts = split_evenly(source["food101_n"], len(source["food101"]))
        for dish, n in zip(source["food101"], counts):
            files = sorted((images / dish).glob("*.jpg"))
            if not files:
                raise SystemExit(f"No Food-101 dish called {dish!r}. Check sources.json.")
            picked = random.Random(f"{category}/{dish}").sample(files, n)
            for f in picked:
                shutil.copyfile(f, target / f"f101_{dish}_{f.stem}.jpg")
            print(f"{category}: {n} from {dish}")


if __name__ == "__main__":
    main()
