"""Try a trained model on my own lunch photos.

Usage (on Colab):
    python src/test_lunches.py --tag run

The photos go in data/my_lunches/. Put each photo in the folder of its
category, with the same folder names as data/clean, for example
data/my_lunches/kimbap/. Those count towards the accuracy. Photos put straight
into data/my_lunches/, or into data/my_lunches/unsorted/, are only shown with
what the model says.

JPEG, PNG and iPhone HEIC photos are all read. A photo is turned the right way
up first, as a phone or browser shows it.

Prints every photo with the model's top 3 answers, the accuracy on my photos
next to the test accuracy of the run, and draws everything into
results/<tag>_my_lunches.png.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps

from data import prepare_image
from train import load

ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}

try:  # lets Pillow open iPhone photos
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass


def find_photos(folder, class_names):
    """[(path, true category or None)], and folders that are not categories."""
    photos, unknown = [], []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUFFIXES:
            continue
        relative = path.relative_to(folder)
        if len(relative.parts) == 1 or relative.parts[0] == "unsorted":
            photos.append((path, None))
        elif relative.parts[0] in class_names:
            photos.append((path, relative.parts[0]))
        elif relative.parts[0] not in unknown:
            unknown.append(relative.parts[0])
    return photos, unknown


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="run")
    parser.add_argument("--folder", default=str(ROOT / "data" / "my_lunches"))
    args = parser.parse_args()

    settings_path = ROOT / "results" / f"{args.tag}_settings.json"
    if not settings_path.exists():
        sys.exit(f"No run called {args.tag!r}: {settings_path} is missing.")
    settings = json.loads(settings_path.read_text())
    class_names = settings["class_names"]
    model = load(ROOT / "results" / f"{args.tag}_model.pt")

    folder = Path(args.folder)
    photos, unknown = find_photos(folder, class_names)
    for name in unknown:
        print(f"warning: data/my_lunches/{name}/ is not a category, so its photos "
              f"are left out. Categories: {', '.join(class_names)}")
    if not photos:
        sys.exit(f"No photos in {folder}.")

    rows = []
    for path, true in photos:
        try:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
        except Exception as error:
            print(f"cannot open {path.relative_to(folder)}: {error}")
            continue
        with torch.no_grad():
            logits = model(torch.from_numpy(prepare_image(image))[None])
        probabilities = torch.softmax(logits, dim=1)[0].numpy()
        top = np.argsort(-probabilities)[:3]
        rows.append((path, true, image, [(class_names[i], float(probabilities[i]))
                                         for i in top]))

    print(f"model: {args.tag}\n")
    labelled = [r for r in rows if r[1] is not None]
    for path, true, _, top in rows:
        said = ", ".join(f"{name} {p:.0%}" for name, p in top)
        if true is None:
            verdict = "        "
        else:
            verdict = "right   " if top[0][0] == true else "WRONG   "
        print(f"{verdict}{str(path.relative_to(folder)):40s} {said}")

    if labelled:
        right = sum(top[0][0] == true for _, true, _, top in labelled)
        print(f"\nmy lunch photos: {right} of {len(labelled)} right, "
              f"{right / len(labelled):.1%}")
        print(f"test set of run {args.tag}: {settings['test_accuracy']:.1%}")
    else:
        print("\nNone of the photos is in a category folder, so there is no "
              "accuracy, only what the model says.")

    columns = 4
    lines = (len(rows) + columns - 1) // columns
    fig, axes = plt.subplots(lines, columns, figsize=(3.2 * columns, 3.8 * lines))
    axes = np.atleast_1d(axes).ravel()
    for slot, (path, true, image, top) in enumerate(rows):
        axes[slot].imshow(image)
        title = "\n".join(f"{name} {p:.0%}" for name, p in top)
        if true is not None:
            mark = "right" if top[0][0] == true else f"WRONG, really {true}"
            title = f"{mark}\n{title}"
        axes[slot].set_title(title, fontsize=8,
                             color="black" if true is None or top[0][0] == true
                             else "red")
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    for slot in range(len(rows), len(axes)):
        axes[slot].set_visible(False)
    fig.tight_layout()
    out = ROOT / "results" / f"{args.tag}_my_lunches.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
