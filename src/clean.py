"""Clean the training photos. Adapted from src/clean.py in Assignment 1.

Cleaning happens in data/clean, a copy of data/raw. data/raw is never changed.

    python src/clean.py look
        Draws every photo in data/clean onto numbered sheets in
        results/cleaning/look/, with its file name under it. Look through all
        of them first.

    python src/clean.py suspects
        Describes every photo with ResNet18 trained on ImageNet, then for each
        photo trains a small classifier on the other photos only and asks it
        for this photo's category. A photo whose own category gets a low
        probability looks unlike the rest of its category. Draws, for each
        category, the photos with the lowest probability first, and a sheet of
        pairs of near copies, into results/cleaning/suspects/.
        A suspect is not automatically wrong. Look at it and decide.

    python src/clean.py remove kimbap/web_kimbap_0012.jpg --reason "drawing"
    python src/clean.py remove "eggs/f101_omelette_*" --reason "not my kind of eggs"
        Moves those files (a * stands for any text, so the second line moves
        every omelette photo) out of data/clean into data/removed/, and writes each
        one into data/removed/log.csv with the reason. Nothing is deleted, so a
        file can always be put back by moving it.

    python src/clean.py remove-suspects kimbap 3 7 12 --reason "not kimbap"
        Moves the photos with those numbers on the kimbap suspects sheet.
        The files are written down in results/cleaning/decided/ the first
        time, so running it again moves the same files, even after
        `suspects` has been run again.

    python src/clean.py remove-copies --reason "near copy"
        Keeps one photo of each pair on the copies sheet and moves the other.

    python src/clean.py show-copies
        Draws each photo removed as a near copy (left) next to the photo it
        copies (right), numbered per category, into results/cleaning/copies_review/.

    python src/clean.py put-back kimbap 3 17
        Puts the removed copies with those numbers back into data/clean.

    python src/clean.py add-new
        Copies photos from data/raw into data/clean that are in neither
        data/clean nor data/removed, such as photos from a new search phrase.

    python src/clean.py count
        How many photos each category had, how many were removed, and for what
        reasons.
"""

import argparse
import csv
import hashlib
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
RAW = ROOT / "data" / "raw"
REMOVED = ROOT / "data" / "removed"
OUT = ROOT / "results" / "cleaning"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

THUMB = 180         # size of one picture on a sheet, in pixels
COLUMNS = 8
PER_SHEET = 48
SUSPECTS = 32       # how many suspects to draw per class
# Categories that were renamed: old folder name -> new one. Sheets and lists
# made before the rename still use the old name.
RENAMED = {"ramen": "noodles_ramen", "sandwich": "sandwich_burgers"}
SAME = 0.95         # similarity above which two images count as near copies


def images_by_class(folder):
    folder = Path(folder)
    if not folder.exists():
        return {}
    return {
        d.name: sorted(p for p in d.iterdir()
                       if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        for d in sorted(folder.iterdir()) if d.is_dir()
    }


# ---------------------------------------------------------------------------
# Drawing sheets
# ---------------------------------------------------------------------------


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow older than 10.1
        return ImageFont.load_default()


def thumbnail(path):
    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((THUMB, THUMB))
            return image
    except Exception:
        broken = Image.new("RGB", (THUMB, THUMB), (235, 235, 235))
        ImageDraw.Draw(broken).text((10, THUMB // 2), "cannot open", fill=(160, 0, 0),
                                    font=font(16))
        return broken


def draw_sheet(items, title, out_path):
    """items: a list of (path, caption lines). Draws them in a grid."""
    rows = (len(items) + COLUMNS - 1) // COLUMNS
    cell_w, cell_h = THUMB + 12, THUMB + 64
    sheet = Image.new("RGB", (COLUMNS * cell_w + 12, rows * cell_h + 56), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 12), title, fill="black", font=font(26))

    for slot, (path, lines) in enumerate(items):
        x = 12 + (slot % COLUMNS) * cell_w
        y = 56 + (slot // COLUMNS) * cell_h
        picture = thumbnail(path)
        sheet.paste(picture, (x + (THUMB - picture.width) // 2,
                              y + (THUMB - picture.height) // 2))
        for number, line in enumerate(lines):
            draw.text((x, y + THUMB + 4 + number * 18), line, fill="black", font=font(15))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def look(args):
    classes = images_by_class(CLEAN)
    if not classes:
        sys.exit(f"{CLEAN} has no class folders. Copy data/raw to data/clean first.")
    folder = OUT / "look"
    if folder.exists():
        shutil.rmtree(folder)
    for name, paths in classes.items():
        pages = (len(paths) + PER_SHEET - 1) // PER_SHEET
        for page in range(pages):
            chunk = paths[page * PER_SHEET:(page + 1) * PER_SHEET]
            items = [(p, [f"{name}/{p.name}"]) for p in chunk]
            out = draw_sheet(
                items, f"{name}   sheet {page + 1} of {pages}   ({len(paths)} images)",
                folder / f"{name}_{page + 1:02d}.png",
            )
            print(f"wrote {out.relative_to(ROOT)}")
    print("\nOpen every sheet and look at every photo.")


# ---------------------------------------------------------------------------
# Asking the rest of the data
# ---------------------------------------------------------------------------


def describe(paths):
    """512 numbers per image from ResNet18 trained on ImageNet, one row each.

    Rows are cached in results/cleaning/features.npz, so a second run only
    reads the images that are new.
    """
    import torch
    from torchvision import models

    cache_path = OUT / "features.npz"
    cache = {}
    if cache_path.exists():
        stored = np.load(cache_path, allow_pickle=False)
        cache = dict(zip(stored["keys"].tolist(), stored["rows"]))

    def key(path):
        return hashlib.md5(Path(path).read_bytes()).hexdigest()

    keys = [key(p) for p in paths]
    todo = [i for i, k in enumerate(keys) if k not in cache]
    if todo:
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        network = models.resnet18(weights=weights)
        network.fc = torch.nn.Identity()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        network.to(device).eval()
        steps = weights.transforms()
        print(f"describing {len(todo)} images with ResNet18 ...")
        with torch.no_grad():
            for start in range(0, len(todo), 32):
                batch, kept = [], []
                for i in todo[start:start + 32]:
                    try:
                        with Image.open(paths[i]) as image:
                            batch.append(steps(image.convert("RGB")))
                        kept.append(i)
                    except Exception:
                        cache[keys[i]] = np.full(512, np.nan, dtype=np.float32)
                if batch:
                    rows = network(torch.stack(batch).to(device)).cpu().numpy()
                    for i, row in zip(kept, rows):
                        cache[keys[i]] = row.astype(np.float32)
                print(f"  {min(start + 32, len(todo))}/{len(todo)}")
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, keys=np.array(list(cache)), rows=np.stack(list(cache.values())))
    return np.stack([cache[k] for k in keys])


def out_of_fold_probabilities(features, labels, num_classes, folds=5, seed=0):
    """For every image, the probability of its own label, from a classifier
    that was trained on the other images and never saw this one."""
    import torch

    x = torch.from_numpy(features / np.linalg.norm(features, axis=1, keepdims=True))
    y = torch.from_numpy(labels)
    order = np.random.default_rng(seed).permutation(len(labels))
    probabilities = np.zeros((len(labels), num_classes), dtype=np.float32)

    for fold in range(folds):
        held = order[fold::folds]
        rest = np.setdiff1d(order, held)
        torch.manual_seed(seed)
        layer = torch.nn.Linear(x.shape[1], num_classes)
        optimiser = torch.optim.Adam(layer.parameters(), lr=0.01, weight_decay=1e-4)
        for _ in range(300):
            optimiser.zero_grad()
            loss = torch.nn.functional.cross_entropy(layer(x[rest] * 10), y[rest])
            loss.backward()
            optimiser.step()
        with torch.no_grad():
            probabilities[held] = torch.softmax(layer(x[held] * 10), dim=1).numpy()
    return probabilities


def suspects(args):
    classes = images_by_class(CLEAN)
    if not classes:
        sys.exit(f"{CLEAN} has no class folders. Copy data/raw to data/clean first.")
    names = list(classes)
    paths = [p for name in names for p in classes[name]]
    labels = np.array([names.index(p.parent.name) for p in paths], dtype=np.int64)

    features = describe(paths)
    readable = ~np.isnan(features).any(axis=1)
    for path in np.array(paths, dtype=object)[~readable]:
        print(f"  cannot open {path.relative_to(CLEAN)}: remove it")
    paths = [p for p, ok in zip(paths, readable) if ok]
    features, labels = features[readable], labels[readable]

    probabilities = out_of_fold_probabilities(features, labels, len(names))
    own = probabilities[np.arange(len(labels)), labels]
    guess = probabilities.argmax(1)

    if (OUT / "suspects").exists():
        shutil.rmtree(OUT / "suspects")
    rows = []
    for index, name in enumerate(names):
        members = np.flatnonzero(labels == index)
        ranked = members[np.argsort(own[members])]
        items = []
        for rank, i in enumerate(ranked[:SUSPECTS], start=1):
            lines = [f"{rank}. {paths[i].name}", f"{name}: {own[i]:.0%}"]
            if guess[i] != index:
                lines.append(f"looks like {names[guess[i]]}")
            items.append((paths[i], lines))
        out = draw_sheet(
            items, f"{name}: the {len(items)} images that look least like the rest "
                   f"of {name}", OUT / "suspects" / f"{name}.png")
        print(f"wrote {out.relative_to(ROOT)}")
        for rank, i in enumerate(ranked, start=1):
            rows.append([f"{name}/{paths[i].name}", name, rank, f"{own[i]:.4f}",
                         names[guess[i]]])

    # Near copies: the same picture resized, re-encoded, or with a watermark.
    unit = features / np.linalg.norm(features, axis=1, keepdims=True)
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, 0)
    first, second = np.nonzero(np.triu(similarity) > SAME)
    pairs = sorted(zip(first, second), key=lambda ij: -similarity[ij])
    items = []
    for a, b in pairs[:PER_SHEET // 2]:
        items.append((paths[a], [f"{paths[a].parent.name}/{paths[a].name}",
                                 f"same as next, {similarity[a, b]:.2f}"]))
        items.append((paths[b], [f"{paths[b].parent.name}/{paths[b].name}", ""]))
    if items:
        out = draw_sheet(items, f"{len(pairs)} pairs of near copies "
                                f"(similarity above {SAME})", OUT / "suspects" / "copies.png")
        print(f"wrote {out.relative_to(ROOT)}")
    else:
        print("no near copies found")

    with open(OUT / "suspects" / "suspects.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "label", "rank_in_class", "probability_of_label",
                         "looks_like"])
        writer.writerows(rows)
        for a, b in pairs:
            writer.writerow([f"{paths[a].parent.name}/{paths[a].name}", "copy of",
                             f"{paths[b].parent.name}/{paths[b].name}",
                             f"{similarity[a, b]:.4f}", ""])
    print(f"wrote {(OUT / 'suspects' / 'suspects.csv').relative_to(ROOT)}")

    print(f"\nAgreement with the label, over all {len(labels)} images: "
          f"{(guess == labels).mean():.1%} would be labelled the same by the rest "
          f"of your data.")
    print("Look at each suspect and decide. Some are fine pictures "
          "that are just unusual, and those are worth keeping.")


# ---------------------------------------------------------------------------
# Removing, and counting what you removed
# ---------------------------------------------------------------------------


def expand(names):
    """File names as given, with patterns such as eggs/f101_omelette_* expanded."""
    files = []
    for name in names:
        if any(c in name for c in "*?["):
            matches = sorted(str(p.relative_to(CLEAN)) for p in CLEAN.glob(name)
                             if p.is_file())
            if not matches:
                print(f"  nothing in data/clean matches {name}")
            files.extend(matches)
        else:
            files.append(name)
    return list(dict.fromkeys(files))  # each file once, in order


def remove(args):
    move_out(expand(args.files), args.reason)


def move_out(files, reason):
    log = REMOVED / "log.csv"
    new_log = not log.exists()
    REMOVED.mkdir(parents=True, exist_ok=True)
    moved = 0
    folders = set()
    with open(log, "a", newline="") as handle:
        writer = csv.writer(handle)
        if new_log:
            writer.writerow(["file", "class", "reason", "when"])
        for name in files:
            category, _, rest = name.partition("/")
            if not (CLEAN / name).exists() and category in RENAMED:
                name = f"{RENAMED[category]}/{rest}"
            source = CLEAN / name
            if not source.exists():
                print(f"  not found: data/clean/{name}. Write it as category/file, "
                      "for example kimbap/web_kimbap_0012.jpg")
                continue
            target = REMOVED / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target))
            writer.writerow([name, source.parent.name, reason,
                             datetime.now().isoformat(timespec="seconds")])
            moved += 1
            folders.add(source.parent)
            print(f"  moved {name}")
    print(f"moved {moved} file(s) into data/removed/, reason: {reason}")
    for folder in folders:
        if not any(folder.iterdir()):
            folder.rmdir()
            print(f"data/clean/{folder.name} is now empty, so it is no longer a category")


def decided(record, choose):
    """The files to remove, chosen once and then always the same.

    The first time, `choose()` picks them (from suspects.csv) and they are
    written into `record`. After that, `record` is read instead, so running the
    same cell again removes the same files even if suspects.csv has changed.
    """
    record = OUT / "decided" / record
    if record.exists():
        files = [line.strip() for line in record.read_text().splitlines() if line.strip()]
        print(f"using the files chosen before, from {record.relative_to(ROOT)}")
        return files
    files = choose()
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text("".join(f + "\n" for f in files))
    return files


def read_suspects():
    table = OUT / "suspects" / "suspects.csv"
    if not table.exists():
        sys.exit("No suspects.csv yet. Run `clean.py suspects` first.")
    with open(table, newline="") as handle:
        return list(csv.reader(handle))[1:]


def remove_suspects(args):
    def choose():
        rows = read_suspects()
        labels = sorted({r[1] for r in rows if r[1] != "copy of"})
        old_names = {new: old for old, new in RENAMED.items()}
        if args.category not in labels and old_names.get(args.category) in labels:
            args.category = old_names[args.category]
        if args.category not in labels:
            sys.exit(f"No category {args.category!r} in suspects.csv. "
                     f"It has: {', '.join(labels)}")
        by_rank = {int(r[2]): r[0] for r in rows if r[1] == args.category}
        files = []
        for rank in args.ranks:
            if rank in by_rank:
                files.append(by_rank[rank])
                print(f"  number {rank} on the {args.category} sheet is {by_rank[rank]}")
            else:
                print(f"  there is no number {rank} on the {args.category} sheet")
        return files
    ranks = "_".join(str(r) for r in args.ranks)
    move_out(decided(f"suspects_{args.category}_{ranks}.txt", choose), args.reason)


def remove_copies(args):
    def choose():
        # Pairs that share a photo form one group of copies. From each group,
        # keep the photo that comes first and remove the others.
        group = {}

        def find(f):
            while group.setdefault(f, f) != f:
                f = group[f]
            return f

        order = []
        for row in read_suspects():
            if row[1] != "copy of":
                continue
            for f in (row[0], row[2]):
                if f not in group:
                    order.append(f)
            group[find(row[2])] = find(row[0])
        keeper, files = {}, []
        for f in order:
            root = find(f)
            if root not in keeper:
                keeper[root] = f
            else:
                files.append(f)
                print(f"  keep {keeper[root]}, remove {f}")
        return files
    move_out(decided("copies.txt", choose), args.reason)


def copies_list():
    """The photos removed as near copies, in a fixed order, by category."""
    record = OUT / "decided" / "copies.txt"
    if not record.exists():
        sys.exit("No copies were removed yet (results/cleaning/decided/copies.txt).")
    by_category = defaultdict(list)
    for line in record.read_text().splitlines():
        if not line.strip():
            continue
        category, _, rest = line.strip().partition("/")
        category = RENAMED.get(category, category)
        by_category[category].append(f"{category}/{rest}")
    return by_category


def show_copies(args):
    by_category = copies_list()
    names = [n for c in sorted(by_category) for n in by_category[c]]
    removed = [REMOVED / n if (REMOVED / n).exists() else CLEAN / n for n in names]
    kept = [p for paths in images_by_class(CLEAN).values() for p in paths]

    features = describe(removed + kept)
    unit = features / np.linalg.norm(features, axis=1, keepdims=True)
    unit = np.nan_to_num(unit)
    similarity = unit[:len(removed)] @ unit[len(removed):].T
    for i, path in enumerate(removed):  # a photo put back is not its own copy
        if path.parent.parent == CLEAN:
            similarity[i, kept.index(path)] = -1
    closest = similarity.argmax(1)

    folder = OUT / "copies_review"
    if folder.exists():
        shutil.rmtree(folder)
    pairs = PER_SHEET // 2
    start = 0
    for category in sorted(by_category):
        count = len(by_category[category])
        rows = list(range(start, start + count))
        start += count
        pages = (count + pairs - 1) // pairs
        for page in range(pages):
            items = []
            for number, i in enumerate(rows[page * pairs:(page + 1) * pairs],
                                       start=page * pairs + 1):
                back = removed[i].parent.parent == CLEAN
                items.append((removed[i], [f"{number}. " + ("put back" if back else "removed"),
                                           removed[i].name]))
                match = kept[closest[i]]
                items.append((match, [f"kept, {similarity[i, closest[i]]:.2f}, "
                                      f"{match.parent.name}", match.name]))
            out = draw_sheet(items, f"{category}: removed copy (left) and the photo it "
                                    f"copies (right), sheet {page + 1} of {pages}",
                             folder / f"{category}_{page + 1:02d}.png")
            print(f"wrote {out.relative_to(ROOT)}")
    print("\nIn each pair, the left photo was removed and the right one kept. To put "
          "a removed photo back, use its number with `clean.py put-back`.")


def put_back(args):
    by_category = copies_list()
    if args.category not in by_category:
        sys.exit(f"No copies were removed from {args.category!r}. "
                 f"Categories with copies: {', '.join(sorted(by_category))}")
    names = by_category[args.category]
    for number in args.numbers:
        if not 1 <= number <= len(names):
            print(f"  there is no number {number} for {args.category}")
            continue
        name = names[number - 1]
        if (CLEAN / name).exists():
            print(f"  {number}. {name} is already back")
            continue
        (CLEAN / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(REMOVED / name), str(CLEAN / name))
        print(f"  {number}. put {name} back into data/clean")


def add_new(args):
    added = Counter()
    for name, paths in images_by_class(RAW).items():
        for path in paths:
            relative = Path(name) / path.name
            if (CLEAN / relative).exists() or (REMOVED / relative).exists():
                continue
            (CLEAN / name).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, CLEAN / relative)
            added[name] += 1
    if not added:
        print("no new photos in data/raw")
    for name, number in sorted(added.items()):
        print(f"added {number} new photo(s) to data/clean/{name}")


def count(args):
    downloaded = {k: len(v) for k, v in images_by_class(RAW).items()}
    kept = {k: len(v) for k, v in images_by_class(CLEAN).items()}
    removed = defaultdict(Counter)
    log = REMOVED / "log.csv"
    if log.exists():
        with open(log) as handle:
            for row in csv.DictReader(handle):
                if (REMOVED / row["file"]).exists():
                    removed[row["class"]][row["reason"]] += 1

    print(f"{'class':24s} {'downloaded':>10s} {'removed':>8s} {'kept':>6s} {'other':>6s}")
    for name in sorted(set(downloaded) | set(kept)):
        gone = sum(removed[name].values())
        other = downloaded.get(name, 0) - gone - kept.get(name, 0)
        print(f"{name:24s} {downloaded.get(name, 0):10d} {gone:8d} "
              f"{kept.get(name, 0):6d} {other:6d}")
    reasons = Counter()
    for tally in removed.values():
        reasons.update(tally)
    if reasons:
        print("\nreasons")
        for reason, number in reasons.most_common():
            print(f"  {number:4d}  {reason}")
    print("\n\"other\" is images that are in data/raw but neither in data/clean nor "
          "removed with `clean.py remove`, for example ones you deleted by hand. "
          "Their reasons are not recorded.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("look", help="draw every image onto sheets")
    commands.add_parser("suspects", help="find images that look unlike their class, and near copies")
    removing = commands.add_parser("remove", help="move images out of data/clean")
    removing.add_argument("files", nargs="+", help="category/file, e.g. kimbap/web_kimbap_0012.jpg, or a pattern such as \"eggs/f101_omelette_*\"")
    removing.add_argument("--reason", required=True,
                          help="why it is removed")
    by_number = commands.add_parser("remove-suspects",
                                    help="remove photos by their number on a suspects sheet")
    by_number.add_argument("category")
    by_number.add_argument("ranks", nargs="+", type=int)
    by_number.add_argument("--reason", required=True)
    copies = commands.add_parser("remove-copies",
                                 help="keep one photo of each pair on the copies sheet")
    copies.add_argument("--reason", required=True)
    commands.add_parser("show-copies",
                        help="draw each removed copy next to the photo it copies")
    back = commands.add_parser("put-back", help="put removed copies back, by number")
    back.add_argument("category")
    back.add_argument("numbers", nargs="+", type=int)
    commands.add_parser("add-new", help="copy new photos from data/raw into data/clean")
    commands.add_parser("count", help="how many you removed, by class and by reason")
    args = parser.parse_args()
    {"look": look, "suspects": suspects, "remove": remove, "remove-suspects": remove_suspects,
     "remove-copies": remove_copies, "show-copies": show_copies,
     "put-back": put_back, "add-new": add_new,
     "count": count}[args.command](args)


if __name__ == "__main__":
    main()
