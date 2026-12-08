"""Put a trained model into the web app. Adapted from Assignment 1.

    python src/export_web.py --tag run

reads results/run_model.pt and writes three files into docs/:

    model.onnx     the whole network, in the ONNX format the browser can run.
                   Its weights are stored at half precision (float16), so the
                   file is about 22 MB instead of 45 MB, small enough to upload
                   on GitHub's website. The browser turns them back into
                   float32 when it loads the model and computes in float32.
    model.json     the category names and how a photo has to be prepared
    selftest.json  three test photos plus the answers model.onnx gives them

When the app opens, it runs those three photos through the network in the
browser and compares the answers with these. If they disagree, the self test
fails: the app then prepares photos differently from training.

Export only the model to publish. Every committed model.onnx stays in the
history of the repository.
"""

import argparse
import base64
import copy
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import CROP, MEAN, RESIZE, STD, prepare_image
from train import load

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "mas1004-onnx-v1"


def selftest_picture(path):
    """One of your images as a RESIZE x RESIZE square.

    It is already the size the page resizes to, so the page only has to cut
    out the middle and scale the numbers. What the self test checks is those
    steps, and the network itself.
    """
    image = Image.open(path).convert("RGB")
    width, height = image.size
    scale = RESIZE / min(width, height)
    image = image.resize(
        (max(RESIZE, round(width * scale)), max(RESIZE, round(height * scale))),
        Image.BILINEAR,
    )
    left = (image.width - RESIZE) // 2
    top = (image.height - RESIZE) // 2
    return image.crop((left, top, left + RESIZE, top + RESIZE))


def write_onnx(model, path):
    example = torch.zeros(1, 3, CROP, CROP)
    torch.onnx.export(
        model, (example,), str(path),
        input_names=["image"], output_names=["logits"],
        dynamo=True, external_data=False,
    )


def store_half(path):
    """Store the large weights as float16, with a Cast back to float32.

    Each large float32 weight W becomes a float16 weight W_fp16 and a Cast
    node at the start of the graph that turns it back into float32 under the
    name W. Everything after that is exactly as before, and computes in
    float32. Only the stored numbers are rounded.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(path))
    graph = model.graph
    casts, keep = [], []
    for weight in graph.initializer:
        if weight.data_type != TensorProto.FLOAT or np.prod(weight.dims) < 1024:
            keep.append(weight)
            continue
        half = numpy_helper.from_array(
            numpy_helper.to_array(weight).astype(np.float16), weight.name + "_fp16")
        keep.append(half)
        casts.append(helper.make_node("Cast", [half.name], [weight.name],
                                      to=TensorProto.FLOAT,
                                      name=weight.name + "_to_float32"))
    del graph.initializer[:]
    graph.initializer.extend(keep)
    nodes = casts + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def run_onnx(path, x):
    import onnxruntime
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(None, {"image": np.asarray(x, dtype=np.float32)})[0]


def export(model, class_names, sample_paths, prepare=prepare_image, out_dir="docs"):
    """Write model.onnx, model.json and selftest.json.

    Arguments
        model         a trained model that takes (1, 3, 224, 224)
        class_names   the list load_folder gave you, in the same order
        sample_paths  image files, of which the first three go in the self test
        prepare       the function that prepared your training images
        out_dir       where to write. Leave this alone.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        outputs = model(torch.zeros(1, 3, CROP, CROP)).shape[-1]
    if outputs != len(class_names):
        raise ValueError(
            f"The model has {outputs} outputs but you gave {len(class_names)} "
            "class names."
        )

    pictures = [selftest_picture(p) for p in list(sample_paths)[:3]]
    if not pictures:
        raise ValueError("Give at least one image for the self test.")
    inputs = np.stack([prepare(picture) for picture in pictures]).astype(np.float32)
    if inputs.shape[1:] != (3, CROP, CROP):
        raise ValueError(
            f"prepare_image gave shape {inputs.shape[1:]}, not (3, {CROP}, {CROP})."
        )
    with torch.no_grad():
        expected = model(torch.from_numpy(inputs)).numpy()

    onnx_path = out_path / "model.onnx"
    write_onnx(model, onnx_path)
    store_half(onnx_path)

    # The half-precision file has to give the answers PyTorch gave: the same
    # category, and nearly the same numbers.
    replayed = np.concatenate([run_onnx(onnx_path, row[None]) for row in inputs])
    gap = float(np.abs(replayed - expected).max())
    same = bool((replayed.argmax(1) == expected.argmax(1)).all())
    if gap > 0.1 or not same:
        raise RuntimeError(
            f"model.onnx answers differently from PyTorch (gap {gap:.4f}, "
            f"same categories: {same})."
        )
    # The browser is checked against what model.onnx itself gives.
    expected = replayed

    (out_path / "model.json").write_text(json.dumps({
        "format": FORMAT,
        "labels": list(class_names),
        "input": {"name": "image", "resize": RESIZE, "crop": CROP,
                  "mean": list(MEAN), "std": list(STD)},
        "output": {"name": "logits"},
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
    }, indent=2))

    cases = []
    for picture, logits in zip(pictures, expected):
        buffer = io.BytesIO()
        picture.save(buffer, "PNG")
        cases.append({
            "png": base64.b64encode(buffer.getvalue()).decode("ascii"),
            "logits": [round(float(v), 4) for v in logits],
        })
    (out_path / "selftest.json").write_text(json.dumps({"cases": cases}))

    megabytes = onnx_path.stat().st_size / 1e6
    print(f"wrote {onnx_path}   {megabytes:.1f} MB")
    print(f"wrote {out_path / 'model.json'}   {', '.join(class_names)}")
    print(f"wrote {out_path / 'selftest.json'}   {len(cases)} images, "
          f"ONNX agrees with PyTorch (largest gap {gap:.4f}, same categories)")


def find(paths):
    """The test photos, where they are now.

    A run on Colab may have read the photos from a temporary copy, such as
    /content/clean, that is gone in a later session. The same photo is then
    looked for in data/clean, by its category folder and file name.
    """
    found = []
    for path in map(Path, paths):
        if not path.exists():
            path = ROOT / "data" / "clean" / path.parent.name / path.name
        if path.exists():
            found.append(path)
    if not found:
        raise SystemExit("None of the test photos of this run can be found, "
                         "neither where they were nor in data/clean.")
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True,
                        help="the --tag of the run.py run you want to publish")
    args = parser.parse_args()

    results = ROOT / "results"
    model_path = results / f"{args.tag}_model.pt"
    settings_path = results / f"{args.tag}_settings.json"
    if not model_path.exists() or not settings_path.exists():
        raise SystemExit(
            f"There is no {model_path.name} in results/. Run "
            f"`python src/run.py --tag {args.tag}` first."
        )

    settings = json.loads(settings_path.read_text())
    export(load(model_path), settings["class_names"], find(settings["test_paths"]),
           out_dir=ROOT / "docs")
    print(f"\nExported the model from the run tagged {args.tag!r} "
          f"(test accuracy {settings['test_accuracy']:.1%}).")


if __name__ == "__main__":
    main()
