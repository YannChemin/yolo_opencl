#!/usr/bin/python3 -s
"""Write the installation test references from Ultralytics predictions.

MODULE:     make-test-reference
AUTHOR(S):  Yann Chemin
PURPOSE:    Run Ultralytics predict (square letterbox, rect=False, as the
            exported fixed-size model sees the image) on every case listed in
            tests/reference.py, and store the results under
            tests/data/reference. The installation test then checks an
            installed yolocl against them without PyTorch.

SPDX-License-Identifier: Unlicense
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import reference

TASKS = {
    "seg": "segment",
    "pose": "pose",
    "obb": "obb",
    "cls": "classify",
    "sem": "semantic",
    "depth": "depth",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--weights",
        default=Path.home() / "models/yolo",
        type=Path,
        help="directory of the .pt files (default: ~/models/yolo)",
    )
    ap.add_argument(
        "--ultralytics",
        default=Path.home() / "dev/ultralytics",
        type=Path,
        help="Ultralytics source tree (default: ~/dev/ultralytics)",
    )
    args = ap.parse_args()

    sys.path.insert(0, str(args.ultralytics))
    from ultralytics import YOLO

    models = {}
    for model, image in reference.CASES:
        pt = args.weights / f"{model}.pt"
        if not pt.exists():
            sys.exit(f"make-test-reference: missing weights {pt}")
        if model not in models:
            models[model] = YOLO(str(pt))
        img = reference.DATA / "images" / image
        res = models[model](str(img), rect=False, verbose=False)[0]
        task = TASKS[model.rsplit("-", 1)[1]]
        ref, raster = reference.from_ultralytics(res, task)
        reference.save(model, image, ref, raster)
        print(f"{model} {image}: written")


if __name__ == "__main__":
    main()
