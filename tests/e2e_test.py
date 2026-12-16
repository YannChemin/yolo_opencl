"""End-to-end comparison of the yolocl command with Ultralytics predict.

MODULE:     e2e_test
AUTHOR(S):  Yann Chemin
PURPOSE:    Run every exported model found in $YOLOCL_TEST_MODELS on the
            Ultralytics sample images with the yolocl command, and compare its
            JSON output with Ultralytics' own predictions from the matching
            .pt file in $YOLOCL_TEST_WEIGHTS (square letterbox, rect=False,
            as the exported fixed-size model sees the image).

SPDX-License-Identifier: Unlicense

Environment:
    YOLOCL_TEST_MODELS   directory of .yolocl files (required)
    YOLOCL_TEST_WEIGHTS  directory of the .pt files (default ~/models/yolo)
    YOLOCL_BIN           yolocl executable (default: yolocl on PATH)
    YOLOCL_DEVICE        OpenCL device passed to yolocl
    ULTRALYTICS_PATH     Ultralytics source tree (default ~/dev/ultralytics)
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

MODELS = Path(os.environ.get("YOLOCL_TEST_MODELS", "/nonexistent"))
WEIGHTS = Path(os.environ.get("YOLOCL_TEST_WEIGHTS", Path.home() / "models/yolo"))
ULTRA = Path(os.environ.get("ULTRALYTICS_PATH", Path.home() / "dev/ultralytics"))
BIN = os.environ.get("YOLOCL_BIN") or shutil.which("yolocl")
ASSETS = ULTRA / "ultralytics/assets"
IMAGES = ["bus.jpg", "zidane.jpg"]

gdal.UseExceptions()

pytestmark = pytest.mark.skipif(
    not MODELS.is_dir() or not BIN or not ASSETS.is_dir(),
    reason="needs $YOLOCL_TEST_MODELS, the yolocl binary and the Ultralytics assets",
)


def model_files():
    if not MODELS.is_dir():
        return []
    return sorted(
        p for p in MODELS.glob("*.yolocl") if (WEIGHTS / (p.stem + ".pt")).exists()
    )


def run_yolocl(model, image, tmp_path, *extra):
    cmd = [BIN, "-m", str(model), "-f", "json", "-q", str(image), *extra]
    if os.environ.get("YOLOCL_DEVICE"):
        cmd += ["-d", os.environ["YOLOCL_DEVICE"]]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=tmp_path)
    return json.loads(out.stdout)


@pytest.fixture(scope="session")
def ultralytics_yolo():
    sys.path.insert(0, str(ULTRA))
    from ultralytics import YOLO

    return YOLO


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    )


@pytest.mark.parametrize(
    "model", model_files(), ids=lambda p: getattr(p, "stem", str(p))
)
@pytest.mark.parametrize("image", IMAGES)
def test_matches_ultralytics(model, image, tmp_path, ultralytics_yolo):
    """yolocl agrees with Ultralytics within float tolerance."""
    img = ASSETS / image
    ours = run_yolocl(model, img, tmp_path)
    ref = ultralytics_yolo(str(WEIGHTS / (model.stem + ".pt")))(
        str(img), rect=False, verbose=False
    )[0]
    task = ours["task"]

    if task in ("detect", "segment", "pose", "obb"):
        if task == "obb":
            rb = ref.obb.xyxy.numpy()
            rc, rs = ref.obb.cls.numpy(), ref.obb.conf.numpy()
        else:
            rb = ref.boxes.xyxy.numpy()
            rc, rs = ref.boxes.cls.numpy(), ref.boxes.conf.numpy()
        objs = ours["objects"]
        # Detections near the threshold may fall either side of it.
        sure = [i for i in range(len(rs)) if rs[i] > 0.27]
        used = set()
        for i in sure:
            best, bi = 0.0, -1
            for j, o in enumerate(objs):
                if j in used or o["class_id"] != int(rc[i]):
                    continue
                v = iou(rb[i], o["box"])
                if v > best:
                    best, bi = v, j
            assert best > 0.97, (
                f"reference detection {i} ({rb[i]}) unmatched, IoU {best:.3f}"
            )
            used.add(bi)
            o = objs[bi]
            assert abs(o["confidence"] - rs[i]) < 0.02
            if task == "pose":
                k = ref.keypoints.data.numpy()[i]
                for q, kp in enumerate(o["keypoints"]):
                    if k[q, 2] > 0.5:
                        assert abs(kp["x"] - k[q, 0]) < 3 and abs(kp["y"] - k[q, 1]) < 3
            if task == "segment":
                area = float(ref.masks.data.numpy()[i].sum())
                gain = min(
                    ref.masks.data.shape[1] / ref.orig_shape[0],
                    ref.masks.data.shape[2] / ref.orig_shape[1],
                )
                area /= gain * gain
                assert abs(o["area_px"] - area) / area < 0.05
        assert len(objs) <= len(rs) + 2
    elif task == "classify":
        top = ref.probs.top5
        assert ours["top"][0]["class_id"] == top[0]
        assert abs(ours["top"][0]["probability"] - float(ref.probs.top1conf)) < 0.01
    elif task == "semantic":
        ras = tmp_path / "cls.tif"
        run_yolocl(model, img, tmp_path, "-r", str(ras))

        mine = gdal.Open(str(ras)).ReadAsArray()
        theirs = (
            ref.semantic_mask.data.numpy() if hasattr(ref, "semantic_mask") else None
        )
        if theirs is None:
            pytest.skip("this Ultralytics version exposes no semantic mask")
        theirs = np.squeeze(theirs)
        if theirs.ndim == 3:
            theirs = theirs.argmax(0)
        assert (mine == theirs).mean() > 0.99
    elif task == "depth":
        ras = tmp_path / "d.tif"
        run_yolocl(model, img, tmp_path, "-r", str(ras))

        mine = gdal.Open(str(ras)).ReadAsArray()
        theirs = np.squeeze(ref.depth.data.numpy() if hasattr(ref, "depth") else None)
        assert mine.shape == theirs.shape
        assert np.median(np.abs(mine - theirs) / np.maximum(theirs, 1e-3)) < 0.01
