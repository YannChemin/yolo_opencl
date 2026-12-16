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

import pytest
import reference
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


@pytest.mark.parametrize(
    "model", model_files(), ids=lambda p: getattr(p, "stem", str(p))
)
@pytest.mark.parametrize("image", IMAGES)
def test_matches_ultralytics(model, image, tmp_path, ultralytics_yolo):
    """yolocl agrees with Ultralytics within float tolerance."""
    img = ASSETS / image
    ours = run_yolocl(model, img, tmp_path)
    res = ultralytics_yolo(str(WEIGHTS / (model.stem + ".pt")))(
        str(img), rect=False, verbose=False
    )[0]
    ref, ref_raster = reference.from_ultralytics(res, ours["task"])
    our_raster = None
    if ref_raster is not None:
        ras = tmp_path / "out.tif"
        run_yolocl(model, img, tmp_path, "-r", str(ras))
        our_raster = gdal.Open(str(ras)).ReadAsArray()
    reference.compare(ours, ref, ref_raster, our_raster)
