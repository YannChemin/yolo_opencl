"""Installation test: an installed yolocl against stored references.

MODULE:     install_test
AUTHOR(S):  Yann Chemin
PURPOSE:    Run the yolocl command with the nano models bundled in
            tests/data/models on the bundled images, and compare its JSON
            output with the Ultralytics predictions stored in
            tests/data/reference (written by tools/make-test-reference.py).
            Needs no PyTorch and no Ultralytics, only the yolocl command, an
            OpenCL device, numpy and GDAL's Python bindings.

SPDX-License-Identifier: Unlicense

Environment:
    YOLOCL_BIN     yolocl executable (default: yolocl on PATH)
    YOLOCL_DEVICE  OpenCL device passed to yolocl (default: its own choice)
"""

import json
import os
import shutil
import subprocess

import pytest

pytest.register_assert_rewrite("reference")

import reference
from osgeo import gdal

BIN = os.environ.get("YOLOCL_BIN") or shutil.which("yolocl")

pytestmark = pytest.mark.skipif(not BIN, reason="no yolocl command found")


def run_yolocl(model, image, cwd, *extra):
    cmd = [
        BIN,
        "-m",
        str(reference.DATA / "models" / f"{model}.yolocl"),
        "-f",
        "json",
        "-q",
        str(reference.DATA / "images" / image),
        *extra,
    ]
    if os.environ.get("YOLOCL_DEVICE"):
        cmd += ["-d", os.environ["YOLOCL_DEVICE"]]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=cwd)
    return json.loads(out.stdout)


@pytest.mark.parametrize(
    ("model", "image"), reference.CASES, ids=[f"{m}-{i}" for m, i in reference.CASES]
)
def test_installed_yolocl(model, image, tmp_path):
    """The installed yolocl reproduces the Ultralytics predictions."""
    ref, ref_raster = reference.load(model, image)
    our_raster = None
    if ref_raster is not None:
        ras = tmp_path / "out.tif"
        ours = run_yolocl(model, image, tmp_path, "-r", str(ras))
        our_raster = gdal.Open(str(ras)).ReadAsArray()
    else:
        ours = run_yolocl(model, image, tmp_path)
    reference.compare(ours, ref, ref_raster, our_raster)
