"""Tests of the yolocl Python module against the stored references.

MODULE:     yolocl_test
AUTHOR(S):  Yann Chemin
PURPOSE:    Load libyolocl through the Python module, run the bundled nano
            models on the bundled images, and compare with the Ultralytics
            references in tests/data/reference, as tests/install_test.py does
            for the command. Needs an OpenCL device (PoCL is enough).

SPDX-License-Identifier: Unlicense

Environment:
    YOLOCL_LIBRARY  libyolocl to test (default: the installed one)
    YOLOCL_DEVICE   OpenCL device (default: the library's choice)
"""

import json
from pathlib import Path

import numpy as np
import pytest

import yolocl

DATA = Path(__file__).resolve().parents[2] / "tests" / "data"
MODELS, IMAGES, REF = DATA / "models", DATA / "images", DATA / "reference"


@pytest.fixture(scope="module")
def ctx():
    with yolocl.Context() as c:
        yield c


def ref(model, image):
    return json.loads((REF / f"{model}__{image}.json").read_text())


def test_version_and_abi():
    assert yolocl.version().count(".") == 2
    assert yolocl.abi_version() == yolocl._lib.ABI_VERSION


def test_context(ctx):
    assert ctx.device_name and ctx.profile in ("cpu", "igpu", "dgpu", "egpu")
    assert (
        "Platform" in yolocl.list_devices()
        or ctx.platform_name in yolocl.list_devices()
    )


def test_bad_inputs(ctx, tmp_path):
    with pytest.raises(yolocl.Error, match="model not found"):
        yolocl.Model(ctx, str(tmp_path / "none.yolocl"))
    bad = tmp_path / "bad.yolocl"
    bad.write_bytes(b"not a model")
    with pytest.raises(yolocl.Error, match="cannot load"):
        yolocl.Model(ctx, str(bad))
    with pytest.raises(ValueError):
        yolocl.Context(profile="tpu")


def test_segment_matches_reference(ctx):
    m = yolocl.Model(ctx, str(MODELS / "yolo26n-seg.yolocl"))
    assert m.task == "segment" and "person" in m.classes and m.input_size == (640, 640)
    res = m.predict(IMAGES / "bus.jpg")
    expect = ref("yolo26n-seg", "bus")["objects"]
    got = sorted(res.objects, key=lambda o: -o["score"])
    assert len(got) == len(expect)
    for g, e in zip(got, sorted(expect, key=lambda o: -o["confidence"]), strict=True):
        assert g["cls"] == e["class_id"]
        assert g["score"] == pytest.approx(e["confidence"], abs=0.02)
        assert np.allclose(g["box"], e["box"], atol=4)
        assert g["polygon"] and g["area_px"] > 0
    doc = json.loads(res.to("json"))
    assert len(doc["objects"]) == len(expect) and "bus.jpg" in res.to("json")


def test_array_input_same_as_file(ctx):
    from osgeo import gdal

    ds = gdal.Open(str(IMAGES / "zidane.jpg"))
    rgb = np.dstack([ds.GetRasterBand(b).ReadAsArray() for b in (1, 2, 3)])
    m = yolocl.Model(ctx, str(MODELS / "yolo26n-pose.yolocl"))
    a, f = m.predict(rgb), m.predict(IMAGES / "zidane.jpg")
    assert [o["name"] for o in a.objects] == [o["name"] for o in f.objects]
    assert np.allclose(
        [o["box"] for o in a.objects], [o["box"] for o in f.objects], atol=0.5
    )
    assert len(a.objects[0]["keypoints"]) == 17
    assert a.geotransform is None and a.source is None
    with pytest.raises(TypeError):
        m.predict(rgb.astype(np.float32))


def test_classify_semantic_depth(ctx, tmp_path):
    cls = yolocl.Model(ctx, str(MODELS / "yolo26n-cls.yolocl")).predict(
        IMAGES / "bus.jpg", topk=5
    )
    assert (
        cls.model.classes.index(cls.top[0][0]) == ref("yolo26n-cls", "bus")["top5"][0]
    )

    sem = yolocl.Model(ctx, str(MODELS / "yolo26n-sem.yolocl")).predict(
        IMAGES / "bus.jpg"
    )
    assert (
        sem.class_map.shape == (sem.height, sem.width)
        and sum(sem.class_pixels.values()) == sem.width * sem.height
    )
    sem.write_raster(str(tmp_path / "classes.tif"))
    assert (tmp_path / "classes.tif").stat().st_size > 0

    dep = yolocl.Model(ctx, str(MODELS / "yolo26n-depth.yolocl")).predict(
        IMAGES / "bus.jpg"
    )
    assert (
        dep.depth.shape == (dep.height, dep.width)
        and dep.depth_stats["max"] >= dep.depth_stats["min"]
    )
    dep.write_annotated(str(tmp_path / "depth.png"))
    assert (tmp_path / "depth.png").stat().st_size > 0


def test_class_filter(ctx):
    m = yolocl.Model(ctx, str(MODELS / "yolo26n-seg.yolocl"))
    res = m.predict(IMAGES / "bus.jpg", classes=["bus"])
    assert res.objects and {o["name"] for o in res.objects} == {"bus"}
