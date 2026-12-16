"""Reference predictions and the comparison of yolocl output against them.

MODULE:     reference
AUTHOR(S):  Yann Chemin
PURPOSE:    Turn an Ultralytics prediction into a plain reference (a JSON
            dictionary plus, for semantic and depth models, a raster), store
            and load it, and check yolocl's JSON output against it with the
            tolerances of float32 inference on different devices.

SPDX-License-Identifier: Unlicense
"""

import json
from pathlib import Path

import numpy as np
from osgeo import gdal

gdal.UseExceptions()

DATA = Path(__file__).resolve().parent / "data"

# The installation test cases: every bundled model on the images it has
# something to find in. The oriented-box model is trained on aerial views,
# so it gets the aerial photograph.
CASES = [
    (m, img)
    for m in (
        "yolo26n-seg",
        "yolo26n-pose",
        "yolo26n-cls",
        "yolo26n-sem",
        "yolo26n-depth",
    )
    for img in ("bus.jpg", "zidane.jpg")
] + [("yolo26n-obb", "norfolk_1996.jpg")]

# Stored depth maps keep one pixel in DEPTH_STEP along each axis, which is
# enough to compare the median relative error and keeps the files small.
DEPTH_STEP = 4


def iou(a, b):
    """Return the intersection over union of two xyxy boxes."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    )


def from_ultralytics(res, task):
    """Build a reference from one Ultralytics result.

    :param res: an ``ultralytics.engine.results.Results`` object
    :param task: the yolocl task name (detect, segment, pose, obb, classify,
        semantic or depth)
    :return: ``(ref, raster)``: the reference dictionary, and the class map or
        depth map as a numpy array (``None`` for the other tasks)
    """
    ref = {"task": task}
    raster = None
    if task in ("detect", "segment", "pose", "obb"):
        b = res.obb if task == "obb" else res.boxes
        boxes, cls, conf = b.xyxy.numpy(), b.cls.numpy(), b.conf.numpy()
        objs = []
        for i in range(len(conf)):
            o = {
                "class_id": int(cls[i]),
                "confidence": round(float(conf[i]), 5),
                "box": [round(float(v), 2) for v in boxes[i]],
            }
            if task == "pose":
                k = res.keypoints.data.numpy()[i]
                o["keypoints"] = [[round(float(v), 2) for v in kp] for kp in k]
            if task == "segment":
                md = res.masks.data
                gain = min(
                    md.shape[1] / res.orig_shape[0], md.shape[2] / res.orig_shape[1]
                )
                o["area_px"] = round(float(md.numpy()[i].sum()) / (gain * gain), 1)
            objs.append(o)
        ref["objects"] = objs
    elif task == "classify":
        ref["top5"] = [int(c) for c in res.probs.top5]
        ref["top1conf"] = round(float(res.probs.top1conf), 5)
    elif task == "semantic":
        m = np.squeeze(res.semantic_mask.data.numpy())
        raster = (m.argmax(0) if m.ndim == 3 else m).astype(np.uint8)
    elif task == "depth":
        raster = np.squeeze(res.depth.data.numpy()).astype(np.float32)
    return ref, raster


def paths(model, image):
    """Return the reference JSON path and raster path of one case."""
    stem = DATA / "reference" / f"{model}__{Path(image).stem}"
    return stem.with_suffix(".json"), {
        "semantic": stem.with_suffix(".png"),
        "depth": stem.with_suffix(".depth.tif"),
    }


def save(model, image, ref, raster):
    """Write one case's reference files under tests/data/reference."""
    jpath, rpaths = paths(model, image)
    jpath.parent.mkdir(parents=True, exist_ok=True)
    ref = dict(ref, model=model, image=image)
    if raster is not None:
        rpath = rpaths[ref["task"]]
        if ref["task"] == "depth":
            raster = raster[::DEPTH_STEP, ::DEPTH_STEP]
            ref["raster_step"] = DEPTH_STEP
            drv, dtype, opts = (
                "GTiff",
                gdal.GDT_Float32,
                ["COMPRESS=DEFLATE", "PREDICTOR=3"],
            )
        else:
            ref["raster_step"] = 1
            drv, dtype, opts = "PNG", gdal.GDT_Byte, ["ZLEVEL=9"]
        mem = gdal.GetDriverByName("MEM").Create(
            "", raster.shape[1], raster.shape[0], 1, dtype
        )
        mem.GetRasterBand(1).WriteArray(raster)
        gdal.GetDriverByName(drv).CreateCopy(str(rpath), mem, options=opts)
        mem = None
        ref["raster"] = rpath.name
    jpath.write_text(json.dumps(ref, indent=1) + "\n")


def load(model, image):
    """Read one case's reference: ``(ref, raster)``."""
    jpath, _ = paths(model, image)
    ref = json.loads(jpath.read_text())
    raster = None
    if "raster" in ref:
        raster = gdal.Open(str(jpath.parent / ref["raster"])).ReadAsArray()
    return ref, raster


def compare(ours, ref, ref_raster=None, our_raster=None):
    """Check yolocl output against a reference; raise AssertionError if not.

    :param ours: yolocl's JSON output for the image, as a dictionary
    :param ref: the reference dictionary
    :param ref_raster: the reference class or depth map
    :param our_raster: yolocl's class or depth map at full resolution
    """
    task = ref["task"]
    assert ours["task"] == task, f"task {ours['task']} != {task}"

    if task in ("detect", "segment", "pose", "obb"):
        objs = ours["objects"]
        robjs = ref["objects"]
        # Detections near the 0.25 threshold may fall either side of it.
        used = set()
        for i, r in enumerate(robjs):
            if r["confidence"] <= 0.27:
                continue
            best, bi = 0.0, -1
            for j, o in enumerate(objs):
                if j in used or o["class_id"] != r["class_id"]:
                    continue
                v = iou(r["box"], o["box"])
                if v > best:
                    best, bi = v, j
            assert best > 0.97, (
                f"reference detection {i} {r['box']} unmatched, best IoU {best:.3f}"
            )
            used.add(bi)
            o = objs[bi]
            assert abs(o["confidence"] - r["confidence"]) < 0.02, (
                f"detection {i}: confidence {o['confidence']} != {r['confidence']}"
            )
            if task == "pose":
                for q, (kp, rk) in enumerate(zip(o["keypoints"], r["keypoints"])):
                    if rk[2] > 0.5:
                        assert abs(kp["x"] - rk[0]) < 3 and abs(kp["y"] - rk[1]) < 3, (
                            f"detection {i} keypoint {q}: "
                            f"({kp['x']}, {kp['y']}) != ({rk[0]}, {rk[1]})"
                        )
            if task == "segment":
                a = r["area_px"]
                assert abs(o["area_px"] - a) / a < 0.05, (
                    f"detection {i}: mask area {o['area_px']} != {a}"
                )
        assert len(objs) <= len(robjs) + 2, (
            f"{len(objs)} objects found, reference has {len(robjs)}"
        )
    elif task == "classify":
        top = ours["top"][0]
        assert top["class_id"] == ref["top5"][0], (
            f"top-1 class {top['class_id']} != {ref['top5'][0]}"
        )
        assert abs(top["probability"] - ref["top1conf"]) < 0.01, (
            f"top-1 probability {top['probability']} != {ref['top1conf']}"
        )
    elif task == "semantic":
        step = ref.get("raster_step", 1)
        mine = our_raster[::step, ::step]
        assert mine.shape == ref_raster.shape, f"{mine.shape} != {ref_raster.shape}"
        agree = float((mine == ref_raster).mean())
        assert agree > 0.99, f"class map agreement {agree:.4f}"
    elif task == "depth":
        step = ref.get("raster_step", 1)
        mine = our_raster[::step, ::step]
        assert mine.shape == ref_raster.shape, f"{mine.shape} != {ref_raster.shape}"
        rel = float(np.median(np.abs(mine - ref_raster) / np.maximum(ref_raster, 1e-3)))
        assert rel < 0.01, f"median relative depth error {rel:.4f}"
