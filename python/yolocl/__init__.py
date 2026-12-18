"""Python module for libyolocl: YOLO inference on OpenCL, without PyTorch.

MODULE:     yolocl
AUTHOR(S):  Yann Chemin
PURPOSE:    Call libyolocl (package libyolocl0) from Python through ctypes:
            open an OpenCL device, load a .yolocl model, predict on an image
            file (any GDAL raster, georeferencing kept) or a numpy array, and
            read the result as Python objects and numpy arrays, or write it
            as JSON, GeoJSON, CSV, labels, rasters or annotated images.

SPDX-License-Identifier: Unlicense

Example::

    import yolocl

    with yolocl.Context(profile="auto") as ctx:
        model = yolocl.Model(ctx, "yolo26n-seg.yolocl")
        res = model.predict("bus.jpg", conf=0.25)
        for obj in res.objects:
            print(obj["name"], obj["score"], obj["box"])
        print(res.to("geojson"))
"""

from __future__ import annotations

import ctypes
import os
from ctypes import byref, c_int, c_size_t, c_void_p

import numpy as np

from . import _lib
from ._lib import lib

__all__ = [
    "Context",
    "Error",
    "Model",
    "Result",
    "TASKS",
    "abi_version",
    "find_model",
    "list_devices",
    "version",
]

TASKS = ("detect", "segment", "pose", "obb", "classify", "semantic", "depth")
PROFILES = ("auto", "cpu", "igpu", "dgpu", "egpu")
_PIX = {1: 4, 3: 0, 4: 2}  # Channels -> yolocl_pixfmt (gray, RGB, RGBA).
_ERRLEN = 1024


class Error(RuntimeError):
    """A libyolocl call failed; the message is the library's."""


def version() -> str:
    """Version of the loaded libyolocl."""
    return lib.yolocl_version().decode()


def abi_version() -> int:
    """Binary interface version of the loaded libyolocl."""
    return lib.yolocl_abi_version()


if abi_version() != _lib.ABI_VERSION:
    raise ImportError(
        f"libyolocl ABI {abi_version()} does not match this module (ABI {_lib.ABI_VERSION}): "
        "install matching libyolocl0 and python3-yolocl packages"
    )


def _err() -> ctypes.Array:
    return ctypes.create_string_buffer(_ERRLEN)


def _fail(what: str, err: ctypes.Array) -> Error:
    return Error(f"{what}: {err.value.decode(errors='replace') or 'unknown error'}")


def _memstream(write) -> str:
    """Run write(FILE *) into an in-memory stream and return the text."""
    buf, size = c_void_p(), c_size_t()
    f = _lib.libc.open_memstream(byref(buf), byref(size))
    if not f:
        raise Error("open_memstream failed")
    try:
        rc = write(f)
    finally:
        _lib.libc.fclose(f)
    try:
        text = ctypes.string_at(buf, size.value).decode() if buf.value else ""
    finally:
        _lib.libc.free(buf)
    if rc != 0:
        raise Error(text.strip() or "write failed")
    return text


def list_devices() -> str:
    """The OpenCL platforms and devices, as `yolocl --list-devices` prints them."""
    return _memstream(lambda f: 0 if lib.yolocl_list_devices(f) >= 0 else -1)


def model_dirs() -> list[str]:
    """Folders searched for .yolocl models, in order (as the yolocl command)."""
    dirs = [d for d in os.environ.get("YOLOCL_MODEL_PATH", "").split(":") if d]
    dirs += [
        os.path.expanduser("~/.local/share/yolocl/models"),
        "/usr/share/yolocl/models",
    ]
    return dirs


def find_model(name: str) -> str | None:
    """Path of model `name` (a path, or a stem such as "yolo26l-obb"), or None."""
    if os.path.isfile(name):
        return name
    stem = name if name.endswith(".yolocl") else name + ".yolocl"
    for d in model_dirs():
        p = os.path.join(d, stem)
        if os.path.isfile(p):
            return p
    return None


class Context:
    """An OpenCL device and its command queue, shared by models.

    :param device: substring of the platform or device name, or "P:D";
        None uses $YOLOCL_DEVICE, else the first GPU, else the first device
    :param profile: "auto", "cpu", "igpu", "dgpu" or "egpu"
    :param verbose: 0 silent, 1 messages on stderr, 2 per-kernel timing
    """

    def __init__(
        self, device: str | None = None, profile: str = "auto", verbose: int = 0
    ):
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {', '.join(PROFILES)}")
        o = _lib.CtxOptions()
        lib.yolocl_ctx_options_default(byref(o))
        self._device = device.encode() if device else None
        o.device = self._device
        o.profile = PROFILES.index(profile)
        o.verbose = verbose
        err = _err()
        self._p = lib.yolocl_ctx_create(byref(o), err, _ERRLEN)
        if not self._p:
            raise _fail("cannot open the OpenCL device", err)

    @property
    def device_name(self) -> str:
        return lib.yolocl_ctx_device_name(self._p).decode()

    @property
    def platform_name(self) -> str:
        return lib.yolocl_ctx_platform_name(self._p).decode()

    @property
    def profile(self) -> str:
        """The profile in use (the detected one when "auto" was asked)."""
        return lib.yolocl_profile_name(lib.yolocl_ctx_profile(self._p)).decode()

    def close(self) -> None:
        """Release the device; models loaded on it must be closed first."""
        if getattr(self, "_p", None):
            lib.yolocl_ctx_destroy(self._p)
            self._p = None

    def __enter__(self) -> Context:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Model:
    """A .yolocl model loaded on a context.

    :param ctx: the Context to run on (kept alive by the model)
    :param path: model file, or a name found by find_model()
    """

    def __init__(self, ctx: Context, path: str):
        found = find_model(path)
        if found is None:
            raise Error(f"model not found: {path} (searched {', '.join(model_dirs())})")
        self.ctx = ctx
        self.path = found
        err = _err()
        self._p = lib.yolocl_model_load(ctx._p, found.encode(), err, _ERRLEN)
        if not self._p:
            raise _fail(f"cannot load {found}", err)

    @property
    def task(self) -> str:
        return TASKS[lib.yolocl_model_task(self._p)]

    @property
    def name(self) -> str:
        return lib.yolocl_model_name(self._p).decode()

    @property
    def classes(self) -> list[str]:
        n = lib.yolocl_model_num_classes(self._p)
        return [lib.yolocl_model_class_name(self._p, i).decode() for i in range(n)]

    @property
    def input_size(self) -> tuple[int, int]:
        """(width, height) of the network input."""
        w, h = c_int(), c_int()
        lib.yolocl_model_input_size(self._p, byref(w), byref(h))
        return w.value, h.value

    @property
    def has_end2end(self) -> bool:
        return bool(lib.yolocl_model_has_end2end(self._p))

    @property
    def flops(self) -> float:
        return lib.yolocl_model_flops(self._p)

    def predict(
        self,
        image,
        *,
        bands: tuple[int, int, int] | None = None,
        conf: float | None = None,
        iou: float | None = None,
        max_det: int | None = None,
        end2end: bool | None = None,
        agnostic: bool = False,
        classes=None,
        topk: int | None = None,
        masks: bool = True,
        retina: bool = False,
        simplify: float | None = None,
        tile: int = 0,
        overlap: float | None = None,
        semantic_polygons: bool = False,
    ) -> Result:
        """Run the model on an image file or a numpy array.

        :param image: path of any GDAL raster (georeferencing kept), or a
            uint8 array of shape (H, W), (H, W, 3) RGB or (H, W, 4) RGBA
        :param bands: 1-based raster bands used as R, G, B (files only)
        :param classes: class indices or names to keep
        :param tile: tile size in source pixels for large rasters (0: whole)
        :returns: a Result
        """
        img, geo = _lib.Image(), _lib.Geo()
        err = _err()
        if isinstance(image, (str, os.PathLike)):
            ro = _lib.ReadOptions()
            lib.yolocl_read_options_default(byref(ro))
            if bands:
                ro.bands[:] = list(bands)
            if lib.yolocl_image_read(
                os.fsencode(image), byref(ro), byref(img), byref(geo), err, _ERRLEN
            ):
                raise _fail(f"cannot read {image}", err)
            source = os.fspath(image)
        else:
            a = np.asarray(image)
            if a.dtype != np.uint8:
                raise TypeError("arrays must be uint8 (stretch other types first)")
            ch = 1 if a.ndim == 2 else a.shape[2] if a.ndim == 3 else 0
            if ch not in _PIX:
                raise ValueError("array shape must be (H, W), (H, W, 3) or (H, W, 4)")
            a = np.ascontiguousarray(a)
            if lib.yolocl_image_from_pixels(
                byref(img),
                a.ctypes.data,
                a.shape[1],
                a.shape[0],
                a.strides[0],
                _PIX[ch],
            ):
                raise Error("cannot use the array")
            source = None

        p = _lib.Params()
        lib.yolocl_params_default(byref(p))
        for key, val in (
            ("conf", conf),
            ("iou", iou),
            ("max_det", max_det),
            ("topk", topk),
            ("simplify", simplify),
            ("overlap", overlap),
        ):
            if val is not None:
                setattr(p, key, val)
        if end2end is not None:
            p.end2end = int(end2end)
        p.agnostic, p.masks, p.retina = int(agnostic), int(masks), int(retina)
        p.tile, p.semantic_polygons = tile, int(semantic_polygons)
        keep = None
        if classes is not None:
            names = self.classes
            idx = [names.index(c) if isinstance(c, str) else int(c) for c in classes]
            keep = (c_int * len(idx))(*idx)
            p.classes, p.nclasses = ctypes.cast(keep, ctypes.POINTER(c_int)), len(idx)

        r = lib.yolocl_predict(self._p, byref(img), byref(p), err, _ERRLEN)
        if not r:
            lib.yolocl_image_free(byref(img))
            lib.yolocl_geo_free(byref(geo))
            raise _fail("prediction failed", err)
        return Result(self, r, img, geo, source)

    def close(self) -> None:
        if getattr(self, "_p", None):
            lib.yolocl_model_free(self._p)
            self._p = None

    def __enter__(self) -> Model:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def _polygon(pp) -> list[list[list[tuple[float, float]]]] | None:
    """A yolocl_polygon as a list of polygons, each a list of rings."""
    if not pp:
        return None
    p = pp.contents
    out, ring, k = [], 0, 0
    for i in range(p.nparts):
        rings = []
        for _ in range(p.part_rings[i]):
            n = p.ring_len[ring]
            rings.append([(p.xy[2 * (k + j)], p.xy[2 * (k + j) + 1]) for j in range(n)])
            k += n
            ring += 1
        out.append(rings)
    return out


class Result:
    """A prediction: objects, classification, class map or depth.

    Attributes: task, width, height, objects (list of dicts with cls, name,
    score, box, and obb / keypoints / polygon / area_px by task), top
    (classification: list of (name, probability)), class_map and depth
    (numpy arrays, copied), class_pixels, timing (ms), tiles, end2end,
    geotransform, epsg and srs_wkt (None for plain images).
    """

    def __init__(self, model: Model, r, img, geo, source: str | None):
        self.model, self._r, self._img, self._geo, self.source = (
            model,
            r,
            img,
            geo,
            source,
        )
        c = r.contents
        names = model.classes
        self.task = TASKS[c.task]
        self.width, self.height = c.width, c.height
        self.objects = []
        for i in range(c.n):
            o = c.obj[i]
            d = {
                "cls": o.cls,
                "name": names[o.cls] if 0 <= o.cls < len(names) else str(o.cls),
                "score": o.score,
                "box": tuple(o.box),
            }
            if self.task == "obb":
                d["obb"] = tuple(o.obb)
            if o.nkpt and o.kpts:
                d["keypoints"] = [
                    (o.kpts[3 * k], o.kpts[3 * k + 1], o.kpts[3 * k + 2])
                    for k in range(o.nkpt)
                ]
            if o.poly:
                d["polygon"] = _polygon(o.poly)
                d["area_px"] = o.area_px
            self.objects.append(d)
        self.top = [(names[c.top_cls[i]], c.top_prob[i]) for i in range(c.ntop)]
        n = c.width * c.height
        self.class_map = (
            np.ctypeslib.as_array(c.class_map, (c.height, c.width)).copy()
            if c.class_map
            else None
        )
        self.class_pixels = (
            dict(
                zip(
                    names,
                    np.ctypeslib.as_array(c.class_pixels, (len(names),)).tolist(),
                    strict=True,
                )
            )
            if c.class_pixels
            else None
        )
        self.depth = (
            np.ctypeslib.as_array(c.depth, (c.height, c.width)).copy()
            if c.depth and n
            else None
        )
        if self.depth is not None:
            self.depth_stats = {
                "min": c.depth_min,
                "max": c.depth_max,
                "mean": c.depth_mean,
                "median": c.depth_median,
            }
        self.timing = {"pre": c.t_pre, "infer": c.t_infer, "post": c.t_post}
        self.tiles, self.end2end = c.tiles, bool(c.end2end)
        self.geotransform = tuple(geo.gt) if geo.has_gt else None
        self.epsg = geo.epsg or None
        self.srs_wkt = geo.srs_wkt.decode() if geo.srs_wkt else None

    def to(
        self,
        fmt: str = "json",
        *,
        wgs84: bool = True,
        pixel_coords: bool = False,
        precision: int | None = None,
    ) -> str:
        """The result as "text", "json", "geojson", "csv" or "yolo" text."""
        f = lib.yolocl_format_parse(fmt.encode())
        if f < 0:
            raise ValueError(f"unknown format {fmt}")
        o = _lib.WriteOptions()
        lib.yolocl_write_options_default(byref(o))
        o.source = self.source.encode() if self.source else None
        o.wgs84, o.pixel_coords = int(wgs84), int(pixel_coords)
        if precision is not None:
            o.precision = precision
        return _memstream(
            lambda fp: lib.yolocl_write(
                fp, f, self.model._p, self._r, byref(self._geo), byref(o)
            )
        )

    def write_raster(self, path: str) -> None:
        """Write the class map (Byte) or depth (Float32), georeferenced if the source was."""
        err = _err()
        if lib.yolocl_write_raster(
            os.fsencode(path), self.model._p, self._r, byref(self._geo), err, _ERRLEN
        ):
            raise _fail(f"cannot write {path}", err)

    def write_annotated(self, path: str) -> None:
        """Write the source image with the result drawn on it."""
        err = _err()
        if lib.yolocl_write_annotated(
            os.fsencode(path),
            self.model._p,
            self._r,
            byref(self._img),
            byref(self._geo),
            err,
            _ERRLEN,
        ):
            raise _fail(f"cannot write {path}", err)

    def close(self) -> None:
        if getattr(self, "_r", None):
            lib.yolocl_result_free(self._r)
            lib.yolocl_image_free(byref(self._img))
            lib.yolocl_geo_free(byref(self._geo))
            self._r = None

    def __del__(self) -> None:
        self.close()
