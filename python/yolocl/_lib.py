"""ctypes declarations of libyolocl (include/yolocl.h).

MODULE:     yolocl._lib
AUTHOR(S):  Yann Chemin
PURPOSE:    Load libyolocl.so.0 and declare the structures and functions of
            its public header, so that the Python module calls the library
            directly. The structures must match include/yolocl.h field for
            field; ABI_VERSION must match YOLOCL_ABI_VERSION.

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from ctypes import (
    POINTER,
    c_char_p,
    c_double,
    c_float,
    c_int,
    c_int64,
    c_size_t,
    c_uint8,
    c_void_p,
)

# The binary interface these declarations were written for.
ABI_VERSION = 0


class CtxOptions(ctypes.Structure):
    _fields_ = [("device", c_char_p), ("profile", c_int), ("verbose", c_int)]


class Image(ctypes.Structure):
    _fields_ = [
        ("width", c_int),
        ("height", c_int),
        ("stride", c_int),
        ("data", POINTER(c_uint8)),
        ("owned", c_int),
    ]


class Geo(ctypes.Structure):
    _fields_ = [
        ("has_gt", c_int),
        ("gt", c_double * 6),
        ("srs_wkt", c_char_p),
        ("epsg", c_int),
    ]


class ReadOptions(ctypes.Structure):
    _fields_ = [
        ("bands", c_int * 3),
        ("pct_low", c_double),
        ("pct_high", c_double),
        ("force_stretch", c_int),
    ]


class Params(ctypes.Structure):
    _fields_ = [
        ("conf", c_float),
        ("iou", c_float),
        ("max_det", c_int),
        ("end2end", c_int),
        ("agnostic", c_int),
        ("classes", POINTER(c_int)),
        ("nclasses", c_int),
        ("topk", c_int),
        ("masks", c_int),
        ("retina", c_int),
        ("simplify", c_float),
        ("tile", c_int),
        ("overlap", c_float),
        ("semantic_polygons", c_int),
    ]


class Polygon(ctypes.Structure):
    _fields_ = [
        ("nparts", c_int),
        ("part_rings", POINTER(c_int)),
        ("nrings", c_int),
        ("ring_len", POINTER(c_int)),
        ("xy", POINTER(c_float)),
    ]


class Object(ctypes.Structure):
    _fields_ = [
        ("cls", c_int),
        ("score", c_float),
        ("box", c_float * 4),
        ("obb", c_float * 5),
        ("kpts", POINTER(c_float)),
        ("nkpt", c_int),
        ("poly", POINTER(Polygon)),
        ("area_px", c_float),
    ]


class Result(ctypes.Structure):
    _fields_ = [
        ("task", c_int),
        ("width", c_int),
        ("height", c_int),
        ("n", c_int),
        ("obj", POINTER(Object)),
        ("ntop", c_int),
        ("top_cls", POINTER(c_int)),
        ("top_prob", POINTER(c_float)),
        ("class_map", POINTER(c_uint8)),
        ("class_pixels", POINTER(c_int64)),
        ("depth", POINTER(c_float)),
        ("depth_min", c_float),
        ("depth_max", c_float),
        ("depth_mean", c_float),
        ("depth_median", c_float),
        ("t_pre", c_double),
        ("t_infer", c_double),
        ("t_post", c_double),
        ("tiles", c_int),
        ("end2end", c_int),
    ]


class WriteOptions(ctypes.Structure):
    _fields_ = [
        ("source", c_char_p),
        ("wgs84", c_int),
        ("pixel_coords", c_int),
        ("raster_out", c_char_p),
        ("precision", c_int),
    ]


def _load() -> ctypes.CDLL:
    name = (
        os.environ.get("YOLOCL_LIBRARY")
        or ctypes.util.find_library("yolocl")
        or "libyolocl.so.0"
    )
    try:
        return ctypes.CDLL(name)
    except OSError as exc:
        raise ImportError(
            f"cannot load libyolocl ({name}): install the libyolocl0 package, or set YOLOCL_LIBRARY"
        ) from exc


lib = _load()
libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")

_ERR = (c_char_p, c_size_t)
_SIGNATURES = {
    "yolocl_version": (c_char_p, ()),
    "yolocl_abi_version": (c_int, ()),
    "yolocl_ctx_options_default": (None, (POINTER(CtxOptions),)),
    "yolocl_ctx_create": (c_void_p, (POINTER(CtxOptions), *_ERR)),
    "yolocl_ctx_destroy": (None, (c_void_p,)),
    "yolocl_ctx_device_name": (c_char_p, (c_void_p,)),
    "yolocl_ctx_platform_name": (c_char_p, (c_void_p,)),
    "yolocl_ctx_profile": (c_int, (c_void_p,)),
    "yolocl_profile_name": (c_char_p, (c_int,)),
    "yolocl_profile_parse": (c_int, (c_char_p,)),
    "yolocl_list_devices": (c_int, (c_void_p,)),
    "yolocl_model_load": (c_void_p, (c_void_p, c_char_p, *_ERR)),
    "yolocl_model_free": (None, (c_void_p,)),
    "yolocl_model_task": (c_int, (c_void_p,)),
    "yolocl_task_name": (c_char_p, (c_int,)),
    "yolocl_model_name": (c_char_p, (c_void_p,)),
    "yolocl_model_num_classes": (c_int, (c_void_p,)),
    "yolocl_model_class_name": (c_char_p, (c_void_p, c_int)),
    "yolocl_model_input_size": (None, (c_void_p, POINTER(c_int), POINTER(c_int))),
    "yolocl_model_kpt_shape": (None, (c_void_p, POINTER(c_int), POINTER(c_int))),
    "yolocl_model_has_end2end": (c_int, (c_void_p,)),
    "yolocl_model_flops": (c_double, (c_void_p,)),
    "yolocl_read_options_default": (None, (POINTER(ReadOptions),)),
    "yolocl_image_read": (
        c_int,
        (c_char_p, POINTER(ReadOptions), POINTER(Image), POINTER(Geo), *_ERR),
    ),
    "yolocl_image_from_pixels": (
        c_int,
        (POINTER(Image), c_void_p, c_int, c_int, c_int, c_int),
    ),
    "yolocl_image_free": (None, (POINTER(Image),)),
    "yolocl_geo_free": (None, (POINTER(Geo),)),
    "yolocl_params_default": (None, (POINTER(Params),)),
    "yolocl_predict": (
        POINTER(Result),
        (c_void_p, POINTER(Image), POINTER(Params), *_ERR),
    ),
    "yolocl_result_free": (None, (POINTER(Result),)),
    "yolocl_format_parse": (c_int, (c_char_p,)),
    "yolocl_write_options_default": (None, (POINTER(WriteOptions),)),
    "yolocl_write": (
        c_int,
        (
            c_void_p,
            c_int,
            c_void_p,
            POINTER(Result),
            POINTER(Geo),
            POINTER(WriteOptions),
        ),
    ),
    "yolocl_write_raster": (
        c_int,
        (c_char_p, c_void_p, POINTER(Result), POINTER(Geo), *_ERR),
    ),
    "yolocl_write_annotated": (
        c_int,
        (c_char_p, c_void_p, POINTER(Result), POINTER(Image), POINTER(Geo), *_ERR),
    ),
}
for _name, (_res, _args) in _SIGNATURES.items():
    _f = getattr(lib, _name)
    _f.restype = _res
    _f.argtypes = list(_args)

libc.open_memstream.restype = c_void_p
libc.open_memstream.argtypes = [POINTER(c_void_p), POINTER(c_size_t)]
libc.fclose.argtypes = [c_void_p]
libc.free.argtypes = [c_void_p]
libc.fflush.argtypes = [c_void_p]
