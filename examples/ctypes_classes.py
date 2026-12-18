#!/usr/bin/env python3
# SPDX-License-Identifier: Unlicense
"""Call libyolocl from Python through ctypes.

MODULE:     ctypes_classes.py
AUTHOR(S):  Yann Chemin
PURPOSE:    Open an OpenCL context, load a .yolocl model and list its class
            names, using only opaque handles and strings, so no C structure
            is declared. The Python package in ../python is the full
            binding; this shows the raw C interface underneath.
"""

import ctypes
import os
import sys

DEFAULT_MODEL = "~/.local/share/yolocl/models/yolo26n-sem.yolocl"


def load_library(name="libyolocl.so.0"):
    """Load libyolocl and declare the functions this example uses.

    :param name: Shared library name or path.
    :return: The loaded library.
    :rtype: ctypes.CDLL
    """
    lib = ctypes.CDLL(name)
    vp, cp = ctypes.c_void_p, ctypes.c_char_p
    lib.yolocl_version.restype = cp
    lib.yolocl_ctx_create.restype = vp
    lib.yolocl_ctx_create.argtypes = [vp, cp, ctypes.c_size_t]
    lib.yolocl_ctx_destroy.argtypes = [vp]
    lib.yolocl_ctx_device_name.restype = cp
    lib.yolocl_ctx_device_name.argtypes = [vp]
    lib.yolocl_model_load.restype = vp
    lib.yolocl_model_load.argtypes = [vp, cp, cp, ctypes.c_size_t]
    lib.yolocl_model_free.argtypes = [vp]
    lib.yolocl_model_num_classes.argtypes = [vp]
    lib.yolocl_model_class_name.restype = cp
    lib.yolocl_model_class_name.argtypes = [vp, ctypes.c_int]
    return lib


def main(argv):
    """Load the model named on the command line and print its classes.

    :param argv: Command-line arguments; argv[1] is an optional model path.
    :return: Exit status.
    :rtype: int
    """
    path = os.path.expanduser(argv[1] if len(argv) > 1 else DEFAULT_MODEL)
    lib = load_library()
    err = ctypes.create_string_buffer(512)
    # NULL options: first GPU, profile auto ($YOLOCL_DEVICE is honoured).
    ctx = lib.yolocl_ctx_create(None, err, len(err))
    if not ctx:
        sys.stderr.write(f"yolocl: {err.value.decode()}\n")
        return 1
    try:
        model = lib.yolocl_model_load(ctx, path.encode(), err, len(err))
        if not model:
            sys.stderr.write(f"yolocl: {err.value.decode()}\n")
            return 1
        try:
            n = lib.yolocl_model_num_classes(model)
            print(
                f"yolocl {lib.yolocl_version().decode()} on "
                f"{lib.yolocl_ctx_device_name(ctx).decode()}: "
                f"{os.path.basename(path)}, {n} classes"
            )
            for i in range(n):
                print(f"{i:4d} {lib.yolocl_model_class_name(model, i).decode()}")
        finally:
            lib.yolocl_model_free(model)
    finally:
        lib.yolocl_ctx_destroy(ctx)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
