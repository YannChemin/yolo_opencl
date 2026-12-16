#!/usr/bin/python3 -s
"""Convert an Ultralytics YOLO checkpoint (.pt) into a yolocl model file.

MODULE:     yolocl-export
AUTHOR(S):  Yann Chemin
PURPOSE:    Trace an Ultralytics YOLO model (detect, segment, pose, obb,
            classify, semantic, depth) with torch.export, fold BatchNorm into
            the convolutions, lower the graph to the small set of operations
            run by libyolocl's OpenCL engine, plan its memory statically, and
            write everything (graph, metadata, weights) into one .yolocl file.

SPDX-License-Identifier: Unlicense

The output file is plain data: a JSON header describing the operation list
and the model metadata, followed by the float32 weights. The C library needs
neither Python nor PyTorch to run it.

Design of the lowering:

- Every value is a strided view (storage, offset, shape, strides, scale) of a
  storage. View operations (view, split, transpose, clone, scalar multiply)
  emit no kernel; a kernel that needs a dense input gets a materialising copy.
- Peephole fusion: SiLU and a residual add are folded into the epilogue of the
  producing convolution, a scalar multiply into the next matrix product.
- Concatenations along the channel axis are free when possible: the producer
  of each part writes straight into its slot of the concatenated tensor.
- Storages are packed into one arena by lifetime (greedy best fit), so the
  engine allocates two device buffers in total: arena and weights.
- --check replays the lowered program in PyTorch on a flat arena, which tests
  the lowering, the stride logic, the placement and the memory plan against the
  original model before any OpenCL is involved.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

MAGIC = b"YOLOCL\x00\x01"
FORMAT_VERSION = 2  # 2: convolution weights stored [K, kh, kw, cg].
ALIGN = 64  # Arena and weight offsets are aligned to 64 elements (256 bytes).

ACT_NONE, ACT_SILU = 0, 1
UN_AFFINE, UN_SILU, UN_SIGMOID, UN_EXP = 0, 1, 2, 3
BIN_ADD, BIN_MUL = 0, 1


def fail(msg: str) -> None:
    """Print an error message and exit with a non-zero status."""
    sys.exit(f"yolocl-export: error: {msg}")


def import_ultralytics(path: str | None):
    """Import ultralytics, from a source tree when one is given or found."""
    candidates = [
        path,
        os.environ.get("ULTRALYTICS_PATH"),
        str(Path.home() / "dev" / "ultralytics"),
    ]
    try:
        import ultralytics

        return
    except ImportError:
        pass
    for c in candidates:
        if c and (Path(c) / "ultralytics" / "__init__.py").exists():
            sys.path.insert(0, c)
            import ultralytics  # noqa: F401

            return
    fail("cannot import ultralytics; install it or pass --ultralytics <source tree>")


# ---------------------------------------------------------------------------
# Model preparation.


def load_model(pt_path: str):
    """Load a checkpoint, fold BatchNorm, and keep both detection branches."""
    from ultralytics.nn.modules import Conv, DWConv
    from ultralytics.nn.modules.conv import Conv2, ConvTranspose, RepConv
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils.torch_utils import fuse_conv_and_bn, fuse_deconv_and_bn

    model, _ = load_checkpoint(pt_path, device="cpu")
    model = model.float().eval()
    # Same folding as BaseModel.fuse(), without Detect.fuse(), which drops the
    # branch that is not selected; the engine keeps both and picks at run time.
    for m in model.modules():
        if isinstance(m, (Conv, Conv2, DWConv)) and hasattr(m, "bn"):
            if isinstance(m, Conv2):
                m.fuse_convs()
            m.conv = fuse_conv_and_bn(m.conv, m.bn)
            delattr(m, "bn")
            m.forward = m.forward_fuse
        if isinstance(m, ConvTranspose) and hasattr(m, "bn"):
            m.conv_transpose = fuse_deconv_and_bn(m.conv_transpose, m.bn)
            delattr(m, "bn")
            m.forward = m.forward_fuse
        if isinstance(m, RepConv):
            m.fuse_convs()
            m.forward = m.forward_fuse
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def make_wrapper(model):
    """Return a module that outputs the raw head tensors as a dict.

    Detection heads output, per branch ("o2m" one-to-many, "o2o" one-to-one),
    their box distances, class logits and task extras, without decoding: the
    decoding (anchors, DFL, sigmoid, top-k, NMS) runs in C on the host.
    """
    import torch
    from torch import nn
    from ultralytics.nn.modules.head import (
        Classify,
        Depth,
        Detect,
        Pose,
        Segment,
        SemanticSegment,
    )

    class Raw(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.feat_shapes = None
            self.record = True

        def forward(self, x):
            y = []
            layers = self.m.model
            for layer in list(layers)[:-1]:
                if layer.f != -1:
                    x = (
                        y[layer.f]
                        if isinstance(layer.f, int)
                        else [x if j == -1 else y[j] for j in layer.f]
                    )
                x = layer(x)
                y.append(x if layer.i in self.m.save else None)
            h = layers[-1]
            f = h.f
            feats = (
                x
                if f == -1
                else y[f]
                if isinstance(f, int)
                else [x if j == -1 else y[j] for j in f]
            )
            if isinstance(feats, list) and self.record:
                self.feat_shapes = [tuple(t.shape) for t in feats]
            out = {}
            if isinstance(h, Detect):
                branches = {"o2m": h.one2many}
                if getattr(h, "one2one_cv2", None) is not None:
                    branches["o2o"] = h.one2one
                for name, b in branches.items():
                    b = dict(b)
                    if isinstance(h, Pose) and "kpts_sigma_head" in b:
                        b["kpts_sigma_head"] = None  # Training-only.
                    d = h.forward_head(feats, **b)
                    for k, v in d.items():
                        if k != "feats":
                            out[f"{name}.{k}"] = v
                if isinstance(h, Segment):
                    if type(h.proto).__name__ == "Proto26":
                        out["proto"] = h.proto(feats)
                    else:
                        out["proto"] = h.proto(feats[0])
            elif isinstance(h, Classify):
                xx = torch.cat(feats, 1) if isinstance(feats, list) else feats
                out["logits"] = h.linear(h.pool(h.conv(xx)).flatten(1))
            elif isinstance(h, Depth):
                out["depth"] = h(feats)
            elif isinstance(h, SemanticSegment):
                out["logits"] = h.classifier(feats[0])
            else:
                fail(f"unsupported head {type(h).__name__}")
            return out

    return Raw(model).eval()


def model_metadata(model, wrapper, imgsz, pt_path):
    """Collect what the C side needs to pre- and post-process."""
    import ultralytics
    from ultralytics.nn.modules.head import (
        OBB,
        Classify,
        Depth,
        Detect,
        Pose,
        Segment,
        SemanticSegment,
    )

    h = model.model[-1]
    if isinstance(h, Segment):
        task = "segment"
    elif isinstance(h, Pose):
        task = "pose"
    elif isinstance(h, OBB):
        task = "obb"
    elif isinstance(h, Detect):
        task = "detect"
    elif isinstance(h, Classify):
        task = "classify"
    elif isinstance(h, Depth):
        task = "depth"
    elif isinstance(h, SemanticSegment):
        task = "semantic"
    else:
        fail(f"unsupported head {type(h).__name__}")
    names = model.names
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    # ImageNet synset codes ('n01440764') get readable names, as Ultralytics'
    # check_class_names does.
    if names and isinstance(names[0], str) and names[0].startswith("n0"):
        from ultralytics.cfg import ROOT
        from ultralytics.utils import YAML

        readable = YAML.load(ROOT / "cfg/datasets/ImageNet.yaml")["map"]
        names = [readable.get(n, n) for n in names]
    meta = {
        "name": Path(pt_path).stem,
        "source": Path(pt_path).name,
        "ultralytics": ultralytics.__version__,
        "task": task,
        "head": type(h).__name__,
        "imgsz": list(imgsz),
        "names": list(names),
        "nc": len(names),
        "train_imgsz": model.args.get("imgsz")
        if isinstance(getattr(model, "args", None), dict)
        else None,
        "stride": int(max(model.stride.tolist())) if hasattr(model, "stride") else 32,
    }
    if task == "classify":
        meta["preprocess"] = "center_crop"
    elif task == "depth":
        meta["preprocess"] = "stretch"
    else:
        meta["preprocess"] = "letterbox"
    if isinstance(h, Detect):
        meta["reg_max"] = int(h.reg_max)
        meta["levels"] = [
            [int(s[2]), int(s[3]), int(st)]
            for s, st in zip(wrapper.feat_shapes, h.stride.tolist())
        ]
        meta["branches"] = ["o2m"] + (
            ["o2o"] if getattr(h, "one2one_cv2", None) is not None else []
        )
        meta["default_branch"] = (
            "o2m"  # Ultralytics' default (nms=None): one-to-many head and NMS.
        )
        meta["end2end_yaml"] = bool(model.yaml.get("end2end", False))
        meta["angle_sigmoid"] = (
            type(h).__name__ == "OBB"
        )  # OBB applies it in-graph, OBB26 not.
    if isinstance(h, Segment):
        meta["nm"] = int(h.nm)
    if isinstance(h, Pose):
        meta["kpt_shape"] = [int(v) for v in h.kpt_shape]
        kn = getattr(model, "kpt_names", None) or (
            model.yaml.get("kpt_names") if hasattr(model, "yaml") else None
        )
        if kn:
            meta["kpt_names"] = (
                kn if isinstance(kn, list) else [kn[k] for k in sorted(kn)]
            )
    if task == "semantic":
        meta["out_stride"] = (
            int(imgsz[0] // wrapper.feat_shapes[0][2]) if wrapper.feat_shapes else 8
        )
    if task == "depth":
        meta["out_stride"] = 4
        meta["depth_unit"] = "m"
    return meta


# ---------------------------------------------------------------------------
# Lowering.


def contig_strides(shape):
    """Return the row-major strides of a shape."""
    st, acc = [], 1
    for s in reversed(shape):
        st.append(acc)
        acc *= s
    return tuple(reversed(st))


def numel(shape):
    """Return the number of elements of a shape."""
    n = 1
    for s in shape:
        n *= s
    return n


class Storage:
    """A buffer in the arena (activations), the input, or the weight blob."""

    def __init__(self, sid, n, kind):
        self.sid, self.n, self.kind = sid, n, kind
        self.parent, self.poff = None, 0  # Placement inside another storage.
        self.offset = None  # Arena or weight offset, once planned.
        self.output = False


class Value:
    """A strided view of a storage, with a pending scalar factor."""

    def __init__(self, st, off, shape, strides=None, scale=1.0):
        self.st, self.off, self.shape = st, off, tuple(int(s) for s in shape)
        self.strides = (
            tuple(strides) if strides is not None else contig_strides(self.shape)
        )
        self.scale = scale

    def contiguous(self):
        """True when the view is dense row-major (offset allowed) and unscaled."""
        if self.scale != 1.0:
            return False
        exp = contig_strides(self.shape)
        return all(s == 1 or a == b for s, a, b in zip(self.shape, self.strides, exp))


class Ref:
    """A reference to element offset `off` of storage `st`, resolved at write time."""

    def __init__(self, st, off):
        self.st, self.off = st, off


def pad4(shape, strides):
    """Left-pad a shape and its strides to rank 4, merging leading axes if needed."""
    shape, strides = list(shape), list(strides)
    while len(shape) > 4:
        if shape[0] == 1:
            shape.pop(0)
            strides.pop(0)
        elif strides[0] == strides[1] * shape[1]:
            shape[1] *= shape[0]
            shape.pop(0)
            strides.pop(0)
        else:
            fail(f"cannot reduce shape {shape} with strides {strides} to rank 4")
    while len(shape) < 4:
        shape.insert(0, 1)
        strides.insert(0, 0)
    return shape, strides


class Lowering:
    """Walk a torch.export graph and emit the yolocl operation list."""

    def __init__(self, ep):
        self.ep = ep
        self.storages = []
        self.ops = []
        self.weights = []  # (storage, tensor)
        self.wcache = {}
        self.env = {}  # fx node -> Value | tuple | python scalar
        self.producer = {}  # fx node -> op index of the kernel that wrote it
        self.node_ops = {}  # fx node -> op indices emitted for it
        self.cur = None
        self.input = None
        self.outputs = {}

    # Storage and op helpers.

    def new_storage(self, n, kind="act"):
        st = Storage(len(self.storages), n, kind)
        self.storages.append(st)
        return st

    def new_value(self, shape):
        return Value(self.new_storage(numel(shape)), 0, shape)

    def emit(self, op, reads, writes):
        op["_reads"] = [v.st for v in reads]
        op["_writes"] = [v.st for v in writes]
        self.ops.append(op)
        idx = len(self.ops) - 1
        self.node_ops.setdefault(self.cur, []).append(idx)
        return idx

    def weight(self, t, key):
        if key in self.wcache:
            return self.wcache[key]
        t = t.detach().float().contiguous()
        st = self.new_storage(t.numel(), "weight")
        self.weights.append((st, t))
        v = Value(st, 0, tuple(t.shape))
        self.wcache[key] = v
        return v

    def dense(self, v):
        """Return v itself when dense, otherwise a materialised copy."""
        if v.contiguous():
            return v
        out = self.new_value(v.shape)
        self.copy(v, out)
        return out

    def copy(self, src, dst):
        """Copy a strided view into a strided destination of the same shape."""
        shp, ss = pad4(src.shape, src.strides)
        _, ds = pad4(dst.shape, dst.strides)
        self.emit(
            {
                "t": "copy",
                "x": Ref(src.st, src.off),
                "shape": shp,
                "xs": ss,
                "y": Ref(dst.st, dst.off),
                "ys": ds,
                "a": float(src.scale),
            },
            [src],
            [dst],
        )

    # Graph walk.

    def arg(self, a):
        import torch.fx

        if isinstance(a, torch.fx.Node):
            return self.env[a]
        if isinstance(a, (list, tuple)):
            return type(a)(self.arg(x) for x in a)
        return a

    def run(self, out_order):
        import torch

        sig = self.ep.graph_signature
        params = dict(sig.inputs_to_parameters)
        buffers = dict(sig.inputs_to_buffers)
        consts = dict(getattr(sig, "inputs_to_lifted_tensor_constants", {}) or {})
        sd = self.ep.state_dict
        cn = getattr(self.ep, "constants", {}) or {}
        g = self.ep.graph
        for node in g.nodes:
            self.cur = node
            if node.op == "placeholder":
                name = node.name
                if name in params:
                    self.env[node] = ("param", params[name], sd[params[name]])
                elif name in buffers:
                    key = buffers[name]
                    self.env[node] = ("param", key, sd[key] if key in sd else cn[key])
                elif name in consts:
                    self.env[node] = ("param", consts[name], cn[consts[name]])
                else:
                    if self.input is not None:
                        fail("more than one user input")
                    shape = tuple(node.meta["val"].shape)
                    st = self.new_storage(numel(shape), "input")
                    self.input = Value(st, 0, shape)
                    self.env[node] = self.input
            elif node.op == "call_function":
                self.env[node] = self.call(node)
                val = node.meta.get("val")
                res = self.env[node]
                if (
                    isinstance(res, Value)
                    and val is not None
                    and isinstance(val, torch.Tensor)
                ) and tuple(val.shape) != res.shape:
                    fail(f"{node.name}: shape {res.shape} != traced {tuple(val.shape)}")
            elif node.op == "output":
                outs = node.args[0]
                # torch.export flattens the dict in insertion order.
                if len(outs) != len(out_order):
                    fail("output count mismatch")
                for name, o in zip(out_order, outs):
                    v = self.env[o]
                    if v.contiguous() and v.st.kind == "act" and not v.st.output:
                        v.st.output = True
                        self.outputs[name] = v
                    else:
                        d = self.new_value(v.shape)
                        self.copy(v, d)
                        d.st.output = True
                        self.outputs[name] = d
            else:
                fail(f"unsupported node kind {node.op}")

    def is_param(self, v):
        return isinstance(v, tuple) and len(v) == 3 and v[0] == "param"

    def scalar_of(self, v):
        """Return a python float for a scalar argument or 1-element constant."""
        if isinstance(v, (int, float)):
            return float(v)
        if self.is_param(v) and v[2].numel() == 1:
            return float(v[2].reshape(-1)[0])
        return None

    def single_user_conv(self, node):
        """Return the conv op index that produced node if node has no other user."""
        if node not in self.producer or len(node.users) != 1:
            return None
        op = self.ops[self.producer[node]]
        return self.producer[node] if op["t"] == "conv" else None

    def call(self, node):
        t = str(node.target)
        a = [self.arg(x) for x in node.args]
        kw = {k: self.arg(v) for k, v in node.kwargs.items()}
        name = (
            "getitem" if t == "<built-in function getitem>" else t.replace("aten.", "")
        )

        if name in ("conv2d.default", "convolution.default"):
            return self.conv(node, a)
        if name == "conv_transpose2d.input":
            return self.convt(node, a)
        if name == "linear.default":
            x, w = a[0], a[1]
            b = a[2] if len(a) > 2 else None
            x = self.dense(x)
            if len(x.shape) != 2 or x.shape[0] != 1:
                fail(f"linear on shape {x.shape}")
            xv = Value(x.st, x.off, (1, x.shape[1], 1, 1))
            w4 = w[2].reshape(w[2].shape[0], w[2].shape[1], 1, 1)
            yv = self.conv_op(
                node, xv, ("param", w[1] + "#lin", w4), b, (1, 1), (0, 0), (1, 1), 1
            )
            return Value(yv.st, yv.off, (1, w[2].shape[0]))
        if name == "silu.default":
            x = a[0]
            ci = self.single_user_conv(node.args[0])
            if (
                ci is not None
                and self.ops[ci]["act"] == ACT_NONE
                and self.ops[ci]["r"] is None
            ):
                self.ops[ci]["act"] = ACT_SILU
                self.producer[node] = ci
                return x
            return self.unary(x, UN_SILU)
        if name == "sigmoid.default":
            return self.unary(a[0], UN_SIGMOID)
        if name == "exp.default":
            return self.unary(a[0], UN_EXP)
        if name == "clamp.default":
            lo = a[1] if len(a) > 1 else kw.get("min")
            hi = a[2] if len(a) > 2 else kw.get("max")
            return self.unary(a[0], UN_AFFINE, lo=lo, hi=hi)
        if name in ("add.Tensor", "mul.Tensor", "sub.Tensor"):
            return self.binary(node, name.split(".")[0], a, kw)
        if name in ("cat.default", "concat.default"):
            return self.cat(a[0], a[1] if len(a) > 1 else kw.get("dim", 0))
        if name in ("split.Tensor", "split_with_sizes.default"):
            x = a[0]
            dim = a[2] if len(a) > 2 else kw.get("dim", 0)
            dim %= len(x.shape)
            sizes = a[1]
            if isinstance(sizes, int):
                n = x.shape[dim]
                sizes = [min(sizes, n - i) for i in range(0, n, sizes)]
            outs, o = [], 0
            for s in sizes:
                shp = list(x.shape)
                shp[dim] = s
                outs.append(
                    Value(x.st, x.off + o * x.strides[dim], shp, x.strides, x.scale)
                )
                o += s
            return tuple(outs)
        if name == "getitem":
            return a[0][a[1]]
        if name in (
            "view.default",
            "_unsafe_view.default",
            "reshape.default",
            "flatten.using_ints",
        ):
            x = a[0]
            if name == "flatten.using_ints":
                s0 = a[1] if len(a) > 1 else 0
                s1 = a[2] if len(a) > 2 else -1
                s0 %= len(x.shape)
                s1 %= len(x.shape)
                shape = (
                    list(x.shape[:s0])
                    + [numel(x.shape[s0 : s1 + 1])]
                    + list(x.shape[s1 + 1 :])
                )
            else:
                shape = list(a[1])
            if -1 in shape:
                i = shape.index(-1)
                shape[i] = numel(x.shape) // -numel(shape)
            if not (x.scale == 1.0 and x.contiguous()):
                sc = x.scale
                x = Value(x.st, x.off, x.shape, x.strides)
                x = self.dense(x)
                return (
                    Value(x.st, x.off, shape, None, sc)
                    if sc != 1.0
                    else Value(x.st, x.off, shape)
                )
            return Value(x.st, x.off, shape)
        if name in (
            "clone.default",
            "contiguous.default",
            "alias.default",
            "detach.default",
            "dropout.default",
        ):
            x = a[0]
            return x if x.contiguous() else self.dense(x)
        if name == "transpose.int":
            x = a[0]
            d0, d1 = a[1] % len(x.shape), a[2] % len(x.shape)
            shp, st = list(x.shape), list(x.strides)
            shp[d0], shp[d1] = shp[d1], shp[d0]
            st[d0], st[d1] = st[d1], st[d0]
            return Value(x.st, x.off, shp, st, x.scale)
        if name == "permute.default":
            x, perm = a[0], a[1]
            return Value(
                x.st,
                x.off,
                [x.shape[p] for p in perm],
                [x.strides[p] for p in perm],
                x.scale,
            )
        if name in ("matmul.default", "bmm.default"):
            return self.matmul(a[0], a[1])
        if name == "softmax.int" or name == "_softmax.default":
            x, dim = a[0], a[1] % len(a[0].shape)
            if dim != len(x.shape) - 1:
                fail("softmax only along the last axis")
            x = self.dense(x)
            y = self.new_value(x.shape)
            L = x.shape[-1]
            self.emit(
                {
                    "t": "softmax",
                    "x": Ref(x.st, x.off),
                    "y": Ref(y.st, 0),
                    "rows": numel(x.shape) // L,
                    "L": L,
                },
                [x],
                [y],
            )
            return y
        if name == "max_pool2d.default":
            x = self.dense(a[0])
            k = a[1]
            k = [k, k] if isinstance(k, int) else list(k) * (2 // len(k))
            s = a[2] if len(a) > 2 and a[2] else k
            s = [s, s] if isinstance(s, int) else list(s) * (2 // len(s))
            p = a[3] if len(a) > 3 else 0
            p = [p, p] if isinstance(p, int) else list(p) * (2 // len(p))
            dil = a[4] if len(a) > 4 else 1
            if (dil if isinstance(dil, int) else max(dil)) != 1 or (
                len(a) > 5 and a[5]
            ):
                fail("max_pool2d with dilation or ceil_mode")
            shape = tuple(node.meta["val"].shape)
            y = self.new_value(shape)
            self.emit(
                {
                    "t": "maxpool",
                    "x": Ref(x.st, x.off),
                    "C": x.shape[1],
                    "H": x.shape[2],
                    "W": x.shape[3],
                    "y": Ref(y.st, 0),
                    "Ho": shape[2],
                    "Wo": shape[3],
                    "k": k,
                    "s": s,
                    "p": p,
                },
                [x],
                [y],
            )
            return y
        if name == "upsample_nearest2d.vec":
            x = self.dense(a[0])
            shape = tuple(node.meta["val"].shape)
            y = self.new_value(shape)
            self.emit(
                {
                    "t": "upnear",
                    "x": Ref(x.st, x.off),
                    "C": x.shape[1],
                    "H": x.shape[2],
                    "W": x.shape[3],
                    "y": Ref(y.st, 0),
                    "Ho": shape[2],
                    "Wo": shape[3],
                },
                [x],
                [y],
            )
            return y
        if name == "upsample_bilinear2d.vec":
            x = self.dense(a[0])
            ac = bool(a[2]) if len(a) > 2 else bool(kw.get("align_corners", False))
            shape = tuple(node.meta["val"].shape)
            y = self.new_value(shape)
            self.emit(
                {
                    "t": "bilinear",
                    "x": Ref(x.st, x.off),
                    "C": x.shape[1],
                    "H": x.shape[2],
                    "W": x.shape[3],
                    "y": Ref(y.st, 0),
                    "Ho": shape[2],
                    "Wo": shape[3],
                    "ac": int(ac),
                },
                [x],
                [y],
            )
            return y
        if name == "adaptive_avg_pool2d.default":
            x = self.dense(a[0])
            if list(a[1]) != [1, 1]:
                fail("adaptive_avg_pool2d only to 1x1")
            y = self.new_value((1, x.shape[1], 1, 1))
            self.emit(
                {
                    "t": "gap",
                    "x": Ref(x.st, x.off),
                    "C": x.shape[1],
                    "HW": x.shape[2] * x.shape[3],
                    "y": Ref(y.st, 0),
                },
                [x],
                [y],
            )
            return y
        fail(f"unsupported operation {t} in node {node.name}")

    def conv(self, node, a):
        x, w = a[0], a[1]
        b = a[2] if len(a) > 2 else None
        s = a[3] if len(a) > 3 else [1, 1]
        p = a[4] if len(a) > 4 else [0, 0]
        d = a[5] if len(a) > 5 else [1, 1]
        if str(node.target) == "aten.convolution.default":
            if a[6]:
                fail("transposed convolution through aten.convolution")
            g = a[8]
        else:
            g = a[6] if len(a) > 6 else 1

        def two(v):
            return [v, v] if isinstance(v, int) else list(v) * (2 // len(v))

        if isinstance(p, str):
            fail("string padding")
        return self.conv_op(node, x, w, b, two(s), two(p), two(d), g)

    def conv_op(self, node, x, w, b, s, p, d, g):
        x = self.dense(x)
        if not self.is_param(w):
            fail("convolution with a computed weight")
        W = w[2]
        K, cg, kh, kw = W.shape
        C, H, Wd = x.shape[1], x.shape[2], x.shape[3]
        if cg * g != C:
            fail(f"conv channel mismatch {C} vs {cg}x{g}")
        Ho = (H + 2 * p[0] - d[0] * (kh - 1) - 1) // s[0] + 1
        Wo = (Wd + 2 * p[1] - d[1] * (kw - 1) - 1) // s[1] + 1
        # Spatial-major weight layout [K, kh, kw, cg]: a K-tile of the implicit
        # GEMM then shares one (ky, kx) whenever cg is a multiple of the tile.
        wv = self.weight(W.permute(0, 2, 3, 1), w[1] + "#khwc")
        bv = self.weight(b[2], b[1]) if b is not None and self.is_param(b) else None
        y = self.new_value((1, K, Ho, Wo))
        op = {
            "t": "conv",
            "x": Ref(x.st, x.off),
            "C": C,
            "H": H,
            "W": Wd,
            "w": Ref(wv.st, 0),
            "b": Ref(bv.st, 0) if bv else None,
            "y": Ref(y.st, 0),
            "K": K,
            "Ho": Ho,
            "Wo": Wo,
            "k": [kh, kw],
            "s": s,
            "p": p,
            "d": d,
            "g": g,
            "act": ACT_NONE,
            "r": None,
        }
        idx = self.emit(op, [x, wv] + ([bv] if bv else []), [y])
        self.producer[node] = idx
        return y

    def convt(self, node, a):
        x = self.dense(a[0])
        w, b = a[1], a[2] if len(a) > 2 else None
        s = a[3] if len(a) > 3 else [1, 1]
        p = a[4] if len(a) > 4 else [0, 0]
        op_ = a[5] if len(a) > 5 else [0, 0]
        g = a[6] if len(a) > 6 else 1
        dil = a[7] if len(a) > 7 else [1, 1]

        def two(v):
            return [v, v] if isinstance(v, int) else list(v) * (2 // len(v))

        s, p, op_, dil = two(s), two(p), two(op_), two(dil)
        if g != 1 or max(dil) != 1:
            fail("conv_transpose2d with groups or dilation")
        W = w[2]  # [C, K, kh, kw]
        C, K, kh, kw = W.shape
        shape = tuple(node.meta["val"].shape)
        if [kh, kw] == s and p == [0, 0] and op_ == [0, 0]:
            return self.convt_as_conv(node, x, w, b, shape)
        wv = self.weight(W, w[1])
        bv = self.weight(b[2], b[1]) if b is not None and self.is_param(b) else None
        y = self.new_value(shape)
        idx = self.emit(
            {
                "t": "convt",
                "x": Ref(x.st, x.off),
                "C": C,
                "H": x.shape[2],
                "W": x.shape[3],
                "w": Ref(wv.st, 0),
                "b": Ref(bv.st, 0) if bv else None,
                "y": Ref(y.st, 0),
                "K": K,
                "Ho": shape[2],
                "Wo": shape[3],
                "k": [kh, kw],
                "s": s,
                "p": p,
            },
            [x, wv] + ([bv] if bv else []),
            [y],
        )
        self.producer[node] = idx
        return y

    def convt_as_conv(self, node, x, w, b, shape):
        """Lower a ConvTranspose whose kernel equals its stride.

        Every output pixel then receives exactly one input pixel, so the
        operation is a 1x1 convolution to kh * kw * K channels followed by a
        pixel shuffle, which runs at GEMM speed instead of a scatter.
        """

        W = w[2]
        C, K, kh, kw = W.shape
        H, Wd = x.shape[2], x.shape[3]
        Wc = W.permute(2, 3, 1, 0).reshape(kh * kw * K, C, 1, 1)
        bc = None
        if b is not None and self.is_param(b):
            bc = ("param", b[1] + "#convt", b[2].repeat(kh * kw))
        z = self.conv_op(
            node, x, ("param", w[1] + "#convt", Wc), bc, [1, 1], [0, 0], [1, 1], 1
        )
        self.producer.pop(node, None)  # The node's value is the shuffled y, not z.
        y = self.new_value(shape)
        Ho, Wo = shape[2], shape[3]
        for ky in range(kh):
            src = Value(
                z.st,
                z.off + ky * kw * K * H * Wd,
                (kw, K, H, Wd),
                (K * H * Wd, H * Wd, Wd, 1),
            )
            dst = Value(y.st, ky * Wo, (kw, K, H, Wd), (1, Ho * Wo, kh * Wo, kw))
            self.copy(src, dst)
        return y

    def unary(self, x, f, a=1.0, b=0.0, lo=None, hi=None):
        a *= x.scale
        x = Value(x.st, x.off, x.shape, x.strides)
        x = self.dense(x)
        y = self.new_value(x.shape)
        self.emit(
            {
                "t": "unary",
                "x": Ref(x.st, x.off),
                "y": Ref(y.st, 0),
                "n": numel(x.shape),
                "f": f,
                "a": float(a),
                "b": float(b),
                "lo": -3.0e38 if lo is None else float(lo),
                "hi": 3.0e38 if hi is None else float(hi),
            },
            [x],
            [y],
        )
        return y

    def binary(self, node, kind, a, kw):
        x, z = a[0], a[1]
        alpha = kw.get("alpha", a[2] if len(a) > 2 else 1)
        if kind == "sub":
            if self.scalar_of(z) is None:
                fail("tensor subtraction")
            kind, z = "add", -self.scalar_of(z)
        sx, sz = self.scalar_of(x), self.scalar_of(z)
        if kind == "mul":
            if sz is not None and isinstance(x, Value):
                return Value(x.st, x.off, x.shape, x.strides, x.scale * sz)
            if sx is not None and isinstance(z, Value):
                return Value(z.st, z.off, z.shape, z.strides, z.scale * sx)
        if kind == "add":
            if sz is not None and isinstance(x, Value):
                return self.unary(x, UN_AFFINE, b=sz * alpha)
            if sx is not None and isinstance(z, Value):
                return self.unary(z, UN_AFFINE, a=alpha, b=sx)
            if alpha != 1:
                fail("add with alpha")
            # Residual fusion into the epilogue of a single-use convolution.
            pairs = (
                ()
                if os.environ.get("YOLOCL_NO_RESFUSE")
                else ((node.args[0], z), (node.args[1], x))
            )
            for cnode, other in pairs:
                ci = self.single_user_conv(cnode)
                if ci is None or not isinstance(other, Value):
                    continue
                op = self.ops[ci]
                yshape = (1, op["K"], op["Ho"], op["Wo"])
                if (
                    op["r"] is not None
                    or other.shape != yshape
                    or not other.contiguous()
                ):
                    continue
                rst = other.st
                defined_before = rst.kind != "act" or any(
                    rst in self.ops[j]["_writes"] for j in range(ci)
                )
                if not defined_before:
                    continue
                op["r"] = Ref(other.st, other.off)
                op["_reads"].append(other.st)
                self.producer[node] = ci
                return Value(op["y"].st, op["y"].off, yshape)
        for v in (x, z):
            if not isinstance(v, Value):
                fail(f"{kind} with a non-tensor operand in {node.name}")
        out_shape = tuple(node.meta["val"].shape)
        r = len(out_shape)

        def bstrides(v):
            v = self.dense(v) if v.scale != 1.0 else v
            shp = [1] * (r - len(v.shape)) + list(v.shape)
            st = [0] * (r - len(v.strides)) + list(v.strides)
            st = [0 if s == 1 and o != 1 else t for s, o, t in zip(shp, out_shape, st)]
            return v, st

        x, xs = bstrides(x)
        z, zs = bstrides(z)
        y = self.new_value(out_shape)
        shp, xs = pad4(out_shape, xs)
        _, zs = pad4(out_shape, zs)
        self.emit(
            {
                "t": "binary",
                "f": BIN_ADD if kind == "add" else BIN_MUL,
                "y": Ref(y.st, 0),
                "shape": shp,
                "x1": Ref(x.st, x.off),
                "s1": xs,
                "x2": Ref(z.st, z.off),
                "s2": zs,
            },
            [x, z],
            [y],
        )
        return y

    def cat(self, vals, dim):
        dim %= len(vals[0].shape)
        shape = list(vals[0].shape)
        shape[dim] = sum(v.shape[dim] for v in vals)
        y = self.new_value(shape)
        o = 0
        for v in vals:
            dst = Value(y.st, o * y.strides[dim], v.shape, y.strides)
            self.copy(v, dst)
            self.ops[-1]["_cat"] = True
            o += v.shape[dim]
        return y

    def matmul(self, x, z):
        alpha = x.scale * z.scale
        if len(x.shape) < 2 or len(z.shape) < 2:
            fail("matmul on vectors")
        M, Kd = x.shape[-2:]
        K2, N = z.shape[-2:]
        if Kd != K2:
            fail("matmul inner dimension mismatch")
        bx, bz = list(x.shape[:-2]), list(z.shape[:-2])
        r = max(len(bx), len(bz))
        bx, bz = [1] * (r - len(bx)) + bx, [1] * (r - len(bz)) + bz
        sbx = [0] * (r - len(x.shape) + 2) + list(x.strides[:-2])
        sbz = [0] * (r - len(z.shape) + 2) + list(z.strides[:-2])
        bshape = [max(p, q) for p, q in zip(bx, bz)]
        sbx = [0 if s == 1 else t for s, t in zip(bx, sbx)]
        sbz = [0 if s == 1 else t for s, t in zip(bz, sbz)]
        while len(bshape) > 2:
            if bshape[0] != 1:
                fail("matmul with more than two batch axes")
            bshape.pop(0)
            sbx.pop(0)
            sbz.pop(0)
        while len(bshape) < 2:
            bshape.insert(0, 1)
            sbx.insert(0, 0)
            sbz.insert(0, 0)
        y = self.new_value(
            tuple(
                list(x.shape[:-2])
                if len(x.shape) >= len(z.shape)
                else list(z.shape[:-2])
            )
            + (M, N)
        )
        self.emit(
            {
                "t": "matmul",
                "B": bshape,
                "M": M,
                "N": N,
                "K": Kd,
                "a": Ref(x.st, x.off),
                "as": sbx + [x.strides[-2], x.strides[-1]],
                "bm": Ref(z.st, z.off),
                "bs": sbz + [z.strides[-2], z.strides[-1]],
                "y": Ref(y.st, 0),
                "alpha": float(alpha),
            },
            [x, z],
            [y],
        )
        return y


# ---------------------------------------------------------------------------
# Placement (zero-copy concatenation) and memory planning.


def root(st):
    """Follow placements to the storage that owns the memory, with the offset."""
    off = 0
    while st.parent is not None:
        off += st.poff
        st = st.parent
    return st, off


def place_concats(low):
    """Elide concat copies by making producers write into the concat buffer.

    A copy from a dense view of storage S into concat buffer D is elided when S
    can live inside D: S is an activation not placed yet, S fits inside D at
    the shift implied by the copy, and every region of D that S would cover is
    a concat part whose source is S itself at that same shift.
    """
    ops = low.ops
    groups = {}
    for i, op in enumerate(ops):
        if op.get("_cat"):
            groups.setdefault(op["y"].st.sid, []).append(i)
    elided = set()
    for sid, idxs in groups.items():
        D = low.storages[sid]
        parts = []
        for i in idxs:
            op = ops[i]
            shp, ys, xs = op["shape"], op["ys"], op["xs"]
            src = op["x"].st
            dense_src = op["a"] == 1.0 and all(
                s == 1 or a == b for s, a, b in zip(shp, xs, contig_strides(shp))
            )
            dense_dst = all(
                s == 1 or a == b for s, a, b in zip(shp, ys, contig_strides(shp))
            )
            n = numel(shp)
            parts.append((i, op["y"].off, n, src, op["x"].off, dense_src and dense_dst))
        by_src = {}
        for p in parts:
            by_src.setdefault(p[3].sid, []).append(p)
        for ssid, plist in by_src.items():
            S = low.storages[ssid]
            if S.kind != "act" or S.parent is not None or S.output or S is D:
                continue
            if not all(p[5] for p in plist):
                continue
            shifts = {p[1] - p[4] for p in plist}
            if len(shifts) != 1:
                continue
            shift = shifts.pop()
            if shift < 0 or shift + S.n > D.n:
                continue
            lo, hi = shift, shift + S.n
            ok = True
            for p in parts:
                if p[3] is S:
                    continue
                if p[1] < hi and p[1] + p[2] > lo:
                    ok = False
                    break
            # S must also not contain D's root already (no cycles).
            r, _ = root(D)
            if r is S:
                ok = False
            if not ok:
                continue
            S.parent, S.poff = D, shift
            for p in plist:
                elided.add(p[0])
    if elided:
        keep = [op for i, op in enumerate(ops) if i not in elided]
        # Rebuild node_ops indices.
        remap, j = {}, 0
        for i in range(len(ops)):
            if i not in elided:
                remap[i] = j
                j += 1
        for k in list(low.node_ops):
            low.node_ops[k] = [remap[i] for i in low.node_ops[k] if i in remap]
        low.ops = keep
    return len(elided)


def plan_memory(low):
    """Assign arena offsets by lifetime, greedy best fit, largest first."""
    nops = len(low.ops)
    first, last = {}, {}
    for i, op in enumerate(low.ops):
        for st in op["_reads"] + op["_writes"]:
            if st.kind == "weight":
                continue
            r, _ = root(st)
            first[r.sid] = min(first.get(r.sid, i), i)
            last[r.sid] = max(last.get(r.sid, i), i)
    roots = {}
    for st in low.storages:
        if st.kind == "weight":
            continue
        r, _ = root(st)
        roots[r.sid] = r
        if st.output:
            last[r.sid] = nops
        if st.kind == "input":
            first[r.sid] = -1
    order = sorted(roots.values(), key=lambda s: -s.n)
    placed = []  # (lo, hi, first, last)
    total = 0
    for r in order:
        if r.sid not in first:
            r.offset = None
            continue
        f, l = first[r.sid], last[r.sid]
        size = (r.n + ALIGN - 1) // ALIGN * ALIGN
        busy = sorted((lo, hi) for lo, hi, pf, pl in placed if not (pl < f or pf > l))
        off = 0
        for lo, hi in busy:
            if off + size <= lo:
                break
            off = max(off, hi)
        r.offset = off
        placed.append((off, off + size, f, l))
        total = max(total, off + size)
    woff = 0
    for st, t in low.weights:
        st.offset = woff
        woff += (st.n + ALIGN - 1) // ALIGN * ALIGN
    naive = sum((r.n + ALIGN - 1) // ALIGN * ALIGN for r in roots.values())
    return total, woff, naive


def resolve(ref):
    """Turn a Ref into an absolute element offset in the arena or weight blob."""
    if ref is None:
        return -1
    r, off = root(ref.st)
    if r.offset is None:
        fail("reference to an unplanned storage")
    return r.offset + off + ref.off


def serialise_ops(low, out_names):
    """Convert the op list into JSON-ready dicts with resolved offsets."""
    import torch.fx  # noqa: F401

    # Output mask: which outputs each op contributes to.
    g = low.ep.graph
    outnode = next(n for n in g.nodes if n.op == "output")
    ret = outnode.args[0]
    masks = {}
    for bit, o in enumerate(ret):
        stack, seen = [o], set()
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            stack.extend(n.all_input_nodes)
        for n in seen:
            for i in low.node_ops.get(n, []):
                masks[i] = masks.get(i, 0) | (1 << bit)
        for i in low.node_ops.get(outnode, []):
            pass
    # Copies emitted while materialising outputs belong to the output node.
    for i in low.node_ops.get(outnode, []):
        dst = low.ops[i]["y"].st
        for bit, name in enumerate(out_names):
            if low.outputs[name].st is dst:
                masks[i] = masks.get(i, 0) | (1 << bit)
    res = []
    for i, op in enumerate(low.ops):
        d = {}
        for k, v in op.items():
            if k.startswith("_"):
                continue
            d[k] = (
                resolve(v)
                if isinstance(v, Ref) or (v is None and k in ("b", "r"))
                else v
            )
        d["m"] = masks.get(i, (1 << len(out_names)) - 1)
        res.append(d)
    return res


# ---------------------------------------------------------------------------
# Reference interpreter of the serialised program (used by --check).


def simulate(header, weights, x):
    """Run the serialised program in PyTorch on flat arena/weight tensors."""
    import torch
    import torch.nn.functional as F

    arena = torch.full((header["arena"],), float("nan"))
    wt = torch.from_numpy(weights)
    inp = header["input"]
    arena[inp["offset"] : inp["offset"] + x.numel()] = x.reshape(-1)

    def view(buf, off, shape):
        return buf[off : off + numel(shape)].view(*shape)

    def strided(buf, off, shape, strides):
        return torch.as_strided(buf, shape, strides, off)

    for op in header["ops"]:
        t = op["t"]
        if t == "conv":
            xx = view(arena, op["x"], (1, op["C"], op["H"], op["W"]))
            cg = op["C"] // op["g"]
            w = view(wt, op["w"], (op["K"], *op["k"], cg)).permute(0, 3, 1, 2)
            b = view(wt, op["b"], (op["K"],)) if op["b"] >= 0 else None
            y = F.conv2d(xx, w, b, op["s"], op["p"], op["d"], op["g"])
            if op["act"] == ACT_SILU:
                y = F.silu(y)
            if op["r"] >= 0:
                y = y + view(arena, op["r"], y.shape)
            view(arena, op["y"], y.shape).copy_(y)
        elif t == "convt":
            xx = view(arena, op["x"], (1, op["C"], op["H"], op["W"]))
            w = view(wt, op["w"], (op["C"], op["K"], *op["k"]))
            b = view(wt, op["b"], (op["K"],)) if op["b"] >= 0 else None
            y = F.conv_transpose2d(xx, w, b, op["s"], op["p"])
            view(arena, op["y"], y.shape).copy_(y)
        elif t == "copy":
            src = strided(arena, op["x"], op["shape"], op["xs"])
            strided(arena, op["y"], op["shape"], op["ys"]).copy_(src * op["a"])
        elif t == "unary":
            v = view(arena, op["x"], (op["n"],)) * op["a"] + op["b"]
            v = {
                UN_AFFINE: lambda q: q,
                UN_SILU: F.silu,
                UN_SIGMOID: torch.sigmoid,
                UN_EXP: torch.exp,
            }[op["f"]](v)
            view(arena, op["y"], (op["n"],)).copy_(v.clamp(op["lo"], op["hi"]))
        elif t == "binary":
            p = strided(arena, op["x1"], op["shape"], op["s1"])
            q = strided(arena, op["x2"], op["shape"], op["s2"])
            view(arena, op["y"], op["shape"]).copy_(
                p + q if op["f"] == BIN_ADD else p * q
            )
        elif t == "softmax":
            v = view(arena, op["x"], (op["rows"], op["L"])).softmax(-1)
            view(arena, op["y"], v.shape).copy_(v)
        elif t == "maxpool":
            xx = view(arena, op["x"], (1, op["C"], op["H"], op["W"]))
            y = F.max_pool2d(xx, op["k"], op["s"], op["p"])
            view(arena, op["y"], y.shape).copy_(y)
        elif t == "upnear":
            xx = view(arena, op["x"], (1, op["C"], op["H"], op["W"]))
            y = F.interpolate(xx, size=(op["Ho"], op["Wo"]), mode="nearest")
            view(arena, op["y"], y.shape).copy_(y)
        elif t == "bilinear":
            xx = view(arena, op["x"], (1, op["C"], op["H"], op["W"]))
            y = F.interpolate(
                xx,
                size=(op["Ho"], op["Wo"]),
                mode="bilinear",
                align_corners=bool(op["ac"]),
            )
            view(arena, op["y"], y.shape).copy_(y)
        elif t == "gap":
            v = view(arena, op["x"], (op["C"], op["HW"])).mean(1)
            view(arena, op["y"], (op["C"],)).copy_(v)
        elif t == "matmul":
            B0, B1 = op["B"]
            A = strided(arena, op["a"], (B0, B1, op["M"], op["K"]), op["as"])
            Bm = strided(arena, op["bm"], (B0, B1, op["K"], op["N"]), op["bs"])
            y = (A @ Bm) * op["alpha"]
            view(arena, op["y"], y.shape).copy_(y)
        else:
            fail(f"simulate: unknown op {t}")
    return {
        k: view(arena, o["offset"], o["shape"]).clone()
        for k, o in header["outputs"].items()
    }


# ---------------------------------------------------------------------------
# Main.


def export(pt_path, out_path, imgsz=None, check=False, dump_ref=None, quiet=False):
    """Convert one checkpoint; return the header dict."""
    import numpy as np
    import torch

    model = load_model(pt_path)
    wrapper = make_wrapper(model)
    if imgsz is None:
        ti = (
            model.args.get("imgsz", 640)
            if isinstance(getattr(model, "args", None), dict)
            else 640
        )
        imgsz = [ti, ti] if isinstance(ti, int) else list(ti)
    stride = int(max(model.stride.tolist())) if hasattr(model, "stride") else 32
    if any(s % stride for s in imgsz):
        fail(f"image size {imgsz} is not a multiple of the model stride {stride}")
    x = torch.rand(1, 3, *imgsz, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ref = wrapper(x)
    out_names = list(ref.keys())
    meta = model_metadata(model, wrapper, imgsz, pt_path)

    wrapper.record = False
    ep = torch.export.export(wrapper, (x,), strict=False)
    ep = ep.run_decompositions({})
    low = Lowering(ep)
    low.run(out_names)
    nops0 = len(low.ops)
    nelided = 0 if os.environ.get("YOLOCL_NO_PLACE") else place_concats(low)
    arena, wsize, naive = plan_memory(low)
    ops = serialise_ops(low, out_names)

    weights = np.zeros(wsize, dtype=np.float32)
    for st, t in low.weights:
        weights[st.offset : st.offset + st.n] = t.reshape(-1).numpy()

    counts = {}
    for op in ops:
        counts[op["t"]] = counts.get(op["t"], 0) + 1
    flops = 0
    for op in ops:
        if op["t"] == "conv":
            flops += (
                2
                * op["K"]
                * op["Ho"]
                * op["Wo"]
                * (op["C"] // op["g"])
                * op["k"][0]
                * op["k"][1]
            )
        elif op["t"] == "matmul":
            flops += 2 * op["B"][0] * op["B"][1] * op["M"] * op["N"] * op["K"]
        elif op["t"] == "convt":
            flops += 2 * op["K"] * op["H"] * op["W"] * op["C"] * op["k"][0] * op["k"][1]
    header = {
        "format": "yolocl",
        "version": FORMAT_VERSION,
        "model": meta,
        "arena": int(arena),
        "weights": int(wsize),
        "flops": int(flops),
        "input": {
            "offset": resolve(Ref(low.input.st, 0)),
            "shape": list(low.input.shape),
        },
        "outputs": {
            k: {"offset": resolve(Ref(v.st, v.off)), "shape": list(v.shape)}
            for k, v in low.outputs.items()
        },
        "ops": ops,
    }
    hb = json.dumps(header, separators=(",", ":")).encode()
    pad = (-(len(MAGIC) + 8 + len(hb))) % 256
    hb += b" " * pad
    with open(out_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(weights.astype("<f4").tobytes())
    if not quiet:
        print(
            f"{Path(pt_path).name} -> {out_path}: task {meta['task']}, input {imgsz[0]}x{imgsz[1]}, "
            f"{len(ops)} ops ({nelided} of {nops0} copies elided by concat placement), "
            f"{flops / 1e9:.1f} GFLOP, arena {arena * 4 / 2**20:.1f} MiB (unplanned {naive * 4 / 2**20:.1f}), "
            f"weights {wsize * 4 / 2**20:.1f} MiB"
        )
        print("  ops: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
        print(
            "  outputs: "
            + ", ".join(f"{k}{tuple(v['shape'])}" for k, v in header["outputs"].items())
        )
    if check:
        with torch.no_grad():
            sim = simulate(header, weights, x)
        worst = 0.0
        for k in out_names:
            r = ref[k].reshape(sim[k].shape)
            err = (sim[k] - r).abs().max().item()
            scale = r.abs().max().item() + 1e-6
            worst = max(worst, err / scale)
            if not quiet:
                print(
                    f"  check {k}: max abs err {err:.3g} (relative {err / scale:.3g})"
                )
        if worst > 1e-4 or not all(torch.isfinite(sim[k]).all() for k in out_names):
            Path(out_path).unlink(missing_ok=True)  # Never leave a bad model behind.
            fail(
                f"lowered program differs from the PyTorch model (relative error {worst:.3g})"
            )
    if dump_ref:
        d = Path(dump_ref)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "input.npy", x.numpy())
        for k, v in ref.items():
            np.save(d / f"{k}.npy", v.numpy())
    return header


def main():
    ap = argparse.ArgumentParser(
        description="Convert Ultralytics YOLO .pt checkpoints into yolocl model files.",
        epilog="Example: yolocl-export yolo26n-seg.pt  (writes yolo26n-seg.yolocl)",
    )
    ap.add_argument("weights", nargs="+", help="Ultralytics checkpoint(s) (.pt)")
    ap.add_argument(
        "-o",
        "--output",
        help="output file (single input) or directory (several inputs)",
    )
    ap.add_argument(
        "--imgsz",
        type=int,
        nargs="+",
        help="input size H [W]; default: the training size",
    )
    ap.add_argument(
        "--check", action="store_true", help="replay the program in PyTorch and compare"
    )
    ap.add_argument(
        "--dump-ref",
        metavar="DIR",
        help="save the test input and reference outputs as .npy",
    )
    ap.add_argument(
        "--ultralytics",
        metavar="DIR",
        help="Ultralytics source tree (default: import, "
        "$ULTRALYTICS_PATH or ~/dev/ultralytics)",
    )
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()
    import_ultralytics(args.ultralytics)
    imgsz = None
    if args.imgsz:
        imgsz = [args.imgsz[0], args.imgsz[-1]]
    many = len(args.weights) > 1
    for w in args.weights:
        if not Path(w).exists():
            fail(f"{w}: no such file")
        if args.output and many:
            Path(args.output).mkdir(parents=True, exist_ok=True)
            out = str(Path(args.output) / (Path(w).stem + ".yolocl"))
        elif args.output:
            out = args.output
        else:
            out = str(Path(w).with_suffix(".yolocl"))
        dump = (
            str(Path(args.dump_ref) / Path(w).stem)
            if (args.dump_ref and many)
            else args.dump_ref
        )
        export(w, out, imgsz, args.check, dump, args.quiet)


if __name__ == "__main__":
    main()
