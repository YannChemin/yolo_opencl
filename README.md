# yolocl: YOLO inference with OpenCL

`libyolocl` runs Ultralytics YOLO11 and YOLO26 models on any OpenCL 1.2
device: integrated GPUs (Intel NEO, Mesa rusticl), discrete and external
GPUs, and CPUs through PoCL. The `yolocl` command takes an image (any GDAL
raster, georeferenced or not) and returns:

- a human summary, **JSON** (for programs and language models), **GeoJSON**
  (for GIS; WGS84 lon/lat when the image is georeferenced), **CSV**, or
  Ultralytics label lines;
- images: annotated detections, a semantic class-map raster with its colour
  table and class names, and for **depth models always a depth image**
  (Float32 GeoTIFF in metres plus a colourised PNG).

All seven Ultralytics tasks are supported: detect, segment, pose, obb,
classify, semantic and depth.

| Task | Result | Example model |
|---|---|---|
| detect | boxes, classes, scores | `yolo11x` |
| segment | boxes + instance polygons, areas | `yolo26n-seg` |
| pose | boxes + named keypoints with visibility | `yolo26n-pose` |
| obb | oriented boxes (centre, size, angle) | `yolo26n-obb` |
| classify | top-k classes with probabilities | `yolo26n-cls` |
| semantic | class map raster, per-class cover, optional polygons | `yolo26n-sem` |
| depth | metric depth raster + colourised image + statistics | `yolo26n-depth` |

## Quick start

```sh
# Convert Ultralytics checkpoints (needs PyTorch and the Ultralytics sources).
yolocl-export --check -o ~/.local/share/yolocl/models/ ~/models/yolo/yolo26n-seg.pt

yolocl --list-devices
yolocl -m yolo26n-seg bus.jpg
yolocl -m yolo26n-seg -f json bus.jpg            # one JSON object per image
yolocl -m yolo26s-obb -f geojson --tile 1024 ortho.tif > objects.geojson
yolocl -m yolo26n-sem -r classes.tif -a overlay.jpg scene.tif
yolocl -m yolo26n-depth room.jpg                 # room_depth.tif + room_depth.png
yolocl -m yolo26n-pose -d pocl -o out/ -f json photos/*.jpg
```

Text output:

```
bus.jpg: 810x1080, segment model yolo26n-seg, 47.9 ms (pre 2.9, inference 34.9, post 10.1)
Found 5 objects: 4 person, 1 bus
    1 bus              0.87  box (9, 228)-(807, 730)  area 262070 px
    2 person           0.86  box (51, 395)-(244, 905)  area 50201 px
  ...
```

JSON carries the source, image size, task, model, timing, coordinate space,
geotransform and EPSG code, per-class counts and every object (class,
confidence, box, oriented box, keypoints by name, polygon, area in pixels and
in square metres for projected rasters). GeoJSON has one feature per object
(the mask polygon, oriented box or box), one per class region for semantic
models, or the image footprint for classification and depth.

See `man yolocl` for every option.

## Library

```c
#include <yolocl.h>

char err[512];
yolocl_ctx_options co;
yolocl_ctx_options_default(&co);          /* First GPU, profile auto. */
yolocl_ctx *ctx = yolocl_ctx_create(&co, err, sizeof err);
yolocl_model *m = yolocl_model_load(ctx, "yolo26n-seg.yolocl", err, sizeof err);

yolocl_image img;
yolocl_geo geo;
yolocl_image_read("scene.tif", NULL, &img, &geo, err, sizeof err);
/* or yolocl_image_from_pixels(&img, bgr, w, h, stride, YOLOCL_PIX_BGR); */

yolocl_params p;
yolocl_params_default(&p);                /* conf 0.25, IoU 0.5, as Ultralytics. */
yolocl_result *r = yolocl_predict(m, &img, &p, err, sizeof err);
for (int i = 0; i < r->n; i++)
    printf("%s %.2f\n", yolocl_model_class_name(m, r->obj[i].cls), r->obj[i].score);
yolocl_write(stdout, YOLOCL_FMT_GEOJSON, m, r, &geo, NULL);

yolocl_result_free(r);
yolocl_image_free(&img);
yolocl_geo_free(&geo);
yolocl_model_free(m);
yolocl_ctx_destroy(ctx);
```

Build against it with `pkg-config --cflags --libs yolocl`, or in CMake with
`find_package(yolocl)` and the target `yolocl::yolocl`. A context and its
models are used from one thread at a time. Only the `yolocl_*` functions of
the header are exported; `yolocl_abi_version()` returns the binary interface
version (`YOLOCL_ABI_VERSION`, equal to the SOVERSION). `man 3 libyolocl`
has a complete example.

## Python

The `yolocl` module (package `python3-yolocl`, sources in `python/`) calls
the library through ctypes; it needs numpy, not PyTorch:

```python
import yolocl

with yolocl.Context(profile="auto") as ctx:
    model = yolocl.Model(ctx, "yolo26l-obb")   # a name in the model folders, or a path
    res = model.predict("scene.tif", conf=0.25, tile=1024)
    for obj in res.objects:
        print(obj["name"], round(obj["score"], 2), obj["box"])
    geojson = res.to("geojson")
```

`predict()` takes a raster path or a uint8 numpy array; the result carries
`objects` (boxes, oriented boxes, keypoints, polygons), `top`, `class_map`
and `depth` as numpy arrays, and writes text, JSON, GeoJSON, CSV, labels,
rasters and annotated images. `YOLOCL_LIBRARY` selects another library file.

## Devices and profiles

The device is chosen with `-d` (`P:D` indices or a name substring: `Intel`,
`pocl`, `rusticl`, `Radeon`) or `$YOLOCL_DEVICE`; the default is the first
GPU. A profile adapts the kernels and transfers to the device, detected
automatically and reported with `-v`:

| Profile | Device | Strategy |
|---|---|---|
| `cpu` | CPU (PoCL) | convolutions as host sgemm (OpenBLAS) on mapped, host-allocated buffers, own thread pool; other ops in CPU kernels without local memory |
| `igpu` | GPU sharing host memory | tiled local-memory GEMM kernels; mapped transfers, driver-placed buffers |
| `dgpu` | discrete GPU on PCIe | same kernels; explicit copies |
| `egpu` | GPU behind Thunderbolt or PoCL-Remote | same kernels; only the 8-bit image goes up and only the outputs needed come back |

`-p` forces a profile; one the device cannot run is an error.
`-vv` or `YOLOCL_PROFILE=1` prints the time per kernel with achieved GFLOP/s
and GB/s (timed with `clFinish` and the wall clock, which also works where
event timestamps are wrong). `YOLOCL_CONV` forces a convolution kernel
(`host`, `cpu`, `big`, `t64x128`, `t64`, `t32`, `t16`); `YOLOCL_THREADS` sets
the host convolution threads.

Everything runs on the device in float32: letterboxing is done on the host
from the 8-bit image, normalisation on the device; the whole network is one
pre-planned buffer; mask prototypes, semantic logits and depth maps are
resampled to the source size on the device.

## Speed

Steady-state inference on `bus.jpg` (810 x 1080), milliseconds; laptop with an
i7-1165G7 (Iris Xe, 96 EU), Debian 13, on mains power (fully charged, power
profile "balanced"), 16 December 2026:

| Model | Input | Iris Xe (NEO 25.27) | CPU, PoCL 6.0 |
|---|---|---:|---:|
| yolo26n-cls | 224 | 4.8 | 19.5 |
| yolo26n-pose | 640 | 29.9 | 138 |
| yolo26n-seg | 640 | 32.3 | 166 |
| yolo26n-sem | 1024 | 37.7 | 300 |
| yolo26n-obb | 1024 | 59.3 | 370 |
| yolo26n-depth | 768 | 81.1 | 465 |
| yolo11x | 640 | 335 | 1 773 |
| yolo26x-pose | 640 | 353 | 1 830 |

Battery power throttles this laptop by up to an order of magnitude; compare
timings only within one power state.

## Accuracy

`tests/e2e_test.py` runs every exported model on the Ultralytics sample
images and compares with Ultralytics' own predictions (`rect=False`: the
square letterbox an exported fixed-size model sees): matching boxes (IoU above
0.97), scores within 0.02, keypoints within 3 pixels, mask areas within 5 %,
the same top-1 class, over 99 % identical semantic pixels, and depth within
1 %. It passes on the Iris Xe and on PoCL. `yolocl-export --check` replays
each converted program in PyTorch, and `test_forward` compares the raw device
outputs with saved PyTorch tensors (relative error around 1e-5).

```sh
YOLOCL_TEST_MODELS=dir/with/yolocl/files YOLOCL_BIN=build/yolocl \
YOLOCL_DEVICE=Intel python3 -s -m pytest tests/e2e_test.py
```

### Testing an installation

The repository carries the six YOLO26 nano models (about 74 MB), three test
images and Ultralytics' predictions on them, so an installed `yolocl` can be
checked without PyTorch (needs pytest, numpy and GDAL's Python bindings):

```sh
pytest tests/install_test.py                       # yolocl on PATH
YOLOCL_BIN=build/yolocl YOLOCL_DEVICE=1 pytest tests/install_test.py
```

`python/tests/yolocl_test.py` does the same through the Python module
(`YOLOCL_LIBRARY=build/libyolocl.so.0 PYTHONPATH=python pytest python/tests`).
The Debian package runs both, plus a C program built against
`libyolocl-dev`, as autopkgtest on the CPU through PoCL.

It runs segmentation, pose, classification, semantic and depth models on two
street photographs and the oriented-box model on an aerial photograph, with
the tolerances above. `tools/make-test-reference.py` regenerates the stored
predictions; `tests/data/README.md` lists the sources and licences of these
files.

Ultralytics' Python `predict` on a `.pt` file pads each image only to a
multiple of 32 (`rect=True`), so its boxes can differ by a pixel or two from
those of any fixed-size export, this one included.

## Building

```sh
sudo apt install cmake pkgconf ocl-icd-opencl-dev opencl-c-headers \
    libgdal-dev libopenblas-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Debian packages (`libyolocl0`, `libyolocl-dev`, `yolocl`, `yolocl-export`,
`python3-yolocl`):

```sh
dpkg-buildpackage -us -uc -b
```

An OpenCL driver is needed at run time: `intel-opencl-icd` (or Intel's
compute-runtime) for Intel GPUs, `mesa-opencl-icd` (rusticl) for AMD and Intel,
`pocl-opencl-icd` for CPUs. Mesa rusticl only exposes the drivers named in
`RUSTICL_ENABLE`, for example `RUSTICL_ENABLE=radeonsi` for an AMD Polaris
card such as the Radeon Pro WX 7100, or `iris` for Intel.

## Converting models

`yolocl-export` traces a checkpoint with `torch.export`, folds batch
normalisation, fuses activations and residual additions into convolutions,
plans every activation into one buffer and writes the `.yolocl` file (JSON
header, float32 weights). YOLO26 files keep both detection heads: by default
`yolocl` uses the one-to-many head with NMS, as Ultralytics' `predict` does;
`--end2end` selects the NMS-free head.

It needs PyTorch (Debian's `python3-torch` works) and the Ultralytics sources,
found by import, in `$ULTRALYTICS_PATH` or in `~/dev/ultralytics`. The script
runs Python with `-s` (no user site-packages), because packages in `~/.local`
(a stray `triton`, for example) can break `torch.export`.

Model files are found by name in `$YOLOCL_MODEL_PATH`,
`~/.local/share/yolocl/models` and `/usr/share/yolocl/models`.

## Licences

The code is released into the public domain under the Unlicense (`LICENSE`).
The embedded label font is the public-domain X11 misc-fixed 6x13; the depth
colour map is matplotlib's inferno (CC0).

**Model weights are not covered by this licence.** Ultralytics YOLO weights
are distributed under the AGPL-3.0 or an Ultralytics Enterprise licence, and a
converted `.yolocl` file carries the licence of the weights it came from.
The same holds for the nano models and Ultralytics sample images bundled under
`tests/data` (AGPL-3.0, text in `tests/data/LICENSE-AGPL-3.0`); the aerial
test photograph is a public-domain U.S. Navy image.
