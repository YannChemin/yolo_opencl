# yolocl (Python)

Python module for libyolocl: YOLO inference on any OpenCL device, without
PyTorch. It loads `libyolocl.so.0` (package `libyolocl0`) through ctypes.

```python
import yolocl

with yolocl.Context(profile="auto") as ctx:
    model = yolocl.Model(ctx, "yolo26l-obb")  # or a path to a .yolocl file
    res = model.predict("scene.tif", conf=0.25, tile=1024)
    for obj in res.objects:
        print(obj["name"], round(obj["score"], 2), obj["box"])
    print(res.to("geojson"))  # georeferenced when the image is
```

`predict()` takes a path to any GDAL raster or a uint8 numpy array
((H, W), (H, W, 3) RGB, (H, W, 4) RGBA). The result has `objects`, `top`
(classification), `class_map` and `depth` (numpy), timings, and
`to("text"|"json"|"geojson"|"csv"|"yolo")`, `write_raster()`,
`write_annotated()`.

Environment: `YOLOCL_LIBRARY` (library path), `YOLOCL_DEVICE`,
`YOLOCL_MODEL_PATH` (model folders, `:`-separated).
