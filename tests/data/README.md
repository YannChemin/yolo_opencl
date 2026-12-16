# Installation test data

These files let `tests/install_test.py` check an installed `yolocl`
without PyTorch or Ultralytics:

```sh
pytest tests/install_test.py                    # yolocl on PATH
YOLOCL_BIN=build/yolocl YOLOCL_DEVICE=1 pytest tests/install_test.py
```

## Contents and licences

Unlike the rest of this repository (Unlicense), most files here keep the
licence of their source.

| Path | Source | Licence |
|---|---|---|
| `models/yolo26n-{seg,pose,obb,cls,sem,depth}.yolocl` | Converted with `tools/yolocl-export.py` from the Ultralytics YOLO26 nano weights (<https://docs.ultralytics.com/tasks>) | AGPL-3.0, see `LICENSE-AGPL-3.0` |
| `images/bus.jpg`, `images/zidane.jpg` | Ultralytics sample images (`ultralytics/assets`) | AGPL-3.0, see `LICENSE-AGPL-3.0` |
| `images/norfolk_1996.jpg` | "Norfolk Naval Base 1996", Robert J. Sitar (USN Ret), DefenseImagery.mil, 31 August 1996, via Wikimedia Commons (<https://commons.wikimedia.org/wiki/File:Norfolk_Naval_Base_1996.jpg>), scaled down to 1280 pixels wide | Public domain (work of the U.S. federal government) |
| `reference/` | Ultralytics predictions from the original `.pt` weights, written by `tools/make-test-reference.py` | Unlicense |

## Regenerating the references

After changing a case in `tests/reference.py`, or after updating the models:

```sh
tools/make-test-reference.py --weights ~/models/yolo --ultralytics ~/dev/ultralytics
```

The references use Ultralytics' square letterbox (`rect=False`), which is
what the exported fixed-size models see.
