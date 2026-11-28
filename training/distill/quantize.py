"""python distill/quantize.py <fp32.onnx> <out int8.onnx> [calib photos=200] [exclude_head=1]: static INT8 (QDQ, per-channel weights),
calibrated on classifieds train photos preprocessed exactly as YoloOnnx does."""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import CORPUS
import json, random, sys
from pathlib import Path
import cv2
import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static, CalibrationMethod
from onnxruntime.quantization.shape_inference import quant_pre_process

src, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 200
exclude_head = (sys.argv[4] if len(sys.argv) > 4 else "1") == "1"
D = CORPUS
photos = json.load(open(D / "splits/splits.json"))["classifieds"]["train"]
random.Random(0).shuffle(photos)
m = onnx.load(src)
S = m.graph.input[0].type.tensor_type.shape.dim[2].dim_value
name = m.graph.input[0].name


class Reader(CalibrationDataReader):
    def __init__(self):
        self.it = iter(photos[:n])

    def get_next(self):
        p = next(self.it, None)
        if p is None:
            return None
        bgr = cv2.imread(str(D / p))
        h, w = bgr.shape[:2]
        g = S / max(h, w)
        nw, nh = round(w * g), round(h * g)
        c = np.full((S, S, 3), 114, np.uint8)
        c[(S - nh) // 2:(S - nh) // 2 + nh, (S - nw) // 2:(S - nw) // 2 + nw] = cv2.resize(bgr, (nw, nh))
        return {name: np.ascontiguousarray(c[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255)}


pre = out.replace(".onnx", "-pre.onnx")
quant_pre_process(src, pre)
# the pose/box decoding at the end of the graph (after the last convs) stays float: it mixes pixel-scale and 0-1 values
head = [nd.name for nd in onnx.load(pre).graph.node if nd.name.startswith("/model.23/") and nd.op_type not in ("Conv",)] if exclude_head else []
quantize_static(pre, out, Reader(), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8, nodes_to_exclude=head, calibrate_method=CalibrationMethod.MinMax)
print(out, "excluded", len(head))
