"""python distill/predict.py <model.onnx | quaddet> <subset> <part> <out.json>: detections at conf >= 0.05 (quads normalized) per photo."""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import WORK
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from detectors import QuadDetOnnx, YoloOnnx
from evaluate import ground_truth, photo_size

model, subset, part, out = sys.argv[1:5]
R = str(WORK)
det = QuadDetOnnx(f"{R}/models/distill/quaddet.onnx", conf=0.05) if model == "quaddet" else YoloOnnx(model, conf=0.05)
preds = {}
for path in ground_truth(subset, part):
    W, H = photo_size(path)
    dets, _ = det(path)
    preds[path] = [(s, [[x / W, y / H] for x, y in q]) for s, q in dets]
json.dump(preds, open(out, "w"))
print(out, len(preds))
