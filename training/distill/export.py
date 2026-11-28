"""python distill/export.py <weights.pt> <imgsz> <out.onnx>: static-shape ONNX (opset 17, onnxslim), no NMS in the graph (yolo26: NMS-free head)."""
import shutil, sys
from ultralytics import YOLO

pt, size, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
m = YOLO(pt)
e2e = bool(m.model.yaml.get("end2end"))  # yolo26: the NMS-free one-to-one head, top 300 boxes, no NMS after
path = m.export(format="onnx", imgsz=size, opset=17, simplify=True, dynamic=False, device="cpu", **({"nms": False} if e2e else {}))
shutil.move(path, out)
print(out)
