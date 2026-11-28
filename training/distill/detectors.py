"""CPU detectors behind one call, photo path -> ([(score, quad 4x2 in photo px)], ms per stage): QuadDet (ONNX or torch as in prod) and YOLO-pose ONNX."""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import CARDCORPUS_REPO, CARDCORPUS_WEIGHTS
import sys, time
import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(CARDCORPUS_REPO))
from cardcorpus_scanner.detector import CANVASES, SIDE, containment, decode as qd_decode  # noqa: E402

QUADDET_CONF = 0.2


def read(path):
    """BGR uint8 with the EXIF orientation applied (OpenCV's default), as PIL's exif_transpose does in the embedder."""
    return cv2.imread(str(path), cv2.IMREAD_COLOR)


def session(onnx_path, threads, level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = level
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])


class QuadDetOnnx:
    def __init__(self, onnx_path, threads=0, conf=QUADDET_CONF, **kw):
        self.s = session(onnx_path, threads, **kw)
        self.conf = conf

    def __call__(self, path):
        t0 = time.perf_counter()
        bgr = read(path)
        t1 = time.perf_counter()
        h, w = bgr.shape[:2]
        g = SIDE / max(h, w)
        nw, nh = round(w * g), round(h * g)
        cw, ch = min([c for c in CANVASES if c[0] >= nw and c[1] >= nh], key=lambda c: c[0] * c[1])
        canvas = np.full((ch, cw, 3), 114, np.uint8)
        canvas[:nh, :nw] = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        x = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255
        t2 = time.perf_counter()
        out = self.s.run(None, {"images": x})[0][0]
        t3 = time.perf_counter()
        gx, gy = nw / w, nh / h
        dets = [(s, [[px / gx, py / gy] for px, py in q]) for s, q in qd_decode(out, self.conf)]
        dets = containment(dets, w, h, 0.75)
        t4 = time.perf_counter()
        return dets, {"decode": (t1 - t0) * 1e3, "pre": (t2 - t1) * 1e3, "infer": (t3 - t2) * 1e3, "post": (t4 - t3) * 1e3}


class QuadDetTorch:
    """As the embedder runs it: cardcorpus Detector (torch eager, numpy bilinear canvas) then containment."""

    def __init__(self, threads=0, conf=QUADDET_CONF):
        import torch
        from cardcorpus_scanner.detector import Detector
        if threads:
            torch.set_num_threads(threads)
        self.d = Detector(str(CARDCORPUS_WEIGHTS / "models/detector.safetensors"),
                          {"backbone": "mobilenetv4_conv_small", "corners": True}, conf, "cpu")

    def __call__(self, path):
        from PIL import Image, ImageOps
        t0 = time.perf_counter()
        img = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
        t1 = time.perf_counter()
        dets = containment(self.d(img), img.shape[1], img.shape[0], 0.75)
        t2 = time.perf_counter()
        return dets, {"decode": (t1 - t0) * 1e3, "detect": (t2 - t1) * 1e3}


def nms(boxes, scores, iou):
    order = scores.argsort()[::-1]
    keep = []
    x0, y0, x1, y1 = boxes.T
    area = (x1 - x0) * (y1 - y0)
    while len(order):
        i = order[0]
        keep.append(i)
        xx0, yy0 = np.maximum(x0[i], x0[order[1:]]), np.maximum(y0[i], y0[order[1:]])
        xx1, yy1 = np.minimum(x1[i], x1[order[1:]]), np.minimum(y1[i], y1[order[1:]])
        inter = (xx1 - xx0).clip(0) * (yy1 - yy0).clip(0)
        order = order[1:][inter / (area[i] + area[order[1:]] - inter + 1e-9) < iou]
    return keep


class YoloOnnx:
    def __init__(self, onnx_path, threads=0, conf=0.05, iou=0.6, **kw):
        self.s = session(onnx_path, threads, **kw)
        shape = self.s.get_inputs()[0].shape
        self.size = int(shape[2])
        self.name = self.s.get_inputs()[0].name
        self.conf, self.iou = conf, iou

    def __call__(self, path):
        t0 = time.perf_counter()
        bgr = read(path)
        t1 = time.perf_counter()
        h, w = bgr.shape[:2]
        S = self.size
        g = S / max(h, w)
        nw, nh = round(w * g), round(h * g)
        canvas = np.full((S, S, 3), 114, np.uint8)
        px, py = (S - nw) // 2, (S - nh) // 2
        canvas[py:py + nh, px:px + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = canvas[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        t2 = time.perf_counter()
        raw = self.s.run(None, {self.name: np.ascontiguousarray(x)})[0][0]
        t3 = time.perf_counter()
        dets = []
        if raw.shape[1] == 18:  # yolo26 end-to-end: (300, xyxy + conf + class + 4 x 3 keypoints), already deduplicated
            for row in raw[raw[:, 4] > self.conf]:
                q = (row[6:].reshape(4, 3)[:, :2] - [px, py]) / g
                dets.append((float(row[4]), q.tolist()))
            return dets, {"decode": (t1 - t0) * 1e3, "pre": (t2 - t1) * 1e3, "infer": (t3 - t2) * 1e3, "post": (time.perf_counter() - t3) * 1e3}
        out = raw.T  # (N, 5 + 12)
        out = out[out[:, 4] > self.conf]
        if len(out):
            b = np.stack([out[:, 0] - out[:, 2] / 2, out[:, 1] - out[:, 3] / 2, out[:, 0] + out[:, 2] / 2, out[:, 1] + out[:, 3] / 2], 1)
            for i in nms(b, out[:, 4], self.iou):
                k = out[i, 5:].reshape(4, 3)[:, :2]
                q = (k - [px, py]) / g
                dets.append((float(out[i, 4]), q.tolist()))
        t4 = time.perf_counter()
        return dets, {"decode": (t1 - t0) * 1e3, "pre": (t2 - t1) * 1e3, "infer": (t3 - t2) * 1e3, "post": (t4 - t3) * 1e3}
