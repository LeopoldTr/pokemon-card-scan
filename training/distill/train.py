"""python distill/train.py <data.yaml> <run name> <epochs> <weights> [imgsz=640] [domain=1] [extra k=v ...]
yolo pose training on MPS with any-angle rotation, the domain augmentations and tight boxes from the corners."""
import os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from augdomain import Domain
from ultralytics import YOLO
from ultralytics.data import dataset as ds

data, name, epochs, weights = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
imgsz = int(sys.argv[5]) if len(sys.argv) > 5 else 640
domain = (sys.argv[6] if len(sys.argv) > 6 else "1") == "1"
extra = dict(a.split("=", 1) for a in sys.argv[7:])
extra = {k: (int(v) if v.isdigit() else float(v) if v.replace(".", "").isdigit() else v) for k, v in extra.items()}

build = ds.YOLODataset.build_transforms


def build_transforms(self, hyp=None):
    t = build(self, hyp)
    if self.augment:
        t.insert(len(t.transforms) - 1, Domain(0.8 if domain else 0.0))
    return t


ds.YOLODataset.build_transforms = build_transforms
args = dict(data=data, epochs=epochs, imgsz=imgsz, batch=16, device="mps", workers=6, fliplr=0.0, flipud=0.0,
            mosaic=0.5, degrees=180.0, perspective=0.0005, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, scale=0.4, translate=0.1,
            close_mosaic=5, project=str(Path(os.environ.get("WORK_DIR", "work")).resolve() / "runs"), name=name, exist_ok=True,
            plots=False, patience=100, seed=0, deterministic=False, cos_lr=True)
args.update(extra)
YOLO(weights).train(**args)
