"""Full scan end to end: the production CardCorpus pipeline (rules, matcher, picker, verifier, number reader; scanbench index,
reference pictures from the local api) run on classifieds test photos, with its QuadDet (teacher) or with a student's boxes in
its place. Each labelled real card counts as right when an output card overlaps it (IoU >= 0.5) and its first candidate is the
labelled print. Run with the cardcorpus venv:
python distill/e2e_full.py <out.json> [student preds.json conf]"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import EMBEDDER_DIR, WORK
import hashlib, json, os, sys, tempfile, urllib.request
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(EMBEDDER_DIR))
from cardcorpus_scanner.verifier import Pictures
from e2e import load_scanner
from evaluate import ground_truth, iou
from PIL import Image, ImageOps

CACHE = WORK / "teacher/picture-cache"


class UrlPictures(Pictures):
    def _bytes(self, picture):
        path = CACHE / hashlib.md5(picture.encode()).hexdigest()
        if path.exists():
            return path.read_bytes()
        try:
            with urllib.request.urlopen(urllib.request.Request(picture, headers={"User-Agent": "pokemon-price-estimator"}), timeout=10) as r:
                data = r.read()
        except Exception:
            return None
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return data


class Boxes:
    """Stands in for QuadDet: the student's boxes of the current photo, all given confidence 1 (the student already chose them)."""

    def __init__(self):
        self.conf = 0.2
        self.dets = []

    def __call__(self, arr):
        h, w = arr.shape[:2]
        return [(1.0, [[x * w, y * h] for x, y in q]) for q in self.dets]


def main():
    out = sys.argv[1]
    student = None
    if len(sys.argv) > 2:
        preds, conf = json.load(open(sys.argv[2])), float(sys.argv[3])
        student = {p: [q for s, q in v if s >= conf] for p, v in preds.items()}
    gt = ground_truth("classifieds", "test")
    scanner = load_scanner()
    if scanner.verifier is not None:
        scanner.verifier.pictures = UrlPictures(None)
    if student is not None:
        fake = Boxes()
        scanner.detector = fake
    rows = []
    for path, g in gt.items():
        if not g["real"]:
            continue
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        if student is not None:
            fake.dets = student.get(path, [])
        res = scanner.scan(img)
        W, H = res["width"], res["height"]
        cards = [([[x / W, y / H] for x, y in c["quad"]], (c["candidates"] or [{}])[0].get("print")) for c in res["cards"]]
        s = 1600 / max(W, H)
        px = lambda q: [[x * W * s, y * H * s] for x, y in q]
        for i, (q, truth) in enumerate(zip(g["real"], g["truth"])):
            best = max(cards, key=lambda c: iou(px(c[0]), px(q)), default=None)
            hit = best is not None and iou(px(best[0]), px(q)) >= 0.5
            rows.append({"photo": path, "card": i, "truth": truth, "print": best[1] if hit else None})
        print(len(rows), flush=True)
    acc = np.mean([r["print"] == r["truth"] for r in rows])
    json.dump({"top1": acc, "cards": rows}, open(out, "w"), indent=1)
    print("top1", acc, len(rows))


if __name__ == "__main__":
    main()
