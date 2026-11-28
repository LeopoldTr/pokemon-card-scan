"""End to end: each labelled real card of a split cut from the teacher's quad and from the student's matched quad, through the
production matcher (orient + embed + retrieve against the scanbench index, as the embedder's scan does before picker and
verifier); top-1 print accuracy of both, difference CI by photo bootstrap. A real card the student did not box counts as wrong for the student.
Run with the cardcorpus venv: python distill/e2e.py <preds.json> <conf> [split=test] [out.json]"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import CARDCORPUS_WEIGHTS, EMBEDDER_DIR, SCANBENCH_DSN
import json, os, sys, tempfile
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(EMBEDDER_DIR))  # read-only import of index_db
import cardcorpus_scanner.scanner as scanner_module
from cardcorpus_scanner.scanner import Scanner
from index_db import PgIndex
from PIL import Image, ImageOps
from evaluate import ground_truth, evaluate

DSN = SCANBENCH_DSN
WEIGHTS = CARDCORPUS_WEIGHTS


def load_scanner():
    bundle = Path(tempfile.mkdtemp(prefix="bundle-"))
    for name in ("pipeline.json", "models"):
        (bundle / name).symlink_to(WEIGHTS / name)
    index = PgIndex(DSN, os.environ.get("API_URL", "http://localhost:4100"))
    scanner_module.Index = lambda _f: index
    return Scanner.load(str(bundle), device=os.environ.get("E2E_DEVICE", "mps"), picture_folder=tempfile.mkdtemp())


def top1(scanner, img, quad_norm):
    q = np.array([[x * img.width, y * img.height] for x, y in quad_norm], np.float32)
    oe = scanner.orient_embed(img, q)
    if oe is None:
        return None
    cands = scanner.retrieve(oe[4])
    return cands[0].get("print") if cands else None


def main():
    preds_file, conf = sys.argv[1], float(sys.argv[2])
    part = sys.argv[3] if len(sys.argv) > 3 else "test"
    preds = {p: [tuple(d) for d in v] for p, v in json.load(open(preds_file)).items()}
    gt = ground_truth("classifieds", part)
    _, rows = evaluate(preds, gt, conf)
    scanner = load_scanner()
    n = t_ok = s_ok = both = 0
    per = []
    for (path, g), row in zip(gt.items(), rows):
        if not g["real"]:
            continue
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        if max(img.size) > 3000:
            sc = 3000 / max(img.size)
            img = img.resize((round(img.width * sc), round(img.height * sc)), Image.LANCZOS)
        matched = dict(row["pairs"])
        for i, (q, truth) in enumerate(zip(g["real"], g["truth"])):
            t = top1(scanner, img, q)
            s = top1(scanner, img, matched[i]) if i in matched else None
            n += 1
            t_ok += t == truth
            s_ok += s == truth
            both += (t == truth) and (s == truth)
            per.append({"photo": path, "card": i, "truth": truth, "teacher": t, "student": s})
    rng = np.random.default_rng(0)
    diffs = np.array([(p["student"] == p["truth"]) - (p["teacher"] == p["truth"]) for p in per], float)
    photos = sorted({p["photo"] for p in per})
    by = {ph: [] for ph in photos}
    for p, d in zip(per, diffs):
        by[p["photo"]].append(d)
    boot = []
    for _ in range(1000):
        pick = [x for i in rng.integers(0, len(photos), len(photos)) for x in by[photos[i]]]
        boot.append(np.mean(pick))
    res = {"cards": n, "teacher_top1": t_ok / n, "student_top1": s_ok / n, "both": both,
           "student_minus_teacher": float(diffs.mean()), "diff_ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
           "student_only_right": int((diffs > 0).sum()), "teacher_only_right": int((diffs < 0).sum())}
    print(json.dumps(res))
    if len(sys.argv) > 4:
        json.dump({"summary": res, "cards": per}, open(sys.argv[4], "w"), indent=1)


if __name__ == "__main__":
    main()
