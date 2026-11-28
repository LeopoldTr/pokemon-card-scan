"""Detection metrics against the human-labelled classifieds boxes (or teacher boxes on eBay/slabs), with photo bootstrap CIs.

Ground truth per photo: real boxes, ignore boxes (excluded cards; on eBay/slabs teacher boxes with 0.75 <= sim < 0.85) and
`missed` (real cards no teacher box covers). A predicted quad is TP when its IoU with an unmatched real box is >= 0.5 (greedy by
score), ignored when it overlaps an ignore box at IoU >= 0.5, FP otherwise. `recall` = TP / real teacher-found cards (F1 uses it), `recall_all` = TP / (real + missed).
Corner error: mean distance of the 4 corners to the matched box, in px with the photo's long side at 1600, over the best of the
4 cyclic orders (the embedder re-sorts corners itself) and, as `corner_ordered`, in the predicted order."""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import CORPUS, WORK
import json, sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from classifieds import load as load_classifieds, top_sim

D = CORPUS
R = WORK
POS, NEG = 0.85, 0.75


def ground_truth(subset, part):
    """{photo abs path: {"real": [quad norm], "ignore": [...], "not_card": [...], "missed": n, "teacher": [(score, quad norm, kind)]}}"""
    splits = json.load(open(D / "splits/splits.json"))
    gt = {}
    if subset == "classifieds":
        photos = {p["path"]: p for p in load_classifieds()}
        for path in splits["classifieds"][part]:
            p = photos[path]
            if not p["labelled"]:
                continue
            gt[str(D / path)] = {
                "real": [c["quad"] for c in p["cards"] if c["kind"] == "card"],
                "truth": [c["truth"] for c in p["cards"] if c["kind"] == "card"],
                "ignore": [c["quad"] for c in p["cards"] if c["kind"] == "excluded"],
                "not_card": [c["quad"] for c in p["cards"] if c["kind"] == "not_card"],
                "missed": p["missed"] or 0,
                "teacher": [(c["sim"], c["quad"]) for c in p["cards"]],
            }
        return gt
    file = "slabs762.json" if subset == "slabs762" else "ebay-slabs.json"
    scans = {Path(r["path"]).name: r for r in json.load(open(R / "teacher" / file)) if "error" not in r}
    for path in splits[subset][part]:
        r = scans.get(Path(path).name)
        if r is None:
            continue
        cards = [(top_sim(c), c["quad"]) for c in r["cards"]]
        gt[r["path"]] = {"real": [q for s, q in cards if s >= POS], "ignore": [q for s, q in cards if NEG <= s < POS],
                         "not_card": [q for s, q in cards if s < NEG], "missed": 0, "teacher": cards}
    return gt


def photo_size(path, cache={}):
    if path not in cache:
        from PIL import Image, ImageOps
        im = ImageOps.exif_transpose(Image.open(path))
        cache[path] = im.size
    return cache[path]


def iou(a, b):
    a, b = np.float32(a), np.float32(b)
    try:
        inter, _ = cv2.intersectConvexConvex(cv2.convexHull(a), cv2.convexHull(b))
    except cv2.error:
        return 0.0
    u = cv2.contourArea(cv2.convexHull(a)) + cv2.contourArea(cv2.convexHull(b)) - inter
    return float(inter / u) if u > 0 else 0.0


def corner_err(pred, true):
    p, t = np.array(pred), np.array(true)
    rolls = [np.linalg.norm(np.roll(p, -k, 0) - t, axis=1).mean() for k in range(4)]
    return min(rolls), rolls[0]


def score_photo(preds, g, size):
    """preds: [(score, quad norm)] -> counts and corner errors for one photo."""
    W, H = size
    s = 1600 / max(W, H)
    px = lambda q: [[x * W * s, y * H * s] for x, y in q]
    real = [px(q) for q in g["real"]]
    ign = [px(q) for q in g["ignore"]]
    used = [False] * len(real)
    tp = fp = 0
    errs, pairs = [], []
    for score, q in sorted(preds, key=lambda d: -d[0]):
        qq = px(q)
        best, bi = 0.0, -1
        for i, r in enumerate(real):
            if not used[i]:
                v = iou(qq, r)
                if v > best:
                    best, bi = v, i
        if best >= 0.5:
            used[bi] = True
            tp += 1
            errs.append(corner_err(qq, real[bi]))
            pairs.append((bi, q))
        elif any(iou(qq, r) >= 0.5 for r in ign):
            continue
        else:
            fp += 1
    return {"tp": tp, "fp": fp, "real": len(real), "missed": g["missed"], "errs": errs, "pairs": pairs}


def summary(rows, boot=1000, seed=0):
    def agg(rs):
        tp = sum(r["tp"] for r in rs)
        fp = sum(r["fp"] for r in rs)
        n = sum(r["real"] + r["missed"] for r in rs)
        nl = sum(r["real"] for r in rs)
        p = tp / (tp + fp) if tp + fp else 1.0
        rc = tp / n if n else 1.0
        rl = tp / nl if nl else 1.0
        f1 = 2 * p * rl / (p + rl) if p + rl else 0.0
        return p, rc, f1, fp, rl
    p, rc, f1, fp, rl = agg(rows)
    rng = np.random.default_rng(seed)
    bs = np.array([agg([rows[i] for i in rng.integers(0, len(rows), len(rows))]) for _ in range(boot)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    e = np.array([x for r in rows for x in r["errs"]]) if any(r["errs"] for r in rows) else np.zeros((0, 2))
    return {"photos": len(rows), "tp": sum(r["tp"] for r in rows), "fp": fp, "real": sum(r["real"] for r in rows),
            "missed": sum(r["missed"] for r in rows), "precision": p, "recall_all": rc, "recall": rl, "f1": f1,
            "precision_ci": [lo[0], hi[0]], "recall_all_ci": [lo[1], hi[1]], "recall_ci": [lo[4], hi[4]], "f1_ci": [lo[2], hi[2]], "fp_ci": [lo[3], hi[3]],
            "corner_px_mean": float(e[:, 0].mean()) if len(e) else None, "corner_px_median": float(np.median(e[:, 0])) if len(e) else None,
            "corner_px_p90": float(np.percentile(e[:, 0], 90)) if len(e) else None,
            "corner_ordered_mean": float(e[:, 1].mean()) if len(e) else None}


def evaluate(preds, gt, conf):
    """preds: {photo: [(score, quad norm)]} at a low threshold; keeps score >= conf."""
    rows = [score_photo([d for d in preds.get(p, []) if d[0] >= conf], g, photo_size(p)) for p, g in gt.items()]
    return summary(rows), rows


def teacher_preds(gt, human=True):
    """The teacher's own boxes as predictions (score 1)."""
    return {p: [(1.0, q) for _, q in g["teacher"]] for p, g in gt.items()}


def best_threshold(preds, gt, fp_budget, grid=np.arange(0.1, 0.951, 0.025)):
    """The lowest threshold whose false positives on this (val) split stay within fp_budget: as much recall as the
    false-positive goal (half the teacher's) allows. Falls back to the best F1 when no threshold meets it."""
    res = [(float(t), evaluate(preds, gt, t)[0]) for t in grid]
    ok = [r for r in res if r[1]["fp"] <= fp_budget]
    return ok[0] if ok else max(res, key=lambda r: (r[1]["f1"], r[0]))
