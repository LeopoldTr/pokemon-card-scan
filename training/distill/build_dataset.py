"""YOLO-pose datasets distilled from the teacher scan (4 corners TL,TR,BR,BL of the upright card, as the teacher gives them).
python distill/build_dataset.py -> data/distill/pool (one image per photo, long side 1280, EXIF applied) + data/distill/<variant>.txt lists + yaml.

Box rules (top-1 teacher similarity `sim`, calibrated on the 1,082 human-labelled classifieds boxes):
  human label 'card'      -> positive          human 'not_card' -> no box (negative)    excluded -> greyed out (ignore)
  pseudo (no human label): sim >= POS -> positive, sim < NEG -> no box (negative), in between -> greyed out (ignore)
Photos with cards the teacher missed are left out of train and val (their labels are incomplete)."""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import CORPUS, WORK
import json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from classifieds import load as load_classifieds, top_sim

R = WORK
D = CORPUS
OUT = R / "data/distill"
POS, NEG = 0.85, 0.75
SIDE = 1280
HARD_COPIES = 3
SYNTH_MIX = 1500


def teacher(file):
    return {Path(r["path"]).name: r for r in json.load(open(R / "teacher" / file)) if "error" not in r}


def write(name, src, boxes, masks):
    """boxes / masks: normalized quads. Returns the pool image path."""
    img_path, lbl_path = OUT / "pool/images" / f"{name}.jpg", OUT / "pool/labels" / f"{name}.txt"
    if not img_path.exists():
        im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        g = min(1.0, SIDE / max(im.size))
        if g < 1:
            im = im.resize((round(im.width * g), round(im.height * g)), Image.LANCZOS)
        if masks:
            d = ImageDraw.Draw(im)
            for q in masks:
                d.polygon([(x * im.width, y * im.height) for x, y in q], fill=(114, 114, 114))
        im.save(img_path, quality=92)
    lines = []
    for q in boxes:
        p = np.array(q, float)
        c = np.clip(p, 0, 1)
        x0, y0 = c.min(0)
        x1, y1 = c.max(0)
        if x1 - x0 < 0.005 or y1 - y0 < 0.005:
            continue
        kp = " ".join(f"{x:.5f} {y:.5f} {2 if 0 <= x <= 1 and 0 <= y <= 1 else 0}" for x, y in p)
        lines.append(f"0 {(x0 + x1) / 2:.5f} {(y0 + y1) / 2:.5f} {x1 - x0:.5f} {y1 - y0:.5f} {kp}")
    lbl_path.write_text("\n".join(lines))
    return str(img_path)


def pseudo(cards):
    boxes = [c["quad"] for c in cards if c["sim"] >= POS]
    masks = [c["quad"] for c in cards if NEG <= c["sim"] < POS]
    return boxes, masks


def duplicate(path, k):
    """Hard links of a pool image and its label under new names, so the loader sees k extra copies."""
    out = []
    p = Path(path)
    for i in range(k):
        q = p.with_name(f"{p.stem}__hard{i}.jpg")
        lq = OUT / "pool/labels" / f"{q.stem}.txt"
        if not q.exists():
            os.link(p, q)
        lq.write_text((OUT / "pool/labels" / f"{p.stem}.txt").read_text())
        out.append(str(q))
    return out


def main():
    for sub in ("pool/images", "pool/labels"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    splits = json.load(open(D / "splits/splits.json"))
    photos = {p["path"]: p for p in load_classifieds()}
    lists = {k: [] for k in ("human", "pseudo_big", "pseudo_ebay", "hard", "val")}
    stats = {"dropped_missed": 0, "pos": 0, "neg_boxes": 0, "masked": 0}
    for part in ("train", "val"):
        for path in splits["classifieds"][part]:
            p = photos[path]
            if p["missed"]:
                stats["dropped_missed"] += 1
                continue
            name = "c-" + Path(path).stem
            if p["labelled"]:
                boxes = [c["quad"] for c in p["cards"] if c["kind"] == "card"]
                masks = [c["quad"] for c in p["cards"] if c["kind"] == "excluded"]
                negs = sum(c["kind"] == "not_card" for c in p["cards"])
                img = write(name, D / path, boxes, masks)
                if part == "val":
                    lists["val"].append(img)
                    continue
                lists["human"].append(img)
                if negs or not boxes:
                    lists["hard"].append(img)
                stats["neg_boxes"] += negs
            else:
                if part == "val":
                    continue
                boxes, masks = pseudo(p["cards"])
                img = write(name, D / path, boxes, masks)
                lists["pseudo_big"].append(img)
            stats["pos"] += len(boxes)
            stats["masked"] += len(masks)
    for file, sets in (("ebay-slabs.json", ("ebay", "slabs")),):  # slabs762 stays held out entirely
        scans = teacher(file)
        for s in sets:
            for path in splits[s]["train"]:
                r = scans.get(Path(path).name)
                if r is None:
                    continue
                cards = [{"quad": c["quad"], "sim": top_sim(c)} for c in r["cards"]]
                boxes, masks = pseudo(cards)
                src = r["path"]
                img = write(f"{s}-{Path(path).stem}", src, boxes, masks)
                lists["pseudo_ebay"].append(img)
                if not boxes and not masks:
                    lists["hard"].append(img)
                stats["pos"] += len(boxes)
                stats["masked"] += len(masks)
    hard_dups = [d for img in lists["hard"] for d in duplicate(img, HARD_COPIES)]
    synth_train = sorted(str(p) for p in (R / "data/v1/images/train").glob("*.jpg"))[:SYNTH_MIX]
    variants = {
        "full": lists["human"] + lists["pseudo_big"] + lists["pseudo_ebay"] + hard_dups + synth_train,
        "no_pseudo": lists["human"] + [d for d in hard_dups if Path(d).name.startswith("c-")] + synth_train,
        "no_hard": lists["human"] + lists["pseudo_big"] + lists["pseudo_ebay"] + synth_train,
        "no_synth_mix": lists["human"] + lists["pseudo_big"] + lists["pseudo_ebay"] + hard_dups,
        "val": lists["val"],
    }
    for k, v in variants.items():
        (OUT / f"{k}.txt").write_text("\n".join(v) + "\n")
        if k != "val":
            (OUT / f"{k}.yaml").write_text(f"path: {OUT}\ntrain: {k}.txt\nval: val.txt\nkpt_shape: [4, 3]\nflip_idx: [1, 0, 3, 2]\nnames:\n  0: card\n")
    print({k: len(v) for k, v in lists.items()}, stats, {k: len(v) for k, v in variants.items()})


if __name__ == "__main__":
    main()
