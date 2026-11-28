"""Assembles the Hugging Face dataset from the private working corpus.

python build.py --source ~/Code/pokemon-datasets --teacher ~/Code/_sources/card-detector/teacher [--out data]

Writes <out>/{eval-ebay,slabs,classifieds}/ (EXIF-free JPEGs + metadata.jsonl) and <out>/splits/splits.jsonl.
Every image is rotated upright (EXIF orientation applied, so the quads match the pixels) and re-saved
without EXIF, GPS, XMP or comments; only the ICC colour profile is kept. Seller names, cookies and sessions
are never read: only the fields listed in the row builders below are copied.
"""
import argparse
import glob
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

QUALITY = 92


def load(path):
    return json.load(open(path))


def clean_image(job):
    src, dst = job
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"icc_profile": im.info["icc_profile"]} if im.info.get("icc_profile") else {}
    im.save(dst, "JPEG", quality=QUALITY, optimize=True, comment=b"", **kwargs)
    return im.size


def metadata_segments(path):
    """Markers of the JPEG header that can carry metadata: APP1 (EXIF, XMP), APP13 (IPTC), COM."""
    b = Path(path).read_bytes()
    found, i = [], 2
    while i + 4 <= len(b) and b[i] == 0xFF and b[i + 1] != 0xDA:
        m = b[i + 1]
        if m in (0xE1, 0xED, 0xFE):
            found.append(hex(m))
        i += 2 + int.from_bytes(b[i + 2 : i + 4], "big")
    return found


def teacher_cards(scan):
    if scan is None:
        return None
    return [{"quad": c["quad"], "similarity": max((t["similarity"] for t in c["top"][:5]), default=0.0)} for c in scan["cards"]]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def split_lookup(splits, key):
    return {p: part for part, paths in splits[key].items() for p in paths}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    D, T, out = Path(a.source).expanduser(), Path(a.teacher).expanduser(), Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    splits = load(D / "splits/splits.json")
    scans = {}
    for f in ("ebay-slabs.json", "slabs762.json"):
        for r in load(T / f):
            if "error" not in r:
                scans[Path(r["path"]).name] = r
    jobs, counts = [], {}

    # eval-ebay: the 715 listing rows of eval-1600.json (700 distinct photos), labels from eval/labels.json, slab fields from slabs/labels.json
    labels = {l["path"]: l for l in load(D / "eval/labels.json")}
    slab_labels = {l["path"]: l for l in load(D / "slabs/labels.json") if l["path"].startswith("eval/")}
    part = {**split_lookup(splits, "slabs"), **split_lookup(splits, "ebay")}
    rows, seen = [], set()
    for e in load(D / "eval/eval-1600.json"):
        if e["path"] in seen:
            continue
        seen.add(e["path"])
        name = Path(e["path"]).name
        lab, slab = labels.get(e["path"]), slab_labels.get(e["path"])
        jobs.append((D / e["path"], out / "eval-ebay" / name))
        rows.append({
            "file_name": name, "split": part.get(e["path"], "none"), "source_site": "ebay", "image_url": e["url"],
            "listing_title": e["title"], "listing_card_id": e["card_id"], "graded": e["graded"], "lot": e["lot"],
            "card_id": lab["card"] if lab else None, "language": lab["language"] if lab else None,
            "label_source": lab["cardSource"] if lab else None, "language_source": lab["languageSource"] if lab else None,
            "grader": slab.get("grader") if slab else None, "grade": slab.get("grade") if slab else None,
            "teacher_cards": teacher_cards(scans.get(name)),
        })
    write_jsonl(out / "eval-ebay/metadata.jsonl", rows)
    counts["eval-ebay"] = len(rows)

    # slabs: slabs/slabs.json (762 graded-card listings, 8 graders)
    slab_meta = {l["path"]: l for l in load(D / "slabs/labels.json") if l["path"].startswith("slabs/")}
    part = split_lookup(splits, "slabs762")
    rows = []
    for s in load(D / "slabs/slabs.json"):
        rel = s["path"].removeprefix("slabs/")
        lab = slab_meta.get(s["path"], {})
        jobs.append((D / s["path"], out / "slabs" / rel))
        rows.append({
            "file_name": rel, "split": part.get(s["path"], "none"), "source_site": "ebay", "listing_url": s["listing"],
            "image_url": s["image"], "listing_title": s["title"], "grader": lab.get("grader", s["grader"]), "grade": lab.get("grade"),
            "label_source": lab.get("source"), "lot": lab.get("lot"), "teacher_cards": teacher_cards(scans.get(Path(s["path"]).name)),
        })
    write_jsonl(out / "slabs/metadata.jsonl", rows)
    counts["slabs"] = len(rows)

    # classifieds: 1000 first photos of Marktplaats / Kleinanzeigen / Subito ads; one box per card the teacher found, reviewed card by card
    truth = {l["id"]: l["truth"] for l in load(D / "classifieds/review/labels.json")}
    excluded = {e["id"] for e in load(D / "classifieds/review/excluded.json")}
    missed, reviewed = {}, set()
    for f in sorted(glob.glob(str(D / "classifieds/review/verdicts/batch-*.json"))):
        for v in load(f):
            missed[v["photo"]] = v["missed"]
            reviewed.add(v["photo"])
    for v in load(D / "classifieds/review/verdicts/empty-photos.json"):
        missed[v["photo"]] = missed.get(v["photo"], 0) + v["cards"] + v.get("slabs", 0)
        reviewed.add(v["photo"])
    scan = {r["path"]: r for r in load(D / "readings/classifieds-scan.json")}
    part = split_lookup(splits, "classifieds")
    rows = []
    for ad in load(D / "classifieds/ads.json"):
        cards = []
        for k, c in enumerate(scan.get(ad["path"], {}).get("cards", []), 1):
            cid = f"{ad['path']}#{k}"
            t = truth.get(cid)
            kind = "excluded" if cid in excluded else "not_card" if t == "not_card" else "card" if t else "unlabelled"
            cards.append({"quad": c["quad"], "kind": kind, "card_id": t if kind == "card" else None,
                          "similarity": max((x["similarity"] for x in c["top"][:5]), default=0.0)})
        name = Path(ad["path"]).name
        jobs.append((D / ad["path"], out / "classifieds" / name))
        rows.append({
            "file_name": name, "split": part.get(ad["path"], "none"), "source_site": ad["site"], "ad_id": ad["id"],
            "listing_title": ad["title"], "listing_url": ad["url"], "image_url": ad["image"],
            "labelled": len(cards) <= 6, "reviewed": ad["path"] in reviewed, "missed_cards": missed.get(ad["path"]), "cards": cards,
        })
    write_jsonl(out / "classifieds/metadata.jsonl", rows)
    counts["classifieds"] = len(rows)

    # splits: the fixed seeded splits, one row per photo
    rows = []
    for key, subset in (("ebay", "eval-ebay"), ("slabs", "eval-ebay"), ("slabs762", "slabs"), ("classifieds", "classifieds")):
        for p, name in split_lookup(splits, key).items():
            rel = Path(p).name if subset != "slabs" else p.removeprefix("slabs/")
            rows.append({"subset": subset, "protocol": key, "split": name, "file_name": rel})
    write_jsonl(out / "splits/splits.jsonl", rows)

    with ProcessPoolExecutor() as pool:
        sizes = list(pool.map(clean_image, jobs, chunksize=16))
    for _, dst in jobs:
        assert not metadata_segments(dst), (dst, metadata_segments(dst))
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    json.dump({"images": len(jobs), "rows": counts, "bytes": total, "jpeg_quality": QUALITY}, open(out / "manifest.json", "w"), indent=1)
    print(len(jobs), "images", counts, f"{total / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
