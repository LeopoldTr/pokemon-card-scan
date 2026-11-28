"""Classifieds photos joined with their teacher scan and review: per photo the teacher cards with their label."""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import CORPUS
import glob, json

D = str(CORPUS)


def top_sim(card):
    return max((t["similarity"] for t in card["top"][:5]), default=0.0)


def load():
    scan = {r["path"]: r for r in json.load(open(f"{D}/readings/classifieds-scan.json"))}
    labels = {l["id"]: l["truth"] for l in json.load(open(f"{D}/classifieds/review/labels.json"))}
    excluded = {e["id"] for e in json.load(open(f"{D}/classifieds/review/excluded.json"))}
    missed, reviewed = {}, set()
    for f in sorted(glob.glob(f"{D}/classifieds/review/verdicts/batch-*.json")):
        for v in json.load(open(f)):
            missed[v["photo"]] = v["missed"]
            reviewed.add(v["photo"])
    for v in json.load(open(f"{D}/classifieds/review/verdicts/empty-photos.json")):
        missed[v["photo"]] = missed.get(v["photo"], 0) + v["cards"] + v.get("slabs", 0)
        reviewed.add(v["photo"])
    photos = []
    for path, r in scan.items():
        cards = []
        for k, c in enumerate(r.get("cards", []), 1):
            cid = f"{path}#{k}"
            truth = labels.get(cid)
            kind = "excluded" if cid in excluded else ("not_card" if truth == "not_card" else ("card" if truth else None))
            cards.append({"quad": c["quad"], "sim": top_sim(c), "kind": kind, "truth": truth})
        photos.append({"path": path, "cards": cards, "missed": missed.get(path), "reviewed": path in reviewed,
                       "labelled": len(cards) <= 6})
    return photos
