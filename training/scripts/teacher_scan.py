"""Teacher labels: every photo of a list through the embedder's /scan, keeping quads, top similarities and timings. Resumable.
python scripts/teacher_scan.py <photos.txt> <out.json> [embedder=http://localhost:4202] [workers=3]"""
import json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
import requests

photos = [l.strip() for l in open(sys.argv[1]) if l.strip()]
out_path = sys.argv[2]
url = (sys.argv[3] if len(sys.argv) > 3 else "http://localhost:4202") + "/scan"
workers = int(sys.argv[4]) if len(sys.argv) > 4 else 3
out = json.load(open(out_path)) if os.path.exists(out_path) else []
done = {r["path"] for r in out if "error" not in r}
out = [r for r in out if "error" not in r]
lock = threading.Lock()


def save():
    tmp = out_path + ".part"
    json.dump(out, open(tmp, "w"))
    os.replace(tmp, out_path)


def scan(path):
    try:
        with open(path, "rb") as f:
            r = requests.post(url, files={"photo": (os.path.basename(path), f, "image/jpeg")}, timeout=300)
        if r.status_code != 200:
            row = {"path": path, "error": f"{r.status_code} {r.text[:200]}"}
        else:
            res = r.json()
            row = {"path": path, "timings": res.get("timings"), "cards": [
                {"quad": c["quad"], "top": [{"print": x["print"], "similarity": x["similarity"]} for x in (c["candidates"] + c.get("alternatives", []))[:10]]}
                for c in res["cards"]]}
    except Exception as e:
        row = {"path": path, "error": str(e)}
    with lock:
        out.append(row)
        if len(out) % 20 == 0:
            save()
            print(f"{len(out)}/{len(photos)}", flush=True)


with ThreadPoolExecutor(workers) as pool:
    list(pool.map(scan, [p for p in photos if p not in done]))
save()
print(f"{len(out)} photos, {sum(len(r.get('cards', [])) for r in out)} cards, {sum('error' in r for r in out)} errors")
