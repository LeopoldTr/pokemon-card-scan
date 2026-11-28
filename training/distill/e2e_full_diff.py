"""python distill/e2e_full_diff.py <teacher.json> <student.json> [photos to leave out...]: full-scan top-1, difference with a photo bootstrap CI."""
import json, sys
import numpy as np

drop = set(sys.argv[3:])
t = {(r["photo"], r["card"]): r for r in json.load(open(sys.argv[1]))["cards"] if r["photo"].split("/")[-1] not in drop}
s = {(r["photo"], r["card"]): r for r in json.load(open(sys.argv[2]))["cards"] if r["photo"].split("/")[-1] not in drop}
keys = sorted(t)
photos = sorted({k[0] for k in keys})
by = {p: [] for p in photos}
for k in keys:
    by[k[0]].append((s[k]["print"] == s[k]["truth"]) - (t[k]["print"] == t[k]["truth"]))
rng = np.random.default_rng(0)
boot = [np.mean([x for i in rng.integers(0, len(photos), len(photos)) for x in by[photos[i]]]) for _ in range(2000)]
ta = np.mean([t[k]["print"] == t[k]["truth"] for k in keys])
sa = np.mean([s[k]["print"] == s[k]["truth"] for k in keys])
print(f"cards {len(keys)} teacher {ta:.4f} student {sa:.4f} diff {sa - ta:+.4f} CI [{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}] "
      f"student-only {sum(x > 0 for v in by.values() for x in v)} teacher-only {sum(x < 0 for v in by.values() for x in v)}")
