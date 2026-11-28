"""python distill/report.py <name>...: one line per scored model (results/<name>.json): threshold, classifieds test P/R/F1 with CIs, FP,
corner error, and recall/FP on the eBay, slab and slabs762 test splits."""
import json, sys

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import WORK
R = str(WORK / "results")
ci = lambda c, k: f"{c[k]:.3f} [{c[k + '_ci'][0]:.3f}-{c[k + '_ci'][1]:.3f}]"
print("name | conf | P | R (teacher cards) | R all | F1 | FP [CI] | corner med/mean/p90 | ebay R/FP | slabs R/FP | slabs762 R/FP")
for n in sys.argv[1:]:
    r = json.load(open(f"{R}/{n}.json"))
    c = r["classifieds-test"]
    cm = "-" if c["corner_px_median"] is None else f"{c['corner_px_median']:.1f}/{c['corner_px_mean']:.1f}/{c['corner_px_p90']:.1f}"
    o = " | ".join(f"{r[k]['recall']:.3f}/{r[k]['fp']}" for k in ("ebay-test", "slabs-test", "slabs762-test"))
    print(f"{n} | {r['conf']:.3f} | {ci(c, 'precision')} | {ci(c, 'recall')} | {ci(c, 'recall_all')} | {ci(c, 'f1')} | {c['fp']} [{c['fp_ci'][0]:.0f}-{c['fp_ci'][1]:.0f}] | {cm} | {o}")
