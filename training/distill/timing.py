"""python distill/timing.py <threads> <name=model.onnx|quaddet|quaddet-torch> ...: CPU ms per photo on 60 classifieds test photos
(fixed sample), decode + resize + inference + decoding, 5 warm-up runs, every photo run 3 times (median kept)."""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import CORPUS, WORK
import json, random, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import onnxruntime as ort
from detectors import QuadDetOnnx, QuadDetTorch, YoloOnnx

R = str(WORK)
D = CORPUS
threads = int(sys.argv[1])
photos = json.load(open(D / "splits/splits.json"))["classifieds"]["test"]
photos = [str(D / p) for p in random.Random(0).sample(photos, 60)]
out = {}
for arg in sys.argv[2:]:
    name, _, model = arg.partition("=")
    opt = {}
    if name.endswith("-basic"):
        opt = {"level": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC}
    if model == "quaddet":
        det = QuadDetOnnx(f"{R}/models/distill/quaddet.onnx", threads, **opt)
    elif model == "quaddet-torch":
        det = QuadDetTorch(threads)
    else:
        det = YoloOnnx(model, threads, conf=0.25, **opt)
    for p in photos[:5]:
        det(p)
    totals, stages = [], {}
    for p in photos:
        runs = []
        for _ in range(3):
            _, t = det(p)
            runs.append(t)
        tot = statistics.median(sum(t.values()) for t in runs)
        totals.append(tot)
        for k in runs[0]:
            stages.setdefault(k, []).append(statistics.median(t[k] for t in runs))
    out[name] = {"mean": statistics.mean(totals), "median": statistics.median(totals), "p90": sorted(totals)[int(0.9 * len(totals))],
                 **{f"{k}_mean": statistics.mean(v) for k, v in stages.items()}}
    print(name, threads, {k: round(v, 1) for k, v in out[name].items()}, flush=True)
json.dump(out, open(f"{R}/results/timing-t{threads}-{'-'.join(a.split('=')[0] for a in sys.argv[2:])[:80]}.json", "w"), indent=1)
