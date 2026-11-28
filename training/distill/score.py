"""python distill/score.py <name> <model.onnx | quaddet | teacher>: threshold picked on classifieds val (lowest with at most half the teacher's val false positives), then test metrics on
classifieds, ebay, slabs and slabs762 test splits -> results/<name>.json (predictions cached in results/preds/)."""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import WORK
import json, os, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import best_threshold, evaluate, ground_truth, teacher_preds

R = WORK
name, model = sys.argv[1], sys.argv[2]
(R / "results/preds").mkdir(parents=True, exist_ok=True)
SETS = [("classifieds", "val"), ("classifieds", "test"), ("ebay", "test"), ("slabs", "test"), ("slabs762", "test"), ("slabs762", "train")]


def preds_for(subset, part):
    gt = ground_truth(subset, part)
    if model == "teacher":
        return teacher_preds(gt), gt
    f = R / f"results/preds/{name}-{subset}-{part}.json"
    if not f.exists():
        subprocess.run([sys.executable, str(R / "distill/predict.py"), model, subset, part, str(f)], check=True)
    return {p: [tuple(d) for d in v] for p, v in json.load(open(f)).items()}, gt


out = {"name": name, "model": model}
pv, gv = preds_for("classifieds", "val")
teacher_val_fp = evaluate(teacher_preds(gv), gv, 0.5)[0]["fp"]
conf, val = (0.5, evaluate(pv, gv, 0.5)[0]) if model == "teacher" else best_threshold(pv, gv, teacher_val_fp // 2)
out["conf"], out["val"] = conf, val
for subset, part in SETS[1:]:
    p, g = preds_for(subset, part)
    out[f"{subset}-{part}"] = evaluate(p, g, conf)[0]
json.dump(out, open(R / f"results/{name}.json", "w"), indent=1, default=float)
c = out["classifieds-test"]
print(f"{name} conf={conf:.3f} test P={c['precision']:.3f} R={c['recall']:.3f} Rall={c['recall_all']:.3f} FP={c['fp']} corner={c['corner_px_mean']}")
