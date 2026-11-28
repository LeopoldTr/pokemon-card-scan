# Training and evaluation code

The scripts that produced `results/`: distillation of the CardCorpus QuadDet into YOLO-pose students, ONNX export, int8 quantisation, scoring and timing. They are the original scripts with machine paths turned into environment variables (`distill/paths.py`); they read the private working corpus layout (`readings/`, `classifieds/review/`, `splits/splits.json`, teacher scans), so they document the recipe rather than run out of the box. Python 3.12, `requirements.txt` lists the versions of the original run.

| Variable | Default | Meaning |
|---|---|---|
| `WORK_DIR` | `training/work` | `data/`, `runs/`, `models/distill/`, `results/`, `teacher/` |
| `CORPUS_DIR` | `~/pokemon-datasets` | the labelled photo corpus |
| `CARDCORPUS_REPO`, `CARDCORPUS_WEIGHTS` | `~/cardcorpus-scanner/{repo,weights}` | CardCorpus code checkout and Hub weights |
| `EMBEDDER_DIR`, `SCANBENCH_DSN`, `API_URL` | unset | only for `e2e.py` / `e2e_full.py` (our private embedder and reference index) |

Recipe of the shipped model (`distill/queue.sh`):

1. `scripts/synth.py`: 7,000 synthetic card-on-background images (4 corner keypoints), then `yolo11n-pose.pt` trained 10 epochs on them (`synth-n`).
2. `teacher_scan.py` runs the teacher on the eBay and slab photos; `distill/build_dataset.py` builds the training list from the teacher's boxes (similarity >= 0.85 positive, < 0.75 negative, in between masked), human-reviewed classifieds boxes, hard negatives repeated 3x and 1,500 synthetic images: 2,931 images.
3. `distill/train.py data/distill/full.yaml ft-n640 25 runs/synth-n/weights/last.pt 640`: 25 epochs, batch 16, optimizer `auto`, cosine LR, rotation up to 180 degrees, photometric augmentations (`augdomain.py`), seed 0, on an Apple M4 Pro (MPS).
4. `distill/eval_run.sh ft-n640 640`: export (`export.py`, opset 17), int8 (`quantize.py`, static QDQ, 200 classifieds train photos, detection head left in float), score (`score.py`, threshold picked on classifieds val).
5. `distill/timing.py <threads> name=model.onnx ...`: CPU latency.

Not included: the refiner experiments (`refine*.py`), the Kaggle YOLO26n sweep, the synthetic generator's card pictures and textures.
