# pokemon-card-scan

A small, fast Pokémon card detector (YOLO11n-pose, 4 corners per card) distilled from the CardCorpus QuadDet detector, and a labelled set of 2,462 real-world card photos (eBay listings, graded slabs, classified ads in NL/DE/IT) to evaluate card scanners.

> Inspired by and built on [CardCorpus](https://pokemon.cardcorpus.com). Their QuadDet is the teacher of this detector, and the full scan pipeline we measure against is theirs. See [Built on CardCorpus](#built-on-cardcorpus).

| | |
|---|---|
| Model (ONNX fp32 + int8) | [https://huggingface.co/LeoTri/pokemon-card-detector](https://huggingface.co/LeoTri/pokemon-card-detector) |
| Dataset (2,462 photos) | [https://huggingface.co/datasets/LeoTri/pokemon-card-photos](https://huggingface.co/datasets/LeoTri/pokemon-card-photos) |
| Catalogue (272,526 card pictures) | [https://huggingface.co/datasets/LeoTri/pokemon-card-catalogue](https://huggingface.co/datasets/LeoTri/pokemon-card-catalogue) |
| Write-up | [https://leopold.tripot.dev/blog/pokemon-card-scan/](https://leopold.tripot.dev/blog/pokemon-card-scan/) |

## Why

Production card scanners start by finding every card and its four corners in a photo. The CardCorpus QuadDet does it well but takes about 130 ms per photo on one CPU thread. The shipped student takes about 25 ms, finds 88 % of all cards on held-out classified-ad photos (teacher: 90 %) with fewer false positives, and the end-to-end card identification drops from 97.3 % to 95.5 % (difference not significant, see below).

## Shipped model

`ft-n640-640`: YOLO11n-pose, 640 px input, one class (`card`), 4 keypoints (TL, TR, BR, BL of the upright card). Two files in `hf-model/`: `card-detector-640-fp32.onnx` (11.0 MB, confidence threshold 0.525) and `card-detector-640-int8.onnx` (3.4 MB, static QDQ int8, threshold 0.625). Thresholds were picked on the classifieds validation split.

### Why this one

All numbers come from `results/*.json` (produced by `training/distill/score.py` and `timing.py`). Test splits are the fixed seeded splits of the dataset.

| Model | Weights | Classifieds P | Classifieds recall (all cards) | Classifieds F1 | Corner err. px | eBay F1 | Slabs F1 | 1 thread ms | 4 threads ms |
|---|---|---|---|---|---|---|---|---|---|
| CardCorpus QuadDet (teacher) (QuadDet) | fp32 | 0.898 | 0.901 | 0.946 | 0 (reference) | 0.976 | 0.995 | 131.5 | 56.4 |
| **ft-n640-640 (shipped)** (YOLO11n-pose 640) | fp32 | 0.963 | 0.882 | 0.971 | 31.4 | 0.969 | 0.963 | 24.8 | 21.0 |
| **ft-n640-640 (shipped)** (YOLO11n-pose 640) | int8 | 0.959 | 0.873 | 0.964 | 31.2 | 0.964 | 0.968 | 36.8 | 19.2 |
| ft-n640-512 (YOLO11n-pose 512) | fp32 | 0.959 | 0.864 | 0.959 | 28.5 | 0.961 | 0.984 | 17.4 | n/a |
| ft-n640-512 (YOLO11n-pose 512) | int8 | 0.962 | 0.861 | 0.959 | 31.2 | 0.957 | 0.984 | 24.8 | n/a |
| ft-n416-416 (YOLO11n-pose 416) | fp32 | 0.978 | 0.820 | 0.943 | 33.3 | 0.976 | 0.989 | 12.9 | 11.8 |
| ft-n416-416 (YOLO11n-pose 416) | int8 | 0.970 | 0.814 | 0.936 | 34.7 | 0.972 | 0.979 | 17.4 | n/a |
| k-26n640-640 (YOLO26n-pose 640) | fp32 | 0.982 | 0.830 | 0.950 | 27.6 | 0.952 | 0.962 | 27.9 | n/a |
| k-26n640-640 (YOLO26n-pose 640) | int8 | 0.971 | 0.824 | 0.942 | 31.2 | 0.930 | 0.962 | 38.9 | n/a |
| k-26n512-512 (YOLO26n-pose 512) | fp32 | 0.925 | 0.845 | 0.932 | 20.7 | 0.980 | 0.973 | 19.9 | n/a |
| k-26n512-512 (YOLO26n-pose 512) | int8 | 0.938 | 0.845 | 0.938 | 23.3 | 0.980 | 0.967 | n/a | n/a |
| k-26n416-416 (YOLO26n-pose 416) | fp32 | 0.948 | 0.793 | 0.913 | 18.8 | 0.976 | 0.962 | 13.8 | n/a |
| k-26n416-416 (YOLO26n-pose 416) | int8 | 0.951 | 0.783 | 0.908 | 20.0 | 0.951 | 0.951 | 18.3 | n/a |

- Classifieds: 239 held-out photos with human-reviewed boxes (291 cards). eBay and slabs columns: 121 and 85 held-out photos, where the reference boxes are the teacher's own (no human boxes), so they measure agreement with the teacher.
- F1 is as defined in `training/distill/evaluate.py`: recall counts only cards the teacher found, so the teacher's recall is 1.0 by construction. This is why a student can show a higher F1 than the teacher; compare the "recall (all cards)" and precision columns instead.
- Corner error: mean distance of the 4 corners to the reference box, in pixels with the photo's long side at 1600.
- Latency: CPU ONNX Runtime on an Apple M4 Pro, 60 classifieds-test photos, decode + resize + inference + decoding, median of 3 runs per photo. For `ft-n640-640` and `ft-n416-416` fp32 the 1 and 4 thread numbers come from files that name them; the other 1-thread numbers come from earlier timing files where the same models are named `n512`, `n416-int8`, etc. (names mapped by hand). int8 is slower than fp32 on one thread and slightly faster on four.

Pick: `ft-n640-640` has the best classifieds F1 (0.971), the best recall of all cards among students (0.882, teacher 0.901), and it is the only student with an end-to-end measurement. The smaller `ft-n416-416` is twice as fast but loses 6 points of recall on classifieds. The YOLO26n models have a lower corner error (about 20 px vs 31 px at 512 px) but lower recall; they were not run end to end. fp32 and int8 are both shipped because int8 is 3x smaller and within 1 point.

### End to end

Top-1 card identification on classifieds-test (291 cards), full CardCorpus pipeline (matcher, picker, verifier, number reader) with QuadDet replaced by the student's boxes: teacher 97.3 % (283/291), student 95.5 % (278/291), difference -1.7 points, 95 % CI [-4.7, +1.0] (photo bootstrap). Raw: `results/e2e-full.json`. The matcher is CardCorpus's, under its own licence, and is not redistributed here.


### Slab labels (PSA, BGS, CGC...)

Reading the label of graded slabs: RapidOCR on the strip above the card (cut from the detector's corners), then a rule-based parser of grader and grade. Measured on 1,002 slab photos of the dataset (slabs and graded eBay photos): grader and grade both right on 950 (94.8 %), grade right on 959 (95.7 %), **never a wrong grade**; the other 43 return nothing. The parser lives in the private price-estimator app and is not released here; the labels to measure your own are in the dataset.

| Grader | Right | Photos | % |
|---|---|---|---|
| PSA | 259 | 260 | 99.6 |
| BGS | 108 | 115 | 93.9 |
| CGC | 106 | 108 | 98.1 |
| PCA | 96 | 99 | 97.0 |
| CCC | 118 | 126 | 93.7 |
| TAG | 98 | 103 | 95.1 |
| ACE | 31 | 33 | 93.9 |
| Collect Aura | 105 | 123 | 85.4 |
| Others (SGC, SFG, SGS…) | 29 | 35 | 82.9 |
| **All** | **950** | **1,002** | **94.8** |

## Dataset

2,462 photos in three subsets, EXIF-free, with fixed seeded splits (`splits`), boxes, card ids ([TCGdex](https://tcgdex.dev) ids), language, grader and grade. Details and caveats in [hf-dataset/README.md](hf-dataset/README.md). Build it with `hf-dataset/build.py` from the private working corpus.

| Subset | Photos | Content |
|---|---|---|
| `eval-ebay` | 700 | eBay listing photos, 410 raw and 290 graded, 17 of them lots (no card label); card id and language labels |
| `slabs` | 762 | graded slabs from 8 graders (ACE, BGS, CCC, CGC, Collect Aura, PCA, SGC, TAG) |
| `classifieds` | 1,000 | first photo of Marktplaats / Kleinanzeigen / Subito ads; one box per card, reviewed card by card |

The reference side is a second dataset, [LeoTri/pokemon-card-catalogue](https://huggingface.co/datasets/LeoTri/pokemon-card-catalogue): 272,526 catalogue pictures (198,849 cards, 14 languages, 36.7 GB of WebP in Parquet shards) with set, number, name, rarity and edition, to match photos against. Metadata CC BY 4.0, pictures (c) their owners, research use.

## Repository layout

| Path | What |
|---|---|
| `hf-model/` | Model card, `example.py`, the two ONNX files |
| `hf-dataset/` | Dataset card and `build.py` (output in `hf-dataset/data/`, git-ignored, upload to the Hub) |
| `training/` | Distillation, evaluation, export and quantisation code, see `training/README.md` |
| `results/` | Raw metrics per model and split, timings, end-to-end summary |
| `site/` | Static project page, deployed by `.github/workflows/pages.yml` |

## Limitations

- Small test sets (239 classifieds photos, 291 cards): confidence intervals are in `results/*.json` and are wide (classifieds recall of all cards: 0.73 to 0.99 for the shipped model).
- The student learns from the teacher's boxes (pseudo-labels) plus human-reviewed classifieds boxes, so it inherits the teacher's blind spots. Cards the teacher misses are counted in "recall (all cards)" only on classifieds.
- Model selection used the same test splits as the reported numbers (13 candidates); expect a small optimistic bias.
- Card labels come from a scan with the CardCorpus pipeline plus our OCR, then review from contact sheets by AI reviewers following `classifieds/review/BRIEF.md`; no inter-annotator agreement was measured. Some photos with more than 6 detected cards are not labelled (`labelled: false`).
- The synthetic data generator (`training/scripts/synth.py`) is included, but not its inputs (card pictures and textures).
- The `training/` scripts are the code that produced the results, with paths made configurable; they read the private working corpus layout, so they are not turnkey. The `k-26n*` (YOLO26n) models were trained on Kaggle with scripts not included.

## Built on CardCorpus

This project exists because of [CardCorpus](https://pokemon.cardcorpus.com) ([code](https://github.com/cardcorpus/pokemon-card-scanner), Apache-2.0; [models](https://huggingface.co/cardcorpus/pokemon-card-scanner)). Their QuadDet detector (MobileNetV4-small backbone) is the teacher whose boxes label most of the training photos and the reference for every comparison above; their matcher (a DINOv3 fine-tune, under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)), picker and number reader do the card identification in the end-to-end measurement. Nothing from their matcher is redistributed here. We are not affiliated with CardCorpus; production use of this work still relies on their models plus our OCR on top.

Other credits: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (student architecture and training, AGPL-3.0), [TCGdex](https://tcgdex.dev) (card metadata and ids), [DINOv3](https://arxiv.org/abs/2508.10104) (Siméoni et al., 2025).

## Licences

| Part | Licence |
|---|---|
| Code (`hf-dataset/build.py`, `hf-model/example.py`, `site/`) | Apache-2.0, `LICENSE` |
| Training code (`training/`) | AGPL-3.0, `training/LICENSE`, since it builds on Ultralytics (AGPL-3.0) |
| Model weights (`hf-model/*.onnx`) | AGPL-3.0, `LICENSE-MODEL`. They are derived from Ultralytics YOLO11 pose weights, which are AGPL-3.0. |
| Dataset (`hf-dataset/data/`) | CC BY-NC 4.0, `LICENSE-DATASET`, with the notice below |


Dataset notice: the photos belong to their original sellers and the card artwork is © Nintendo / Creatures / GAME FREAK / The Pokémon Company (and Wizards of the Coast for older cards). They are shared for non-commercial research use only. Pokémon and character names are trademarks of their owners; this project is not affiliated with or endorsed by them. To have a photo removed, open an issue on https://github.com/LeopoldTr/pokemon-card-scan/issues with the file name; it will be dropped from the next release.

## Citation

```bibtex
@misc{tripot2026pokemoncardscan,
  author       = {Tripot, L{\'e}opold},
  title        = {pokemon-card-scan: a small corner detector and a labelled photo set for Pok{\'e}mon cards},
  year         = {2026},
  howpublished = {\url{https://github.com/LeopoldTr/pokemon-card-scan}},
  note         = {Distilled from the CardCorpus QuadDet detector}
}
```

Please also cite CardCorpus (see `CITATION.cff`).
