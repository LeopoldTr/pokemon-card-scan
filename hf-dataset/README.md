---
license: cc-by-nc-4.0
pretty_name: Pokémon card photos
language:
  - en
  - fr
  - de
  - nl
  - it
  - ja
size_categories:
  - 1K<n<10K
task_categories:
  - object-detection
  - image-classification
tags:
  - pokemon
  - trading-cards
  - card-detection
  - keypoints
  - graded-cards
  - slabs
configs:
  - config_name: eval-ebay
    data_dir: data/eval-ebay
  - config_name: slabs
    data_dir: data/slabs
  - config_name: classifieds
    data_dir: data/classifieds
  - config_name: splits
    data_files: data/splits/splits.jsonl
---

# Pokémon card photos

2,462 real-world photos of Pokémon cards, to evaluate card detection and identification: eBay listings (raw and graded), graded slabs, and classified ads from Marktplaats, Kleinanzeigen and Subito. Companion of the detector [LeoTri/pokemon-card-detector](https://huggingface.co/LeoTri/pokemon-card-detector); code, splits protocol and results: https://github.com/LeopoldTr/pokemon-card-scan.

Inspired by and built on [CardCorpus](https://pokemon.cardcorpus.com): card boxes are the output of their QuadDet detector (reviewed by hand on classifieds), and card identification relied on their scanner pipeline. Card ids are [TCGdex](https://tcgdex.dev) ids.

## Subsets

| Config | Photos | Train / test (val) | What |
|---|---|---|---|
| `eval-ebay` | 700 (715 listings, 15 photos listed twice) | 494 / 206 | eBay photos (long side up to 1600 px): 410 not graded, 290 graded, 17 lots (no card label) |
| `slabs` | 762 | 532 / 229 (1 in neither) | graded slabs, ACE / BGS / CCC / CGC / Collect Aura / PCA / SGC / TAG |
| `classifieds` | 1,000 | 550 / 299 (151 val) | first photo of an ad: Marktplaats 400, Kleinanzeigen 350, Subito 250 |
| `splits` | 2,461 rows | | the fixed seeded splits (seed 0), one row per photo and protocol |

Total: 975 MiB (1,017 MB) of JPEG (quality 92).

## Fields

Common: `file_name`, `split` (`train`, `val`, `test`, or `none`), `source_site`, `image_url` (the original image URL), `listing_title`.

- `eval-ebay`: `listing_card_id` (language-prefixed id from the listing, e.g. `fr:swsh11-198`), `graded`, `lot`, `card_id` and `language` (the label: language read from the card text, card when the listing and the scan agree, else reviewed by eye; `label_source`, `language_source` say which), `grader`, `grade` (slabs only), `teacher_cards`.
- `slabs`: `listing_url`, `grader`, `grade`, `label_source` (grade agreed between title and label, or reviewed), `lot`, `teacher_cards`.
- `classifieds`: `ad_id`, `listing_url`, `cards` (one entry per card found by the teacher), `labelled` (false when more than 6 cards were found: not reviewed), `reviewed`, `missed_cards` (real cards the teacher did not box, counted by the review).
- `quad`: 4 corners TL, TR, BR, BL of the upright card, normalised to [0, 1] on the width and height of the image as stored. `similarity`: top-5 maximum of the teacher's matcher, used to keep, ignore or drop a teacher box (>= 0.85 keep, 0.75 to 0.85 ignore, below: not a card).
- `cards[].kind` in `classifieds`: `card` (a real card front, with `card_id`), `not_card` (card back, box, sleeve, merged cards), `excluded` (a card with no usable id, e.g. fan art), `unlabelled`.
- `teacher_cards` (`eval-ebay`, `slabs`): the teacher's boxes with `quad` and `similarity`; these are the reference boxes of the detection metrics there.

Counts in `classifieds`: 958 `card`, 124 `not_card`, 74 `excluded`, 3,574 `unlabelled` boxes (799 of 1,000 photos have at most 6 boxes and are labelled).

## How the labels were made

1. Photos scraped: eBay listing photos and slab listings, and the first photo of each classified ad (largest size served).
2. Every photo was scanned by the CardCorpus pipeline plus our OCR (boxes, top-3 candidate prints).
3. `eval-ebay` card ids: the listing's card when it agrees with the scan, language from the printed text; 40 photos where they disagree were reviewed by eye. `slabs`: grader and grade from the title and the label text, reviewed where they disagree.
4. `classifieds`: each detected card was checked against its candidates from contact sheets, by AI reviewers following a written brief (`A`/`B`/`C`/`other`/`not_card`/`unreadable`, plus cards missed). No inter-annotator agreement was measured; expect some label noise, in particular on near-identical reprints.

## Privacy and rights

EXIF, GPS, XMP and comments were stripped from every image (`build.py` checks the JPEG headers). Images are stored upright. Seller names, contact details, cookies and sessions were not collected. Photos may still show hands, rooms or sleeves; if you see personal data, open an issue.

The photos belong to their original sellers and the card artwork is © Nintendo / Creatures / GAME FREAK / The Pokémon Company (and Wizards of the Coast for older cards). Shared under CC BY-NC 4.0 for non-commercial research only; see `LICENSE-DATASET` in the GitHub repository. Takedown: open an issue at https://github.com/LeopoldTr/pokemon-card-scan/issues with the file name, it is dropped from the next release.

## Rebuild

`python build.py --source <private corpus> --teacher <teacher scans> --out data` (needs Pillow).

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
