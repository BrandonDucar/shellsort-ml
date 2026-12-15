# Dataset card — synthetic shell features

## Source
**Synthetic, generated in code** (`src/shellsort_ml/data.py`). Each of the
four classes (conch, scallop, clam, whelk) is a hand-chosen Gaussian
distribution over 8 plausible shell measurements: length, width, height,
mass, spiral turns, ridge count, aperture ratio, and hue. Parameters were
picked by hand to be roughly shell-like; they were **not** measured from
real shells and no real specimens, photos, or third-party data are used.

Class spreads are deliberately wide so the distributions overlap and no
model trivially scores 100% (seed-42 test accuracy is roughly 0.93-0.95).

## Size and split
- 1,200 samples by default (300 per class, balanced).
- Stratified train/test split, 75/25, seeded (`seed=42` default), so every
  run with the same seed sees identical data and identical splits.

## Limits — read this before quoting any number
- Accuracy on this dataset measures how well the classifiers separate the
  synthetic distributions. It is **not** evidence of accuracy on real
  shells, real photos, or any production sorting task.
- Real shells vary by species, age, wear, and measurement method in ways a
  Gaussian per class does not capture. Classes here are also cleaner than
  nature: e.g. scallops/clam spiral turns are near zero by construction.
- The honest use of this repo is the pipeline: data generation with
  provenance, seeded stratified evaluation, from-scratch models, metrics
  with a confusion matrix, and a documented export format. To make it a
  real classifier, replace `generate_dataset` with measured features and
  re-run; nothing else needs to change.

## Licensing
Generated data; MIT, same as the code. No personal data.
