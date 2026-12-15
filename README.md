# ShellSort ML

Hand-written shell-shape classifiers in pure NumPy — softmax regression,
nearest-centroid, and k-NN, all implemented from scratch (no scikit-learn)
— with a complete, reproducible pipeline: seeded data, stratified
train/test split, metrics with a confusion matrix, a documented JSON model
export with a standalone loader, tests, and CI.

> **Honesty note:** the dataset is **synthetic** (generated in code from
> hand-chosen distributions, see [DATASET_CARD.md](DATASET_CARD.md)).
> Reported accuracy shows the classifiers separate those synthetic
> distributions; it is not a claim about real shells. The value here is a
> correct, citable, end-to-end ML pipeline that measured data can drop
> into unchanged.

## Architecture

```
src/shellsort_ml/
  data.py     synthetic dataset generator, stratified split, scaler
  models.py   SoftmaxRegression / CentroidClassifier / KNNClassifier (from scratch)
  metrics.py  accuracy, per-class precision/recall/F1, confusion matrix
  export.py   JSON weights format v1 + standalone loader/predictor
  cli.py      train / evaluate / predict commands
tests/        pytest suite (data, models, metrics, export, CLI round-trip)
artifacts/    committed results from the seed-42 run (metrics, report, model)
```

Design choices, plainly:

- **From scratch on purpose.** Softmax regression is full-batch gradient
  descent with L2 regularisation and a numerically stable softmax;
  centroid and k-NN are exact implementations with deterministic
  tie-breaking. Every number in the report can be traced to code in this
  repo.
- **No leakage.** The scaler is fitted on the training split only; the
  test split is touched only for final metrics.
- **Deterministic.** One seed drives data generation, the split, and
  weight initialisation. Same seed, same metrics, byte-for-byte model.
- **JSON export instead of ONNX.** The only dependency is NumPy. The
  exported model is one affine map + softmax; the JSON format is fully
  specified in `export.py`, loads with the standard library, and converts
  trivially to ONNX (Gemm -> Softmax) if a deployment needs it. Shipping a
  hand-encoded ONNX file never validated by onnxruntime would be a claim
  this repo cannot back, so it does not make it.

## Quick start

```bash
pip install -e ".[dev]"
python -m pytest -q
python -m shellsort_ml.cli train --seed 42 --out artifacts
python -m shellsort_ml.cli evaluate --seed 42 --out artifacts
python -m shellsort_ml.cli predict --model artifacts/model.json \
    --features 180,110,95,320,6,18,0.55,35
# feature order: length_mm,width_mm,height_mm,mass_g,spiral_turns,
#                ridge_count,aperture_ratio,hue_degrees
```

## Results (seed 42, synthetic data)

See [artifacts/report.md](artifacts/report.md) and
[artifacts/metrics.json](artifacts/metrics.json) for the committed run:
per-model accuracy and macro F1, per-class precision/recall/F1, and the
softmax confusion matrix on the held-out test split (300 samples).

## Limitations

Synthetic data (see the dataset card), tabular features only (no images),
and a linear model will underfit genuinely overlapping real classes. The
next honest step is measured shell features through the same pipeline.

## License

MIT — see [LICENSE](LICENSE).
