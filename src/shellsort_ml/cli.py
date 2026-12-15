"""CLI: train / evaluate / predict.

  python -m shellsort_ml.cli train    [--seed 42] [--out artifacts]
  python -m shellsort_ml.cli evaluate [--seed 42] [--out artifacts]
  python -m shellsort_ml.cli predict  --model artifacts/model.json \
      --features 180,110,95,320,6,18,0.55,35
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
from .data import CLASS_NAMES, FEATURE_NAMES, StandardScaler, generate_dataset, stratified_split
from .export import JsonSoftmaxModel, export_softmax_json
from .metrics import classification_metrics, render_confusion_markdown
from .models import CentroidClassifier, KNNClassifier, SoftmaxRegression

def _pipeline(seed):
    X, y = generate_dataset(seed=seed)
    X_tr, X_te, y_tr, y_te = stratified_split(X, y, seed=seed)
    scaler = StandardScaler().fit(X_tr)
    return scaler, scaler.transform(X_tr), scaler.transform(X_te), y_tr, y_te

def train(seed=42, out="artifacts"):
    scaler, X_tr, X_te, y_tr, y_te = _pipeline(seed)
    models = {"softmax_regression": SoftmaxRegression(seed=seed),
              "centroid": CentroidClassifier(), "knn_k5": KNNClassifier(k=5)}
    results = {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        results[name] = classification_metrics(y_te, model.predict(X_te), CLASS_NAMES)
    os.makedirs(out, exist_ok=True)
    export_softmax_json(models["softmax_regression"], scaler, CLASS_NAMES, FEATURE_NAMES,
                        os.path.join(out, "model.json"),
                        trained_on=f"synthetic dataset, seed={seed} (see DATASET_CARD.md)")
    report = {"seed": seed, "dataset": "synthetic (see DATASET_CARD.md)",
              "n_train": int(len(y_tr)), "n_test": int(len(y_te)), "models": results}
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    best = results["softmax_regression"]
    md = ["# Evaluation report", "",
          f"Synthetic dataset, seed {seed}; train {len(y_tr)} / test {len(y_te)} "
          "(stratified). Synthetic accuracy does not imply real-shell accuracy.", "",
          "| model | accuracy | macro F1 |", "|---|---|---|"]
    for name, r in results.items():
        md.append(f"| {name} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} |")
    md += ["", "## Softmax regression confusion matrix", "",
           render_confusion_markdown(best["confusion_matrix"], CLASS_NAMES), ""]
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    for name, r in results.items():
        print(f"{name}: accuracy={r['accuracy']:.4f} macro_f1={r['macro_f1']:.4f}")
    print(f"artifacts written to {out}/ (model.json, metrics.json, report.md)")
    return report

def evaluate(seed=42, out="artifacts"):
    path = os.path.join(out, "model.json")
    if not os.path.exists(path):
        print("no exported model found; run train first", file=sys.stderr); return 1
    model = JsonSoftmaxModel.load(path)
    X, y = generate_dataset(seed=seed)
    _, X_te, _, y_te = stratified_split(X, y, seed=seed)
    r = classification_metrics(y_te, model.predict(X_te), CLASS_NAMES)
    print(f"exported model: accuracy={r['accuracy']:.4f} macro_f1={r['macro_f1']:.4f}")
    print(render_confusion_markdown(r["confusion_matrix"], CLASS_NAMES))
    return 0

def predict(model_path, features):
    model = JsonSoftmaxModel.load(model_path)
    values = [float(v) for v in features.split(",")]
    proba = model.predict_proba(np.array(values))[0]
    order = np.argsort(-proba)
    for i in order:
        print(f"{model.class_names[i]}: {proba[i]:.4f}")
    print(f"prediction: {model.class_names[int(order[0])]}")
    return 0

def main(argv=None):
    p = argparse.ArgumentParser(prog="shellsort-ml")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate"):
        s = sub.add_parser(name); s.add_argument("--seed", type=int, default=42)
        s.add_argument("--out", default="artifacts")
    s = sub.add_parser("predict")
    s.add_argument("--model", default="artifacts/model.json")
    s.add_argument("--features", required=True,
                   help="comma-separated, order: " + ",".join(FEATURE_NAMES))
    a = p.parse_args(argv)
    if a.command == "train": train(seed=a.seed, out=a.out); return 0
    if a.command == "evaluate": return evaluate(seed=a.seed, out=a.out)
    return predict(a.model, a.features)

if __name__ == "__main__":
    raise SystemExit(main())
