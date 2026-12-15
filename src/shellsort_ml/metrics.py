"""Classification metrics from scratch (no sklearn)."""
from __future__ import annotations
import numpy as np

def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm

def classification_metrics(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred, len(class_names))
    per_class = {}
    for i, name in enumerate(class_names):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": round(float(precision), 4),
                           "recall": round(float(recall), 4),
                           "f1": round(float(f1), 4), "support": int(cm[i, :].sum())}
    macro = {m: round(float(np.mean([per_class[c][m] for c in class_names])), 4)
             for m in ("precision", "recall", "f1")}
    return {"accuracy": round(float(np.mean(y_true == y_pred)), 4),
            "macro_precision": macro["precision"], "macro_recall": macro["recall"],
            "macro_f1": macro["f1"], "per_class": per_class,
            "confusion_matrix": cm.tolist(), "class_names": list(class_names)}

def render_confusion_markdown(cm, class_names):
    lines = ["| true \\ pred | " + " | ".join(class_names) + " |",
             "|---|" + "---|" * len(class_names)]
    for name, row in zip(class_names, cm):
        lines.append(f"| {name} | " + " | ".join(str(int(v)) for v in row) + " |")
    return "\n".join(lines)
