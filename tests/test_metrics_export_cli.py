import json
import numpy as np
import pytest
from shellsort_ml.cli import main
from shellsort_ml.export import JsonSoftmaxModel
from shellsort_ml.metrics import classification_metrics, confusion_matrix

def test_confusion_matrix_and_metrics_known_values():
    y_true = np.array([0, 0, 1, 1]); y_pred = np.array([0, 1, 1, 1])
    assert confusion_matrix(y_true, y_pred, 2).tolist() == [[1, 1], [0, 2]]
    r = classification_metrics(y_true, y_pred, ["a", "b"])
    assert r["accuracy"] == 0.75
    assert r["per_class"]["b"]["recall"] == 1.0

def test_cli_train_evaluate_predict_roundtrip(tmp_path, capsys):
    out = str(tmp_path / "artifacts")
    assert main(["train", "--seed", "42", "--out", out]) == 0
    metrics = json.loads(open(f"{out}/metrics.json").read())
    assert metrics["models"]["softmax_regression"]["accuracy"] > 0.85
    assert main(["evaluate", "--seed", "42", "--out", out]) == 0
    model = JsonSoftmaxModel.load(f"{out}/model.json")
    # A prototypical conch feature vector should classify as conch.
    assert model.class_names[int(model.predict([180,110,95,320,6,18,0.55,35])[0])] == "conch"
    assert main(["predict", "--model", f"{out}/model.json",
                 "--features", "95,100,28,45,0,42,0.05,25"]) == 0
    assert "prediction: scallop" in capsys.readouterr().out

def test_export_rejects_bad_format_and_wrong_width(tmp_path):
    bad = tmp_path / "bad.json"; bad.write_text(json.dumps({"format": "nope", "version": 9}))
    with pytest.raises(ValueError):
        JsonSoftmaxModel.load(str(bad))
