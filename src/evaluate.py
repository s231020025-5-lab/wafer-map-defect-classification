"""Evaluate the three trained models on the same test set.

Command line:  python -m src.evaluate --data ../wm811k_64.npz
Notebook 05 calls the same functions step by step.
"""
import argparse
import json
import shutil
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src import plots
from src.data import CLASSES, SEED, load_split, to_model_input
from src.inference import make_predictor, timed_predict
from src.inputs import looks_like_wafer
from src.train import load_config

MODEL_NAMES = ["custom_cnn", "mobilenetv2", "resnet50"]
SAMPLES_PER_CLASS = 20


def predict_all(model, maps, batch_size=256):
    """Class probabilities for every map, converted batch by batch to save memory."""
    predictor = make_predictor(model)
    return np.concatenate([predictor(tf.constant(to_model_input(maps[i:i + batch_size]))).numpy()
                           for i in range(0, len(maps), batch_size)])


def score(labels, probabilities):
    """Accuracy, per-class / macro / weighted precision, recall, F1 and confusion matrix."""
    predicted = probabilities.argmax(axis=1)
    all_labels = range(len(CLASSES))
    report = classification_report(labels, predicted, labels=all_labels, target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    accuracy = accuracy_score(labels, predicted)
    report.pop("accuracy", None)
    return {
        "accuracy": accuracy,
        "report": pd.DataFrame(report).T,
        "matrix": confusion_matrix(labels, predicted, labels=all_labels),
    }


def measure_time(model_path, maps, device, runs=200, warmup=10):
    """Mean and standard deviation in ms per image, one image at a time."""
    # Loading inside the device block puts the weights on that device too.
    with tf.device(device):
        predictor = make_predictor(keras.models.load_model(model_path, compile=False))
        for wafer in maps[:warmup]:
            timed_predict(predictor, wafer)  # the first calls include set-up time
        times = [timed_predict(predictor, wafer)[1] for wafer in maps[:runs]]
    return float(np.mean(times)), float(np.std(times))


def top_confusions(matrix, count=10):
    """The most frequent mistakes, for the error analysis."""
    rows = [{"True class": CLASSES[i], "Predicted as": CLASSES[j], "Count": int(matrix[i, j]),
             "Share of true class": round(matrix[i, j] / matrix[i].sum(), 3)}
            for i in range(len(CLASSES)) for j in range(len(CLASSES)) if i != j and matrix[i, j]]
    columns = ["True class", "Predicted as", "Count", "Share of true class"]
    return pd.DataFrame(rows, columns=columns).sort_values("Count", ascending=False).head(count)


def evaluate_model(name, data_path, project_dir):
    """Run every required measurement for one model. Returns a dict of results."""
    project_dir = Path(project_dir)
    results = project_dir / "results"
    model_path = project_dir / "models" / f"{name}.keras"
    title = load_config(project_dir / "configs" / f"{name}.json")["display_name"]
    x_val, y_val = load_split(data_path, "val")
    x_test, y_test = load_split(data_path, "test")

    model = keras.models.load_model(model_path, compile=False)
    val_macro_f1 = f1_score(y_val, predict_all(model, x_val).argmax(axis=1), average="macro")
    probabilities = predict_all(model, x_test)
    scores = score(y_test, probabilities)

    timing_maps = x_test[np.random.default_rng(SEED).permutation(len(x_test))[:200]]
    cpu_ms, cpu_std = measure_time(model_path, timing_maps, "/CPU:0")
    gpu_ms = np.nan
    if tf.config.list_physical_devices("GPU"):
        gpu_ms, _ = measure_time(model_path, timing_maps, "/GPU:0")

    scores["report"].round(4).to_csv(results / f"classification_report_{name}.csv")
    confusions = top_confusions(scores["matrix"])
    confusions.to_csv(results / f"top_confusions_{name}.csv", index=False)
    pd.DataFrame(scores["matrix"], CLASSES, CLASSES).to_csv(results / f"confusion_matrix_{name}.csv")

    figures = [
        plots.training_curves(pd.read_csv(results / f"history_{name}.csv"), title,
                              results / f"training_curves_{name}.png"),
        plots.confusion_matrices(scores["matrix"], title, results / f"confusion_matrix_{name}.png"),
        plots.correct_and_incorrect(x_test, y_test, probabilities, title,
                                    results / f"predictions_correct_incorrect_{name}.png"),
    ]

    report = scores["report"]
    row = {
        "Model": title,
        "Accuracy": scores["accuracy"],
        "Macro precision": report.loc["macro avg", "precision"],
        "Macro recall": report.loc["macro avg", "recall"],
        "Macro F1": report.loc["macro avg", "f1-score"],
        "Weighted F1": report.loc["weighted avg", "f1-score"],
        "Validation macro F1": val_macro_f1,
        "CPU ms/image": cpu_ms,
        "CPU std (ms)": cpu_std,
        "GPU ms/image": gpu_ms,
        "Size (MB)": model_path.stat().st_size / 1e6,
        "Parameters": model.count_params(),
    }
    return {"name": name, "row": row, "report": report, "confusions": confusions, "figures": figures}


def compare(evaluations, project_dir):
    """Save the comparison table (CSV and PNG) and the two comparison figures."""
    results = Path(project_dir) / "results"
    table = pd.DataFrame([e["row"] for e in evaluations])
    decimals = {column: 4 for column in table.columns if "F1" in column or column in
                ("Accuracy", "Macro precision", "Macro recall")}
    decimals.update({"CPU ms/image": 2, "CPU std (ms)": 2, "GPU ms/image": 2, "Size (MB)": 2})
    table = table.round(decimals)
    table.to_csv(results / "comparison_table.csv", index=False)
    plots.table_image(table.assign(Parameters=table["Parameters"].map("{:,}".format)),
                      results / "comparison_table.png")
    f1 = pd.DataFrame({e["row"]["Model"]: e["report"].loc[CLASSES, "f1-score"] for e in evaluations}).T
    plots.per_class_f1(f1, results / "per_class_f1.png")
    plots.trade_off(table, results / "trade_off.png")
    return table


def suggest_model(evaluations, tolerance=0.01):
    """Fastest CPU model among those within `tolerance` of the best validation macro-F1.

    Validation scores are used so that the test set plays no part in the choice
    and its scores stay an honest estimate.
    """
    best = max(e["row"]["Validation macro F1"] for e in evaluations)
    good_enough = [e for e in evaluations if e["row"]["Validation macro F1"] >= best - tolerance]
    return min(good_enough, key=lambda e: e["row"]["CPU ms/image"])["name"]


def export_for_dashboard(name, evaluations, data_path, project_dir):
    """Copy the chosen model and a small set of unseen test wafers for the dashboard."""
    project_dir = Path(project_dir)
    row = next(e["row"] for e in evaluations if e["name"] == name)
    shutil.copy(project_dir / "models" / f"{name}.keras", project_dir / "models" / "best_model.keras")
    info = {"name": name, "display_name": row["Model"], "test_accuracy": round(row["Accuracy"], 4),
            "test_macro_f1": round(row["Macro F1"], 4), "keras_version": keras.__version__}
    (project_dir / "models" / "best_model.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    x_test, y_test = load_split(data_path, "test")
    passed = np.array([looks_like_wafer(wafer) for wafer in x_test])
    print(f"Dashboard shape check accepts {passed.mean():.2%} of the real test wafers.")

    # Random picks, not hand-picked easy ones, so the demonstration is fair.
    rng = np.random.default_rng(SEED)
    chosen = np.concatenate([
        rng.permutation(np.flatnonzero(y_test == label))[:SAMPLES_PER_CLASS]
        for label in range(len(CLASSES))])
    np.savez_compressed(project_dir / "app" / "samples.npz", maps=x_test[chosen], labels=y_test[chosen])
    print(f"Saved best_model.keras ({row['Model']}) and {len(chosen)} unseen sample wafers.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="path to wm811k_64.npz")
    parser.add_argument("--deploy", choices=MODEL_NAMES, help="model to export (default: suggested one)")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    all_evaluations = [evaluate_model(name, args.data, root) for name in MODEL_NAMES]
    print(compare(all_evaluations, root).to_string(index=False))
    export_for_dashboard(args.deploy or suggest_model(all_evaluations), all_evaluations, args.data, root)
