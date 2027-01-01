"""Train one model from its config file.

Command line:  python -m src.train --config configs/custom_cnn.json --data ../wm811k_64.npz
Notebooks 02-04 call train_model() directly.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from src.data import CLASSES, SEED, balanced_class_weights, cap_none_class, load_split, to_model_input
from src.models import build_model, unfreeze_top

# Macro-F1 counts all 9 classes equally. val_loss is 85% "none" wafers, and with it
# the first Custom CNN run stopped while the model was still improving.
MONITOR = "val_macro_f1"


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def environment_info():
    """Hardware and software versions, needed for the report."""
    gpus = tf.config.list_physical_devices("GPU")
    gpu = tf.config.experimental.get_device_details(gpus[0]).get("device_name") if gpus else "none"
    build = tf.sysconfig.get_build_info()
    info = {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "gpu": gpu,
        "cuda": build.get("cuda_version", "none"),
    }
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
        info["cpu_cores"] = psutil.cpu_count()
    except ImportError:
        pass
    return info


def _augment(image, label):
    """Flips and 90-degree turns. A turned Scratch is still a Scratch."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.rot90(image, tf.random.uniform([], 0, 4, dtype=tf.int32))
    return image, label


def make_dataset(maps, labels, batch_size, training):
    """tf.data pipeline. One-hot labels are needed by the macro-F1 metric."""
    def prepare(image, label):
        image = tf.cast(image, tf.float32)[..., tf.newaxis] / 2.0  # same as to_model_input
        return image, tf.one_hot(label, len(CLASSES))

    data = tf.data.Dataset.from_tensor_slices((maps, labels))
    if training:
        data = data.shuffle(len(labels), seed=SEED, reshuffle_each_iteration=True)
    data = data.map(prepare, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        data = data.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    return data.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def _fit_stage(model, stage, config, data, class_weights, checkpoint, best_so_far):
    model.compile(
        optimizer=keras.optimizers.Adam(stage["learning_rate"]),
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.F1Score(average="macro", name="macro_f1")],
    )
    callbacks = [
        keras.callbacks.EarlyStopping(monitor=MONITOR, mode="max",
                                      patience=config["early_stopping_patience"],
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor=MONITOR, mode="max", factor=0.5,
                                          patience=config["reduce_lr_patience"], verbose=1),
        # Carrying best_so_far over stops stage 2 from replacing a better stage 1 model.
        keras.callbacks.ModelCheckpoint(checkpoint, monitor=MONITOR, mode="max",
                                        save_best_only=True, initial_value_threshold=best_so_far),
    ]
    history = model.fit(data["train"], validation_data=data["val"], epochs=stage["epochs"],
                        class_weight=class_weights, callbacks=callbacks, verbose=2)
    table = pd.DataFrame(history.history)
    table.insert(0, "stage", stage["name"])
    return table


def train_model(config, data_path, project_dir):
    """Train, then save the model, its history and a training summary."""
    keras.utils.set_random_seed(SEED)
    name = config["name"]
    models_dir = Path(project_dir) / "models"
    results_dir = Path(project_dir) / "results"
    models_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)
    checkpoint = str(models_dir / f"{name}.keras")

    x_train, y_train = load_split(data_path, "train")
    x_val, y_val = load_split(data_path, "val")
    x_train, y_train = cap_none_class(x_train, y_train, config["max_none_train"])
    class_weights = balanced_class_weights(y_train)
    print("Training maps per class:",
          dict(zip(CLASSES, np.bincount(y_train, minlength=len(CLASSES)).tolist())))

    data = {
        "train": make_dataset(x_train, y_train, config["batch_size"], training=True),
        "val": make_dataset(x_val, y_val, config["batch_size"], training=False),
    }

    model = build_model(config)
    model.summary()

    tables, best, start = [], None, time.time()
    for stage in config["stages"]:
        if "unfreeze_from" in stage:
            unfreeze_top(model, stage["unfreeze_from"])
        print(f"\n=== Stage: {stage['name']} ===")
        table = _fit_stage(model, stage, config, data, class_weights, checkpoint, best)
        tables.append(table)
        best = max(table[MONITOR].max(), best if best is not None else 0.0)
    minutes = (time.time() - start) / 60

    history = pd.concat(tables, ignore_index=True)
    history.insert(0, "epoch", np.arange(1, len(history) + 1))
    history.to_csv(results_dir / f"history_{name}.csv", index=False)

    # Save again without the optimizer state: it is only for training and would
    # make the reported model size up to three times too big.
    model = keras.models.load_model(checkpoint, compile=False)
    model.save(checkpoint)

    summary = {
        "config": config,
        "seed": SEED,
        "training_maps_used": int(len(y_train)),
        "class_weights": {CLASSES[i]: round(w, 4) for i, w in class_weights.items()},
        "epochs_run": int(len(history)),
        "best_epoch": int(history.loc[history[MONITOR].idxmax(), "epoch"]),
        "best_val_macro_f1": float(best),
        "training_minutes": round(minutes, 1),
        "environment": environment_info(),
    }
    (results_dir / f"training_{name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {checkpoint} (best epoch {summary['best_epoch']}, {minutes:.1f} min)")
    return model, history, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True, help="path to wm811k_64.npz")
    args = parser.parse_args()
    train_model(load_config(args.config), args.data, Path(__file__).resolve().parents[1])
