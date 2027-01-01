"""Build wm811k_64.npz from the raw LSWMD.pkl file (used by notebook 01)."""
import hashlib
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data import CLASSES, MAP_SIZE, SEED, resize_map


class _OldPandasUnpickler(pickle.Unpickler):
    """LSWMD.pkl was saved by a very old pandas whose modules have since moved."""

    MOVED = {
        "pandas.indexes": "pandas.core.indexes",
        "pandas.core.index": "pandas.core.indexes.base",
    }
    REMOVED_INDEX_TYPES = {"Int64Index", "UInt64Index", "Float64Index"}

    def find_class(self, module, name):
        if module.startswith("pandas") and name in self.REMOVED_INDEX_TYPES:
            return pd.Index
        if module.startswith("pandas") and name == "BlockManager":
            from pandas.core.internals.managers import BlockManager
            return BlockManager
        for old, new in self.MOVED.items():
            if module == old or module.startswith(old + "."):
                module = new + module[len(old):]
                break
        return super().find_class(module, name)


def load_raw_pickle(path):
    """Load the pickle, falling back to the old-pandas translation if needed."""
    try:
        return pd.read_pickle(path)
    except Exception as error:
        print(f"pd.read_pickle failed ({type(error).__name__}: {error})")
        print("Trying the old-pandas fallback...")
        with open(path, "rb") as file:
            # latin1 is needed for NumPy arrays that were pickled by Python 2.
            return _OldPandasUnpickler(file, encoding="latin1").load()


def _label_text(value):
    """failureType is stored as [['Center']] when labelled and [] when not."""
    flat = np.asarray(value, dtype=object).ravel()
    return str(flat[0]) if len(flat) else ""


def labelled_wafers(raw):
    """Keep labelled wafers only. Returns (list of maps, labels, lot names)."""
    text = raw["failureType"].map(_label_text)
    keep = text.isin(CLASSES).to_numpy()
    maps = raw["waferMap"].to_numpy()[keep]
    labels = np.array([CLASSES.index(t) for t in text[keep]], dtype=np.int64)
    lots = raw["lotName"].astype(str).to_numpy()[keep]
    return maps, labels, lots


def resize_all(maps, size=MAP_SIZE):
    out = np.empty((len(maps), size, size), dtype=np.uint8)
    for i, wafer in enumerate(maps):
        out[i] = resize_map(wafer, size)
    return out


def hash_maps(maps):
    """One fingerprint per map: two identical maps always get the same hash."""
    return np.array([hashlib.blake2b(m.tobytes(), digest_size=16).hexdigest() for m in maps])


def remove_duplicates(maps, labels):
    """Find exact duplicates BEFORE splitting, so none can sit in two splits.

    Same map + same label  -> keep the first copy.
    Same map + other label -> drop every copy, because the true label is unknown.
    Returns (boolean keep mask, counts for the report).
    """
    table = pd.DataFrame({"hash": hash_maps(maps), "label": labels})
    conflicting = table.groupby("hash")["label"].transform("nunique") > 1
    repeated = table.duplicated("hash") & ~conflicting
    keep = ~(conflicting | repeated).to_numpy()
    return keep, {
        "labelled_before": int(len(table)),
        "repeated_copies_removed": int(repeated.sum()),
        "conflicting_label_removed": int(conflicting.sum()),
        "remaining": int(keep.sum()),
    }


def stratified_split(labels, seed=SEED):
    """70/15/15 split that keeps the class proportions equal. Returns index arrays."""
    everything = np.arange(len(labels))
    train, rest = train_test_split(everything, test_size=0.30, stratify=labels, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=labels[rest], random_state=seed)
    return {"train": train, "val": val, "test": test}


def check_leakage(maps, splits):
    """Count identical maps shared between splits. Every number must be 0."""
    hashes = {name: set(hash_maps(maps[idx])) for name, idx in splits.items()}
    return {
        "train_test": len(hashes["train"] & hashes["test"]),
        "train_val": len(hashes["train"] & hashes["val"]),
        "val_test": len(hashes["val"] & hashes["test"]),
    }


def same_lot_share(lots, splits):
    """Share of test wafers whose production lot also appears in training.

    Not exact leakage, but wafers of one lot can look alike, so the report
    should state this number as a limitation.
    """
    # Hash lookup: np.isin compares every pair of text values and takes minutes here.
    return float(pd.Series(lots[splits["test"]]).isin(set(lots[splits["train"]])).mean())
