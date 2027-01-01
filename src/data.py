"""Class names and preprocessing shared by training, evaluation and the dashboard.

Only needs NumPy, so the dashboard can import it without the training libraries.
"""
import numpy as np

SEED = 42
MAP_SIZE = 64

# The position in this list is the label number used everywhere in the project.
CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
           "Near-full", "Random", "Scratch", "none"]
NONE_LABEL = CLASSES.index("none")

# One colour per map value (0 outside, 1 good die, 2 defective die), used in the
# report figures and the dashboard. They also differ in brightness, so they stay
# readable in greyscale print and for colour-blind readers.
WAFER_COLOURS = [(239, 239, 239), (157, 200, 247), (179, 38, 30)]


def resize_map(wafer, size=MAP_SIZE):
    """Resize a 2-D wafer map to size x size with nearest-neighbour sampling.

    Nearest-neighbour copies existing values, so the result still holds only
    0/1/2. Other methods would create averages such as 1.5, which have no meaning.
    """
    wafer = np.asarray(wafer)
    height, width = wafer.shape
    centres = np.arange(size) + 0.5
    rows = (centres * height / size).astype(int)
    cols = (centres * width / size).astype(int)
    return wafer[np.ix_(rows, cols)].astype(np.uint8)


def to_model_input(maps):
    """Turn (64, 64) or (N, 64, 64) maps of 0/1/2 into float input (N, 64, 64, 1)."""
    maps = np.asarray(maps, dtype=np.float32)
    if maps.ndim == 2:
        maps = maps[np.newaxis]
    return maps[..., np.newaxis] / 2.0


def load_split(npz_path, split):
    """Return (maps, labels) for split = 'train', 'val' or 'test'."""
    with np.load(npz_path) as data:
        return data[f"X_{split}"], data[f"y_{split}"]


def cap_none_class(maps, labels, max_none, seed=SEED):
    """Keep at most max_none 'none' maps. For the TRAINING set only.

    'none' is the large majority, so this cuts training time. Validation and test
    sets must keep their real proportions to give honest scores.
    """
    none_idx = np.flatnonzero(labels == NONE_LABEL)
    if max_none is None or len(none_idx) <= max_none:
        return maps, labels
    rng = np.random.default_rng(seed)
    kept_none = rng.choice(none_idx, size=max_none, replace=False)
    keep = np.sort(np.concatenate([np.flatnonzero(labels != NONE_LABEL), kept_none]))
    return maps[keep], labels[keep]


def balanced_class_weights(labels):
    """weight = total / (number of classes * class count), so rare classes count more."""
    counts = np.bincount(labels, minlength=len(CLASSES))
    if (counts == 0).any():
        missing = [CLASSES[i] for i in np.flatnonzero(counts == 0)]
        raise ValueError(f"No training samples for: {missing}")
    weights = len(labels) / (len(CLASSES) * counts)
    return {i: float(w) for i, w in enumerate(weights)}
