"""Read and check wafer maps uploaded to the dashboard.

Every problem raises InvalidWaferError with a message written for the user, so
the dashboard can show it instead of crashing.
"""
import io

import numpy as np
from PIL import Image

from src.data import MAP_SIZE, WAFER_COLOURS, resize_map

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_SIDE = 4000
MIN_SIDE = 5

# An image is accepted if its pixels are close to one of these colour sets
# (outside, good die, defective die).
IMAGE_PALETTES = {
    "greyscale": [(0, 0, 0), (127, 127, 127), (255, 255, 255)],
    "dashboard colours": WAFER_COLOURS,
    "matplotlib viridis": [(68, 1, 84), (33, 145, 140), (253, 231, 37)],
}
COLOUR_TOLERANCE = 45       # RGB distance still counted as "the same colour" (JPEG noise)
MIN_MATCHING_PIXELS = 0.90


class InvalidWaferError(ValueError):
    """The uploaded file cannot be used as a wafer map."""


def read_wafer(filename, content):
    """Turn an uploaded file into a 2-D uint8 map of 0/1/2, or raise InvalidWaferError."""
    if len(content) == 0:
        raise InvalidWaferError("The file is empty.")
    if len(content) > MAX_FILE_BYTES:
        raise InvalidWaferError("The file is larger than 5 MB. A wafer map is normally a few KB.")

    extension = filename.lower().rsplit(".", 1)[-1]
    if extension == "npy":
        wafer = _read_npy(content)
    elif extension in ("png", "jpg", "jpeg"):
        wafer = _read_image(content)
    else:
        raise InvalidWaferError(f"'.{extension}' files are not supported. Use .npy, .png or .jpg.")

    _check_wafer_shape(wafer)
    return wafer


def _check_size(height, width):
    if min(height, width) < MIN_SIDE:
        raise InvalidWaferError(f"The map is only {height}x{width}. It must be at least "
                                f"{MIN_SIDE}x{MIN_SIDE} dies.")
    if max(height, width) > MAX_SIDE:
        raise InvalidWaferError(f"The map is {height}x{width}, which is too large "
                                f"(limit {MAX_SIDE}x{MAX_SIDE}).")


def _read_npy(content):
    try:
        # allow_pickle=False matters for safety: a pickled file could run code.
        array = np.load(io.BytesIO(content), allow_pickle=False)
    except Exception:
        raise InvalidWaferError("This is not a readable .npy file with plain numbers.") from None

    if not isinstance(array, np.ndarray) or array.dtype.kind not in "buif":
        raise InvalidWaferError("The array must contain plain numbers.")
    if array.size == 0:
        raise InvalidWaferError("The array is empty.")
    if array.ndim != 2:
        raise InvalidWaferError(f"The array has {array.ndim} dimension(s). "
                                "A wafer map must be 2-D (rows x columns).")
    _check_size(*array.shape)
    if not np.isin(array, (0, 1, 2)).all():
        raise InvalidWaferError("The array has values other than 0 (outside wafer), "
                                "1 (good die) and 2 (defective die).")
    return array.astype(np.uint8)


def _read_image(content):
    try:
        image = Image.open(io.BytesIO(content))
        # The size is known before decoding, so huge images are refused cheaply.
        _check_size(image.height, image.width)
        # Transparent areas count as "outside the wafer".
        image = image.convert("RGBA")
        black = Image.new("RGBA", image.size, (0, 0, 0, 255))
        pixels = np.asarray(Image.alpha_composite(black, image).convert("RGB"), dtype=np.float32)
    except InvalidWaferError:
        raise
    except Exception:
        raise InvalidWaferError("The image cannot be opened. It may be damaged, "
                                "or not really a PNG/JPG file.") from None

    # Shrinking first keeps the colour comparison fast for large images.
    step = max(1, max(pixels.shape[:2]) // 512)
    pixels = pixels[::step, ::step]

    best_match, best_wafer = 0.0, None
    for palette in IMAGE_PALETTES.values():
        colours = np.array(palette, dtype=np.float32)
        distances = np.linalg.norm(pixels[:, :, np.newaxis] - colours, axis=-1)
        match = (distances.min(axis=-1) <= COLOUR_TOLERANCE).mean()
        if match > best_match:
            best_match, best_wafer = match, distances.argmin(axis=-1).astype(np.uint8)
    if best_match < MIN_MATCHING_PIXELS:
        raise InvalidWaferError(
            "This does not look like a wafer map image. Use an image with three flat colours: "
            "black = outside, grey = good die, white = defective die. "
            "Crop away axes, titles and borders.")
    return best_wafer


def _check_wafer_shape(wafer):
    if not (wafer > 0).any():
        raise InvalidWaferError("The map has no dies: every value is 0 (outside wafer).")
    if not looks_like_wafer(resize_map(wafer)):
        raise InvalidWaferError("The dies do not form a round wafer. Expected a filled disc "
                                "of dies with empty corners.")


def looks_like_wafer(map64):
    """True if the dies fill the centre disc and leave the corners empty.

    The limits are loose on purpose. Notebook 05 measures how many real test
    wafers pass, so that the check is known not to reject valid maps.
    """
    axis = (np.arange(MAP_SIZE) + 0.5) / MAP_SIZE * 2 - 1
    radius = np.hypot(axis[:, np.newaxis], axis[np.newaxis, :])
    has_die = map64 > 0
    return bool(has_die[radius < 0.8].mean() >= 0.6 and has_die[radius > 1.15].mean() <= 0.4)
