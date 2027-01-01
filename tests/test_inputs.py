"""Tests for the dashboard's input checks. Run from the project folder: python -m pytest"""
import io

import numpy as np
import pytest
from PIL import Image

from src.data import WAFER_COLOURS, resize_map
from src.inputs import InvalidWaferError, read_wafer


def make_wafer(size=40):
    axis = np.linspace(-1, 1, size)
    wafer = (np.hypot(axis[:, None], axis[None, :]) <= 1).astype(np.uint8)
    wafer[18:22, 10:30] = 2
    return wafer


def npy(array, **kwargs):
    buffer = io.BytesIO()
    np.save(buffer, array, **kwargs)
    return buffer.getvalue()


def picture(pixels, kind="PNG"):
    buffer = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(buffer, format=kind)
    return buffer.getvalue()


def test_valid_npy_is_unchanged():
    assert np.array_equal(read_wafer("a.npy", npy(make_wafer())), make_wafer())
    assert np.array_equal(read_wafer("a.npy", npy(make_wafer().astype(float))), make_wafer())


@pytest.mark.parametrize("colours", [[(0, 0, 0), (127, 127, 127), (255, 255, 255)], WAFER_COLOURS])
@pytest.mark.parametrize("name,kind", [("a.png", "PNG"), ("a.jpg", "JPEG")])
def test_image_gives_the_same_map(colours, name, kind):
    wafer = resize_map(make_wafer())
    enlarged = wafer.repeat(6, axis=0).repeat(6, axis=1)
    result = resize_map(read_wafer(name, picture(np.array(colours)[enlarged], kind)))
    assert (result == wafer).mean() > 0.99


rng = np.random.default_rng(42)
with_nan = make_wafer().astype(float)
with_nan[20, 20] = np.nan
text_page = np.full((200, 200, 3), 255)
text_page[::10] = 0

INVALID = {
    "empty file": ("a.npy", b""),
    "wrong file type": ("a.pdf", b"%PDF-1.7"),
    "no extension": ("wafer", b"123"),
    "damaged npy": ("a.npy", npy(make_wafer())[:200]),
    "text renamed to npy": ("a.npy", b"hello"),
    "text renamed to png": ("a.png", b"hello"),
    "pickled objects": ("a.npy", npy(np.array([{"a": 1}], dtype=object), allow_pickle=True)),
    "text array": ("a.npy", npy(np.array([["a", "b"]] * 2))),
    "empty array": ("a.npy", npy(np.empty((0, 0)))),
    "1-D array": ("a.npy", npy(np.ones(50))),
    "3-D array": ("a.npy", npy(np.ones((20, 20, 3)))),
    "values outside 0/1/2": ("a.npy", npy(make_wafer() * 100)),
    "not-a-number value": ("a.npy", npy(with_nan)),
    "too small": ("a.npy", npy(np.ones((2, 2)))),
    "no dies": ("a.npy", npy(np.zeros((40, 40)))),
    "full square, not a wafer": ("a.npy", npy(np.ones((40, 40)))),
    "file too large": ("a.png", b"0" * (6 * 1024 * 1024)),
    "photo-like image": ("a.png", picture(rng.integers(0, 256, (200, 200, 3)))),
    "scanned text page": ("a.png", picture(text_page)),
    "image with too many pixels": ("a.png", picture(np.zeros((10, 5000)))),
}


@pytest.mark.parametrize("name,content", INVALID.values(), ids=INVALID.keys())
def test_invalid_input_gives_a_clear_error(name, content):
    with pytest.raises(InvalidWaferError) as error:
        read_wafer(name, content)
    assert len(str(error.value)) > 10
