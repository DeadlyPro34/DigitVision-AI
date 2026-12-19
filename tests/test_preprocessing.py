"""Unit tests for the image preprocessing pipeline."""

import numpy as np
from PIL import Image

from utils.preprocessing import preprocess_digit


def test_blank_canvas_detection():
    blank = np.zeros((280, 280, 4), dtype=np.uint8)
    result = preprocess_digit(blank)
    assert result.is_blank is True
    assert result.model_input is None


def test_white_digit_on_black_background():
    img = np.zeros((280, 280, 3), dtype=np.uint8)
    img[60:220, 120:160, :] = 255
    result = preprocess_digit(img)
    assert result.is_blank is False
    assert result.was_inverted is False
    assert result.model_input is not None
    assert result.model_input.shape == (1, 28, 28, 1)
    assert result.model_input.dtype == np.float32
    assert 0.0 <= float(result.model_input.min()) <= float(result.model_input.max()) <= 1.0


def test_black_digit_on_white_background_inverts():
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    img[40:160, 80:120, :] = 0
    pil_img = Image.fromarray(img, mode="RGB")
    result = preprocess_digit(pil_img)
    assert result.is_blank is False
    assert result.was_inverted is True
    assert result.model_input.shape == (1, 28, 28, 1)


def test_transparent_background_handling():
    rgba = np.zeros((100, 100, 4), dtype=np.uint8)
    rgba[20:80, 40:60, :] = [255, 255, 255, 255]
    pil_img = Image.fromarray(rgba, mode="RGBA")
    result = preprocess_digit(pil_img)
    assert result.is_blank is False
    assert result.model_input.shape == (1, 28, 28, 1)
