"""Load classifiers for isolated handwritten characters."""

from functools import lru_cache
from pathlib import Path
from string import ascii_letters, digits

import cv2
import numpy as np
from PIL import Image

from .config import DATA_DIR
from .digits import DEVANAGARI_DIGITS, DigitRecognizer, normalize_digit

CHARACTER_MODEL = DATA_DIR / "models" / "english-characters.onnx"
CHARACTERS = digits + ascii_letters
DEVANAGARI_MODEL = DATA_DIR / "models" / "devanagari-characters.onnx"
# DEVA-C-SET uses one-based CSV file IDs in this order.
DEVANAGARI_LETTERS = "अइउएकखगघचछजझटडढणतथदधनपबभमयरलळवशषसह"
DEVANAGARI_CHARACTERS = DEVANAGARI_DIGITS + DEVANAGARI_LETTERS


def prepare_character(image: Image.Image) -> np.ndarray:
    grayscale = image.convert("L")
    grayscale.thumbnail((240, 240), Image.Resampling.BOX)
    gray = np.asarray(grayscale)
    border = np.r_[gray[0], gray[-1], gray[:, 0], gray[:, -1]]
    if np.median(border) < 128:
        gray = 255 - gray
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, labels, components, _ = cv2.connectedComponentsWithStats(mask)
    areas = components[1:, cv2.CC_STAT_AREA]
    if not areas.size:
        raise ValueError("The character image has no visible strokes.")
    foreground = np.r_[False, areas >= max(3, int(areas.max() * 0.04))][labels]
    return normalize_digit((255 - gray) * foreground)


class CharacterRecognizer:
    def __init__(self, path: Path, expected_alphabet: str = CHARACTERS):
        self.classifier = DigitRecognizer(path)
        metadata = self.classifier.session.get_modelmeta().custom_metadata_map
        alphabet = metadata.get("characters", "")
        if len(alphabet) != len(expected_alphabet) or set(alphabet) != set(expected_alphabet):
            raise ValueError(f"The model {path.name} contains an unexpected alphabet.")
        self.labels = np.array(list(alphabet))
        self.cutoff = self.classifier.cutoff

    def predict(self, glyphs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        labels, scores = self.classifier.predict(glyphs)
        return self.labels[labels], scores

    def agrees(self, glyphs: np.ndarray, expected: list[str]) -> np.ndarray:
        labels, scores = self.predict(glyphs)
        return (labels == expected) & (scores >= self.cutoff)


@lru_cache(maxsize=2)
def _cached_character_model(path: Path, modified_ns: int, alphabet: str) -> CharacterRecognizer:
    return CharacterRecognizer(path, alphabet)


def load_character_model(path: Path = CHARACTER_MODEL) -> CharacterRecognizer | None:
    if path.is_file():
        return _cached_character_model(path, path.stat().st_mtime_ns, CHARACTERS)
    return None


def load_devanagari_model(path: Path = DEVANAGARI_MODEL) -> CharacterRecognizer | None:
    if path.is_file():
        return _cached_character_model(path, path.stat().st_mtime_ns, DEVANAGARI_CHARACTERS)
    return None
