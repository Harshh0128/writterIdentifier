"""Read cropped digits and verify numeric OCR on handwritten pages."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import re
from typing import TYPE_CHECKING

import cv2
import numpy as np
import onnxruntime as ort
import onnxruntime.capi.onnxruntime_pybind11_state as ort_errors

from .config import DATA_DIR, DATASET_DIR
from .preprocessing import Box, Page, spans

if TYPE_CHECKING:
    from .characters import CharacterRecognizer
    from .language_detection import Reading

DIGIT_DATASET = DATASET_DIR / "mnist" / "mnist.npz"
DIGIT_MODEL = DATA_DIR / "models" / "mnist-digits.onnx"
LOCAL_DIGIT_MODEL = DATA_DIR / "models" / "local-digits.onnx"
DIGIT_SIDE = 28
NUMBER = re.compile(r"[+\-−]?[0-9OoIl|]+(?:[.,][0-9OoIl|]+)*[.,]?")
NUMERIC_TOKEN = re.compile(r"[+\-−]?[0-9\u0966-\u096fOoIl|]+(?:[.,:/\-][0-9\u0966-\u096fOoIl|]+)*[.,:]?")
DIGIT_CONFUSIONS = {"O": "0", "o": "0", "I": "1", "l": "1", "|": "1"}
ASCII_DIGITS = "0123456789"
DEVANAGARI_DIGITS = "\u0966\u0967\u0968\u0969\u096a\u096b\u096c\u096d\u096e\u096f"
BINARY_CELLS = {"0", "1", "X", "x", *DIGIT_CONFUSIONS}


class DigitModelUnavailable(RuntimeError):
    def __init__(self, path: Path, reason: str):
        self.model_name = path.name
        self.reason = reason
        super().__init__(f"Could not load {path.name}: {reason}")


@dataclass(frozen=True)
class HandwrittenDigit:
    value: int
    glyph: np.ndarray
    reading: int
    character: int
    devanagari: bool = False

    @property
    def symbol(self) -> str:
        return DEVANAGARI_DIGITS[self.value] if self.devanagari else str(self.value)


def numeric_character_share(readings: list["Reading"], digits: list[HandwrittenDigit]) -> float:
    """Estimate the digit share across the page, including verified OCR confusions."""
    verified = {(item.reading, item.character) for item in digits}
    numbers = letters = 0
    for index, word in enumerate(readings):
        if word.confidence < 0.50:
            continue
        for offset, char in enumerate(word.text.strip()):
            if char.isdecimal() or (index, offset) in verified:
                numbers += 1
            elif char.isalpha():
                letters += 1
    return numbers / max(1, numbers + letters)


def normalize_digit(ink: np.ndarray) -> np.ndarray:
    """Fit foreground pixels into a 20-pixel box and center their mass."""
    y, x = np.nonzero(ink >= 32)
    if not y.size:
        raise ValueError("No readable digit was found.")
    crop = ink[y.min():y.max() + 1, x.min():x.max() + 1]
    height, width = crop.shape
    scale = 20 / max(height, width)
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    crop = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    moments = cv2.moments(crop)
    left = int(np.clip(round(13.5 - moments["m10"] / moments["m00"]), 0, DIGIT_SIDE - width))
    top = int(np.clip(round(13.5 - moments["m01"] / moments["m00"]), 0, DIGIT_SIDE - height))
    image = np.zeros((DIGIT_SIDE, DIGIT_SIDE), dtype=np.uint8)
    image[top:top + height, left:left + width] = crop
    return image


def segment_digits(gray: np.ndarray, *, ignore_small_marks: bool = False) -> np.ndarray:
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    background = float(np.median(border))
    if background < 128:
        gray = 255 - gray
        background = 255 - background
    if background - int(gray.min()) < 32:
        raise ValueError("No readable digits were found. Try a crop with more contrast.")
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, labels, components, _ = cv2.connectedComponentsWithStats(mask)
    areas = components[1:, cv2.CC_STAT_AREA]
    if not areas.size:
        raise ValueError("No readable digits were found.")
    keep = areas >= max(3, int(areas.max() * 0.04))
    if ignore_small_marks and keep.any():
        heights = components[1:, cv2.CC_STAT_HEIGHT]
        keep &= heights >= 0.36 * heights[keep].max()
    keep = np.r_[False, keep]
    mask = keep[labels]
    columns = spans(mask.any(axis=0))
    if not columns or len(columns) > 40:
        raise ValueError("Crop the image around one line of up to 40 separated digits.")
    crops = []
    centers, heights = [], []
    for left, right in columns:
        rows = np.flatnonzero(mask[:, left:right].any(axis=1))
        height = rows[-1] - rows[0] + 1
        if right - left > 1.70 * height:
            raise ValueError("Some digits may be touching. Leave a gap between each digit and try again.")
        centers.append((rows[0] + rows[-1]) / 2)
        heights.append(height)
        rows_slice = slice(rows[0], rows[-1] + 1)
        crops.append((255 - gray[rows_slice, left:right]) * mask[rows_slice, left:right])
    if np.ptp(centers) > 0.75 * np.median(heights):
        raise ValueError("Crop the image around a single line of digits.")
    return np.stack([normalize_digit(crop) for crop in crops])


class DigitRecognizer:
    def __init__(self, path: Path = DIGIT_MODEL):
        if not path.is_file():
            raise DigitModelUnavailable(path, "the model file is missing")
        try:
            with path.open("rb"):
                pass
        except OSError as error:
            raise DigitModelUnavailable(path, error.strerror or str(error)) from error
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        try:
            self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        except (OSError, ort_errors.Fail) as error:
            raise DigitModelUnavailable(path, str(error)) from error
        self.cutoff = float(self.session.get_modelmeta().custom_metadata_map["digit_cutoff"])

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        inputs = images[:, None].astype(np.float32) / 255
        scores, = self.session.run(["probabilities"], {"images": inputs})
        return scores.argmax(axis=1), scores.max(axis=1)

    def read(self, gray: np.ndarray) -> str:
        labels, scores = self.predict(segment_digits(gray))
        return "".join(str(label) if score >= self.cutoff else "?" for label, score in zip(labels, scores))


@lru_cache(maxsize=2)
def _cached_model(path: Path, modified_ns: int) -> DigitRecognizer:
    return DigitRecognizer(path)


def load_model(path: Path = DIGIT_MODEL) -> DigitRecognizer:
    modified_ns = path.stat().st_mtime_ns if path.is_file() else 0
    return _cached_model(path, modified_ns)


def numeric_glyphs(page: Page, box: Box) -> np.ndarray:
    left, top, right, bottom = box
    gray = page.gray[max(0, top):bottom, max(0, left):right]
    ink = page.ink[max(0, top):bottom, max(0, left):right]
    if gray.size == 0 or min(gray.shape) < 6:
        return np.empty((0, DIGIT_SIDE, DIGIT_SIDE), dtype=np.uint8)
    crop = np.pad(np.where(ink, gray, 255).astype(np.uint8), 2, constant_values=255)
    try:
        return segment_digits(crop, ignore_small_marks=True)
    except ValueError:
        return np.empty((0, DIGIT_SIDE, DIGIT_SIDE), dtype=np.uint8)


def handwritten_digits(page: Page, readings: list["Reading"], model: DigitRecognizer,
                       local_model: DigitRecognizer | None,
                       handwriting_scores: Callable[[np.ndarray, list[Box]], list[float]], *,
                       has_prose: bool = False, isolated: Page | None = None,
                       character_model: "CharacterRecognizer | None" = None,
                       devanagari_model: "CharacterRecognizer | None" = None) -> list[HandwrittenDigit]:
    """Keep verified digit shapes from handwritten rows for writer comparison."""
    rows: dict[int, list[tuple[int, Reading]]] = defaultdict(list)
    for index, word in enumerate(readings):
        if word.text.strip():
            rows[word.line].append((index, word))

    candidates = []
    row_boxes = {}
    for line, words in rows.items():
        tokens = [(index, word, word.text.strip()) for index, word in words if word.confidence >= 0.50]
        numbers = [(index, word, text) for index, word, text in tokens if NUMERIC_TOKEN.fullmatch(text)
                   and (devanagari_model is not None or not any(char in DEVANAGARI_DIGITS for char in text))]
        if not any(any(char.isdecimal() for char in text) for _, _, text in numbers):
            continue
        left, top, right, bottom = zip(*(word.box for _, word in words))
        row_boxes[line] = (min(left), min(top), max(right), max(bottom))
        for index, word, text in numbers:
            places = [(offset, int(DIGIT_CONFUSIONS.get(char, char)), char in DEVANAGARI_DIGITS)
                      for offset, char in enumerate(text) if char.isdecimal() or char in DIGIT_CONFUSIONS]
            glyphs = numeric_glyphs(page, word.box)
            if len(glyphs) != len(places) and isolated is not None:
                glyphs = numeric_glyphs(isolated, word.box)
            if len(glyphs) == len(places):
                candidates.extend(HandwrittenDigit(value, glyph, index, offset, devanagari)
                                  for (offset, value, devanagari), glyph in zip(places, glyphs))
    if not candidates:
        return []

    images = np.stack([candidate.glyph for candidate in candidates])
    devanagari = np.asarray([candidate.devanagari for candidate in candidates])
    verified = np.zeros(len(candidates), dtype=bool)
    if (~devanagari).any():
        ascii_images = images[~devanagari]
        expected = np.asarray([candidate.value for candidate in candidates if not candidate.devanagari])
        labels, confidence = model.predict(ascii_images)
        accepted = (labels == expected) & (confidence >= max(model.cutoff, 0.75))
        if local_model is not None:
            labels, confidence = local_model.predict(ascii_images)
            accepted |= (labels == expected) & (confidence >= max(local_model.cutoff, 0.90))
        if character_model is not None:
            accepted |= character_model.agrees(ascii_images, [str(value) for value in expected])
        verified[~devanagari] = accepted
    if devanagari_model is not None and devanagari.any():
        expected_symbols = [candidate.symbol for candidate in candidates if candidate.devanagari]
        verified[devanagari] = devanagari_model.agrees(images[devanagari], expected_symbols)
    samples: dict[int, list[HandwrittenDigit]] = defaultdict(list)
    for candidate, valid in zip(candidates, verified):
        if valid:
            samples[readings[candidate.reading].line].append(candidate)
    if not samples:
        return []

    all_digits = [sample for row in samples.values() for sample in row]
    if has_prose:
        return all_digits
    # Long numeric rows often score lower than prose. On a page with several
    # numeric rows, require handwriting evidence somewhere in those rows.
    boxes = [row_boxes[line] for line in samples]
    # Score a tighter crop bounded by the verified numerals as well.
    for row in samples.values():
        left, top, right, bottom = zip(*(readings[sample.reading].box for sample in row))
        boxes.append((min(left), min(top), max(right), max(bottom)))
    scores = handwriting_scores(page.gray, boxes)
    by_line = {line: max(scores[index], scores[index + len(samples)]) for index, line in enumerate(samples)}
    if len(all_digits) >= 8 and len(samples) >= 3 and max(by_line.values()) >= 0.60:
        return all_digits
    return [sample for line, row in samples.items() if by_line[line] >= (0.50 if len(row) >= 3 else 0.65)
            for sample in row]


def refine_numbers(page: Page, readings: list["Reading"], model: DigitRecognizer,
                   local_model: DigitRecognizer | None = None) -> list["Reading"]:
    """Use OCR to locate numbers and the digit model to verify their glyphs."""
    lines: dict[int, list[str]] = defaultdict(list)
    for word in readings:
        if word.text.strip():
            lines[word.line].append(word.text.strip())
    number_rows = {line for line, words in lines.items()
                   if all(NUMBER.fullmatch(word) for word in words)
                   and sum(any(char in ASCII_DIGITS for char in word) for word in words) >= 2}
    cell_counts = {line: sum(word.rstrip(".,") in BINARY_CELLS for word in words) for line, words in lines.items()}
    cell_rows = {line for line, count in cell_counts.items() if count >= 2 and count * 2 > len(lines[line])}
    table_rows = {line for line in cell_rows if any(line + delta in cell_rows for delta in (-2, -1, 1, 2))}
    table_rows.update(line for line in cell_rows if cell_counts[line] >= 4 and any(word in {"X", "x"} for word in lines[line])
                      and any(word in {"0", "1"} for word in lines[line]))
    isolated_zero_rows = {line for line, words in lines.items() if len(words) == 1 and words[0] in {"0", "O", "o"}}
    table_rows.update(line for line in isolated_zero_rows
                      if sum(line + delta in isolated_zero_rows for delta in (-2, -1, 1, 2)) >= 2)

    crops, candidates = [], []
    for index, word in enumerate(readings):
        text = word.text.strip()
        if not NUMBER.fullmatch(text):
            continue
        places = [offset for offset, char in enumerate(text) if char in ASCII_DIGITS or char in DIGIT_CONFUSIONS]
        has_digit = any(char in ASCII_DIGITS for char in text)
        table_cell = word.line in table_rows and len(places) == 1 and (text in DIGIT_CONFUSIONS or text.rstrip(".,") in {"0", "1"})
        if not has_digit and not table_cell and not (word.line in number_rows and text in DIGIT_CONFUSIONS):
            continue
        glyphs = numeric_glyphs(page, word.box)
        if len(glyphs) == len(places):
            candidates.append((index, text, places, len(crops), table_cell))
            crops.extend(glyphs)

    if not candidates:
        return readings
    images = np.stack(crops)
    labels, scores = model.predict(images)
    if local_model is not None:
        cells = np.asarray([start for _, _, _, start, table_cell in candidates if table_cell], dtype=int)
        if cells.size:
            local_labels, local_scores = local_model.predict(images[cells])
            supported = (local_labels <= 1) & (local_scores >= max(local_model.cutoff, 0.95))
            labels[cells[supported]] = local_labels[supported]
            scores[cells[supported]] = local_scores[supported]
    refined = list(readings)
    for index, text, places, start, table_cell in candidates:
        prediction = list(text)
        strong_token = (scores[start:start + len(places)] >= max(model.cutoff, 0.95)).all()
        for offset, position in enumerate(places, start):
            digit = str(labels[offset])
            original = text[position]
            if original in DIGIT_CONFUSIONS:
                cutoff = max(model.cutoff, 0.80 if table_cell else 0.95)
                if digit == DIGIT_CONFUSIONS[original] and scores[offset] >= cutoff:
                    prediction[position] = digit
            elif strong_token and readings[index].confidence < 0.88 and (not table_cell or digit in "01"):
                prediction[position] = digit
        result = "".join(prediction)
        if result != text:
            refined[index] = replace(readings[index], text=result)
    return refined
