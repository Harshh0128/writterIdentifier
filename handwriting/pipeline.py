import logging
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import groupby
from typing import Protocol, TypeVar

import cv2
import numpy as np
from PIL import Image

from .characters import load_character_model, load_devanagari_model
from .digits import (
    DEVANAGARI_DIGITS, DIGIT_MODEL, LOCAL_DIGIT_MODEL, DigitModelUnavailable, handwritten_digits,
    load_model as load_digit_model, numeric_character_share, refine_numbers,
)
from .language_detection import LanguageResult, Reading, detect_languages, script_counts
from .preprocessing import Box, Page, Region, Upload, isolate_pdf_text, prepare_page
from .writer_matching import Style, StyleRegion, extract_digit_styles, extract_letter_styles, extract_style_regions, summarize_style

PDF_WRITER_SKIP = "No clear handwritten passage was found for writer matching."
NUMERIC_PAGE_MINIMUM = 0.80
T = TypeVar("T")
LOGGER = logging.getLogger(__name__)


class Recognizer(Protocol):
    def find_lines(self, gray: np.ndarray) -> tuple[Box, ...]: ...

    def read(self, page: Page) -> list[Reading]: ...

    def handwritten_words(self, page: Page, readings: list[Reading]) -> list[Reading]: ...

    def handwritten_passages(self, page: Page) -> list[Reading]: ...

    def handwriting_scores(self, gray: np.ndarray, boxes: list[Box]) -> list[float]: ...


@dataclass(frozen=True)
class Analysis:
    languages: LanguageResult
    style: Style
    retry: str | None = None
    style_regions: tuple[StyleRegion, ...] = ()
    text: str = ""
    writer_skip: str | None = None
    handwritten_text: str = ""
    has_handwritten_numbers: bool = False
    numeric_fraction: float = 0.0
    printed_output: bool = False
    reference_review_regions: tuple[StyleRegion, ...] = ()
    model_notice: str | None = None

    @property
    def predominantly_numeric(self) -> bool:
        return self.has_handwritten_numbers and self.numeric_fraction >= NUMERIC_PAGE_MINIMUM


def read_text(readings: list[Reading]) -> str:
    ordered = sorted(readings, key=lambda reading: (reading.line, reading.box[0]))
    lines = [" ".join(reading.text.strip() for reading in group if reading.text.strip())
             for _, group in groupby(ordered, key=lambda reading: reading.line)]
    return "\n".join(filter(None, lines))


def has_dark_screen_layout(image: Image.Image) -> bool:
    """Find a sizeable, rectangular dark interface with sparse, small light text."""
    thumbnail = image.convert("L")
    thumbnail.thumbnail((300, 300), Image.Resampling.BOX)
    gray = np.asarray(thumbnail)
    mask = cv2.morphologyEx((gray <= 74).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    _, _, components, _ = cv2.connectedComponentsWithStats(mask)
    for left, top, width, height, area in components[1:]:
        if width < gray.shape[1] * 0.50 or area < gray.size * 0.20 or area < width * height * 0.96:
            continue
        light = gray[top:top + height, left:left + width] >= 90
        text_rows = np.count_nonzero(light.sum(axis=1) >= 2)
        if 0.004 <= light.mean() <= 0.08 and 4 <= text_rows <= height * 0.30:
            return True
    return False


def has_typeset_text(page: Page, readings: list[Reading],
                     handwriting_scores: Callable[[np.ndarray, list[Box]], list[float]]) -> bool:
    """Require readable text and a consistent print signal on its text lines."""
    rows: dict[int, list[Reading]] = defaultdict(list)
    for word in readings:
        if word.confidence >= 0.50 and word.text.strip():
            rows[word.line].append(word)
    boxes, counts = [], []
    devanagari_letters = clear_devanagari_rows = 0
    for words in rows.values():
        count = sum(char.isalnum() for word in words if word.confidence >= 0.65 for char in word.text)
        if count >= 4:
            left, top, right, bottom = zip(*(word.box for word in words))
            boxes.append((min(left), min(top), max(right), max(bottom)))
            counts.append(count)
            devanagari = [(script_counts(word.text).get("Devanagari", 0), word.confidence)
                          for word in words if word.confidence >= 0.65]
            devanagari_letters += sum(letters for letters, _ in devanagari)
            clear_devanagari_rows += sum(letters >= 2 and confidence >= 0.92 for letters, confidence in devanagari) >= 3
    if sum(counts) < 18:
        return False
    # The handwriting classifier can score neat Devanagari scans as print.
    # Require consistently readable Devanagari text before labeling a raster page as output.
    if devanagari_letters > sum(counts) / 2 and clear_devanagari_rows < 2:
        return False
    scores = handwriting_scores(page.gray, boxes)
    return bool(scores) and max(scores) <= 0.15


def reference_review_regions(page: Page, readings: list[Reading], lexicons) -> tuple[StyleRegion, ...]:
    """Prepare readable ink for a manual writer confirmation after matching abstains."""
    words = []
    for reading in readings:
        counts = script_counts(reading.text)
        if (reading.confidence >= 0.70 and len(counts) == 1 and sum(counts.values()) >= 2
                and (reading.script_hint is None or reading.script_hint in counts)):
            words.append(reading)
    if len(words) < 3 or len({word.line for word in words}) < 2:
        return ()
    page = replace(page, regions=tuple(Region(word.line, word.box) for word in words))
    regions = extract_style_regions(page, detect_languages(words, *lexicons).regions)
    return regions if len(regions) >= 3 else ()


def analyze(upload: Upload, recognizer: Recognizer | None) -> Analysis:
    detect_lines = recognizer.find_lines if recognizer else None
    dark_screen = has_dark_screen_layout(upload.image)
    page = prepare_page(upload, detect_lines)
    if page.retry and not page.sparse and (not upload.is_pdf or not page.ink.any()):
        return Analysis(LanguageResult(), {}, page.retry, writer_skip=PDF_WRITER_SKIP if upload.is_pdf else None,
                        printed_output=dark_screen)
    readings = recognizer.read(page) if recognizer and page.regions else []
    lexicons = (getattr(recognizer, "marathi_words", frozenset()), getattr(recognizer, "hindi_words", frozenset()))
    languages = detect_languages(readings, *lexicons)
    handwriting_scores = getattr(recognizer, "handwriting_scores", None)
    unavailable_models = []

    def load_optional_model(load: Callable[[], T]) -> T | None:
        try:
            return load()
        except DigitModelUnavailable as error:
            unavailable_models.append((error.model_name, error.reason))
            LOGGER.warning("%s", error)
            return None

    check_digits = bool(readings or upload.pdf_ink is not None) and (upload.is_pdf or handwriting_scores)
    digit_model = load_optional_model(load_digit_model) if check_digits and DIGIT_MODEL.is_file() else None
    local_digits = load_optional_model(lambda: load_digit_model(LOCAL_DIGIT_MODEL)) if (
        digit_model and LOCAL_DIGIT_MODEL.is_file()
    ) else None
    text = read_text(refine_numbers(page, readings, digit_model, local_digits) if upload.is_pdf and digit_model else readings)
    if upload.pdf_ink is not None:
        page = prepare_page(Upload(upload.pdf_ink, upload.file_hash), detect_lines)
        readings = recognizer.read(page) if recognizer and page.regions and (not page.retry or page.sparse) else []
    number_page, number_readings = page, readings
    isolated = None
    style_languages = languages
    writer_skip = None
    handwriting_confirmed = upload.is_pdf
    if upload.is_pdf:
        handwriting = getattr(recognizer, "handwritten_words", None)
        readings = handwriting(page, readings) if handwriting and readings else []
        passages = getattr(recognizer, "handwritten_passages", None)
        if passages and detect_lines and page.ink.any():
            isolated = isolate_pdf_text(page, detect_lines)
            recovered = passages(isolated)
            if len(recovered) >= max(4, len(readings) * 0.75):
                readings, page = recovered, isolated
        if not readings:
            writer_skip = PDF_WRITER_SKIP
        # Limit writer evidence to local word boxes on verified handwriting runs.
        page = replace(page, regions=tuple(Region(word.line, word.box) for word in readings))
        style_languages = detect_languages(readings, *lexicons)
    else:
        handwriting = getattr(recognizer, "handwritten_words", None)
        handwriting_classifier = getattr(getattr(recognizer, "engine", None), "hw_cls", None)
        if handwriting and handwriting_classifier is not None and readings:
            readings = handwriting(page, readings)
            handwriting_confirmed = bool(readings)
            if not readings:
                writer_skip = PDF_WRITER_SKIP
                page = replace(page, regions=())
            style_languages = detect_languages(readings, *lexicons)
    regions = extract_style_regions(page, style_languages.regions)
    style = summarize_style(regions)
    character_model = load_optional_model(load_character_model) if readings or number_readings else None
    if style:
        style.update(extract_letter_styles(page, readings, character_model))
    has_prose = bool(readings and style and handwriting_confirmed)
    devanagari_model = load_optional_model(load_devanagari_model) if digit_model and any(
        char in DEVANAGARI_DIGITS for word in number_readings for char in word.text
    ) else None
    digits = handwritten_digits(
        number_page, number_readings, digit_model, local_digits, handwriting_scores,
        has_prose=has_prose, isolated=isolated, character_model=character_model, devanagari_model=devanagari_model,
    ) if digit_model and handwriting_scores else []
    if style or len(digits) >= 3:
        style.update(extract_digit_styles((digit.symbol, digit.glyph) for digit in digits))
    if style:
        writer_skip = None
    handwritten_text = ""
    if upload.is_pdf:
        handwritten_text = read_text(refine_numbers(page, readings, digit_model, local_digits) if digit_model else readings)
    typeset_pdf = upload.pdf_ink is not None and float(number_page.ink.mean()) < 0.0005
    printed_output = dark_screen or (not style and not digits and (
        typeset_pdf or bool(handwriting_scores and has_typeset_text(number_page, number_readings, handwriting_scores))
    ))
    retry = None if number_page.sparse and len(digits) >= 3 else page.retry
    review = reference_review_regions(number_page, number_readings, lexicons) if (
        writer_skip and not printed_output and not retry and not number_page.retry
    ) else ()
    model_notice = None
    if unavailable_models:
        details = ", ".join(f"{name} ({reason})" for name, reason in sorted(set(unavailable_models)))
        model_notice = (
            f"Optional model(s) could not be loaded: {details}. "
            "Digit or character verification was skipped; "
            "OCR and handwriting-style checks still ran."
        )
    return Analysis(languages, style, retry, regions, text, writer_skip, handwritten_text,
                    has_handwritten_numbers=len(digits) >= (1 if has_prose else 2),
                    numeric_fraction=numeric_character_share(number_readings, digits), printed_output=printed_output,
                    reference_review_regions=review, model_notice=model_notice)
