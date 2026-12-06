import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from handwriting.characters import DEVANAGARI_MODEL
from handwriting.config import DATASET_DIR
from handwriting.digits import (
    DIGIT_DATASET, DIGIT_MODEL, HandwrittenDigit, handwritten_digits, numeric_character_share, refine_numbers, segment_digits,
)
from handwriting.language_detection import LanguageResult, Reading, installed
from handwriting.pipeline import Analysis
from handwriting.preprocessing import Page


class DigitTests(unittest.TestCase):
    def test_segmenter_checks_polarity_and_rejects_blank_images(self):
        gray = np.full((42, 72), 255, dtype=np.uint8)
        gray[7:35, 10:14] = 0
        gray[8:34, 40:44] = 0
        crops = segment_digits(gray)
        self.assertEqual(crops.shape, (2, 28, 28))
        np.testing.assert_array_equal(crops, segment_digits(255 - gray))
        with self.assertRaisesRegex(ValueError, "No readable digits"):
            segment_digits(np.full((42, 72), 255, dtype=np.uint8))

    def test_numeric_refinement_preserves_decimal_and_letters_in_prose(self):
        gray = np.full((55, 80), 255, dtype=np.uint8)
        gray[5:27, 4:10] = gray[5:27, 30:36] = 0
        gray[24:27, 20:23] = 0
        gray[32:51, 4:10] = 0
        page = Page(gray, (gray == 0).astype(np.uint8), ())
        words = [Reading(0, (0, 0, 40, 29), "0.1", 0.65), Reading(1, (0, 30, 15, 53), "I", 0.65),
                 Reading(1, (20, 30, 50, 53), "agree", 0.85)]
        model = SimpleNamespace(cutoff=0.70, predict=lambda crops: (np.array([0, 7]), np.array([0.99, 0.99])))
        self.assertEqual([word.text for word in refine_numbers(page, words, model)], ["0.7", "I", "agree"])

    def test_numeric_label_uses_page_wide_eighty_percent_boundary(self):
        readings = [Reading(0, (0, 0, 120, 30), "12O4", 0.95), Reading(1, (5, 40, 30, 65), "x", 0.95)]
        evidence = [HandwrittenDigit(0, np.zeros((28, 28), dtype=np.uint8), 0, 2)]
        self.assertEqual(numeric_character_share(readings, []), 0.60)
        share = numeric_character_share(readings, evidence)
        self.assertEqual(share, 0.80)
        self.assertTrue(Analysis(LanguageResult(), {}, has_handwritten_numbers=True, numeric_fraction=share).predominantly_numeric)
        self.assertFalse(Analysis(LanguageResult(), {}, has_handwritten_numbers=True, numeric_fraction=0.799).predominantly_numeric)
        self.assertFalse(Analysis(LanguageResult(), {}, numeric_fraction=1).predominantly_numeric)

    def test_handwritten_numerals_use_the_model_for_their_script(self):
        gray = np.full((45, 100), 255, dtype=np.uint8)
        for left in (9, 43, 76):
            gray[8:31, left:left + 8] = 0
        page = Page(gray, (gray == 0).astype(np.uint8), ())
        readings = [Reading(0, (0, 0, 100, 40), "1३४", 0.95)]
        ascii_model = SimpleNamespace(cutoff=0.75, predict=lambda images: (np.array([1]), np.array([0.99])))

        def agree(images, labels):
            self.assertEqual(len(images), 2)
            self.assertEqual(labels, ["३", "४"])
            return np.array([True, False])

        digits = handwritten_digits(page, readings, ascii_model, None, lambda gray, boxes: [1.0] * len(boxes),
                                    devanagari_model=SimpleNamespace(agrees=agree))
        self.assertEqual([digit.symbol for digit in digits], ["1", "३"])
        self.assertEqual([digit.character for digit in digits], [0, 1])

    def test_local_model_only_changes_binary_table_cells(self):
        gray = np.full((95, 100), 255, dtype=np.uint8)
        words = []
        for line, values in enumerate((("O", "1"), ("0", "X"), ("3", "items"))):
            top = line * 30
            for column, value in enumerate(values):
                left = column * 25
                gray[top + 3:top + 23, left + 3:left + 9] = 0
                words.append(Reading(line, (left, top, left + 13, top + 27), value, 0.65))
        page = Page(gray, (gray == 0).astype(np.uint8), ())
        baseline = SimpleNamespace(cutoff=0.70, predict=lambda images: (np.array([0, 1, 0, 3]), np.full(4, 0.76)))
        local = SimpleNamespace(cutoff=0.70, predict=lambda images: (np.zeros(len(images), dtype=int), np.full(len(images), 0.99)))
        self.assertEqual([word.text for word in refine_numbers(page, words, baseline, local)], ["0", "0", "0", "X", "3", "items"])

    @unittest.skipUnless(DIGIT_DATASET.is_file() and DIGIT_MODEL.is_file() and installed(), "Local OCR models are required")
    def test_pdf_recognizes_unseen_digits_through_normal_page_check(self):
        from streamlit.testing.v1 import AppTest

        with np.load(DIGIT_DATASET, allow_pickle=False) as data:
            images = data["x_test"][:3]
            expected = "".join(map(str, data["y_test"][:3]))
        page = Image.new("L", (960, 660), 255)
        draw = ImageDraw.Draw(page)
        font = ImageFont.load_default(size=45)
        draw.text((50, 40), "Assignment number", font=font, fill=0)
        draw.text((50, 360), "Use this number in your answer.", font=font, fill=0)
        for index, image in enumerate(images):
            digit = Image.fromarray(255 - image).resize((87, 87), Image.Resampling.BILINEAR)
            page.paste(digit, (70 + index * 80, 145))
        stream = BytesIO()
        page.convert("RGB").save(stream, format="PDF", resolution=160)
        file = SimpleNamespace(name="numbered-notes.pdf", file_id="numbered-notes", getvalue=stream.getvalue)
        root = Path(__file__).resolve().parents[1]
        with (TemporaryDirectory() as folder, patch("handwriting.config.DATA_DIR", Path(folder)),
              patch("streamlit.file_uploader", return_value=file)):
            app = AppTest.from_file(str(root / "app.py"), default_timeout=30).run()
            self.assertFalse(app.radio)
            next(button for button in app.button if button.label == "Check page").click().run()
        self.assertFalse(app.exception)
        lines = app.session_state["checked_pages"][1].analysis.text.splitlines()
        self.assertEqual("".join(lines[1].split()), expected)
        self.assertNotIn("This page contains handwritten numbers.", [element.value for element in app.info])

    @unittest.skipUnless(DIGIT_DATASET.is_file() and DIGIT_MODEL.is_file() and installed(), "Local OCR models are required")
    def test_numeric_handwriting_and_printed_output_have_distinct_page_labels(self):
        from streamlit.testing.v1 import AppTest

        handwritten = Image.new("L", (960, 660), 255)
        with np.load(DIGIT_DATASET, allow_pickle=False) as data:
            for index, image in enumerate(data["x_test"][20:32]):
                digit = Image.fromarray(255 - image).resize((85, 85), Image.Resampling.BILINEAR)
                handwritten.paste(digit, (100 + index % 6 * 98, 100 + index // 6 * 120))
        printed = Image.new("L", handwritten.size, 255)
        draw = ImageDraw.Draw(printed)
        font = ImageFont.load_default(size=65)
        for row, numbers in enumerate(("000101  54328", "111000  78986", "0532.8  5190")):
            draw.text((100, 100 + row * 120), numbers, font=font, fill=0)

        stream = BytesIO()
        printed.save(stream, format="PDF", save_all=True, append_images=[handwritten], resolution=160)
        file = SimpleNamespace(name="numerical-pages.pdf", file_id="numerical-pages", getvalue=stream.getvalue)
        root = Path(__file__).resolve().parents[1]
        with (TemporaryDirectory() as folder, patch("handwriting.config.DATA_DIR", Path(folder)),
              patch("streamlit.file_uploader", return_value=file)):
            app = AppTest.from_file(str(root / "app.py"), default_timeout=45).run()
            next(button for button in app.button if button.label == "Check all pages").click().run()
            self.assertFalse(app.exception)
            labels = [element.value for element in app.text]
            self.assertIn("Page 1: Output", labels)
            self.assertIn("Page 2: This page contains handwritten numbers.", labels)
            app.number_input[0].set_value(2).run()
            self.assertFalse(app.exception)
            notices = [element.value for element in app.info]
            self.assertIn("This page contains handwritten numbers.", notices)
            self.assertNotIn("Output", notices)

    @unittest.skipUnless(DIGIT_DATASET.is_file() and DIGIT_MODEL.is_file(), "Local trained digit model is required")
    def test_demo_compares_prediction_to_held_out_label(self):
        from streamlit.testing.v1 import AppTest

        root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(str(root / "demo.py"), default_timeout=30).run()
        app.radio[0].set_value("Handwritten digits").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.text[0].value, app.text[1].value)

    @unittest.skipUnless(
        DEVANAGARI_MODEL.is_file() and all((DATASET_DIR / "demo" / "glyphs" / name).is_file()
                                          for name in ("marathi-ma.png", "marathi-seven.png")),
        "Local Devanagari model and demo samples are required",
    )
    def test_demo_opens_with_marathi_and_predicts_devanagari_examples(self):
        from streamlit.testing.v1 import AppTest

        root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(str(root / "demo.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio[0].value, "Devanagari letters and numerals")
        self.assertEqual([item.value for item in app.text], ["म", "म"])
        app.selectbox[0].set_value("Devanagari numeral").run()
        self.assertFalse(app.exception)
        self.assertEqual([item.value for item in app.text], ["७", "७"])


if __name__ == "__main__":
    unittest.main()
