import hashlib
import json
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ["HANDWRITING_STORAGE_BACKEND"] = "sqlite"

import mongomock
from mongomock.gridfs import enable_gridfs_integration
import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from handwriting.config import (
    DATASET_DIR, LEGACY_MODEL_VERSION, MAX_PAGE_SIDE, MAX_UPLOAD_BYTES, MODEL_VERSION, UPLOAD_COMPRESSION_BYTES,
    MatchSettings,
)
from handwriting.digits import DigitModelUnavailable
from handwriting.evaluate import load_labels
from handwriting.language_detection import LANGUAGES, IndraRecognizer, LanguageResult, Reading, detect_languages, installed
from handwriting.migrate_mongodb import migration_preview
from handwriting.mongo_storage import MongoSampleStore
from handwriting.pipeline import PDF_WRITER_SKIP, Analysis, analyze, has_typeset_text
from handwriting.preprocessing import Page, Region, Upload, UploadError, decode_upload, load_upload, page_fingerprint, pdf_page_hash, prepare_page
from handwriting.storage import ConfirmWriter, DuplicatePage, MatchEvidence, SampleStore, UploadFile, UploadMatch, WriterUpload
from handwriting.writer_matching import (
    Candidate, Reference, StyleRegion, VECTOR_SIZE, choose_writer, extract_letter_styles,
    find_mixed_writers, find_saved_page, rank_writers,
)


def encode(image, file_format="PNG", **kwargs):
    with BytesIO() as buffer:
        image.save(buffer, file_format, **kwargs)
        return buffer.getvalue()


def make_page(lines, font_path=None):
    image = Image.new("RGB", (1450, 620), "white")
    font = ImageFont.truetype(font_path, 55) if font_path else ImageFont.load_default(size=48)
    drawing = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        drawing.text((60, 45 + 100 * index), line, fill="#233046", font=font)
    return image


def upload_page(image):
    return decode_upload("fixture.png", encode(image))


def native_text_pdf(content):
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 450 250] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(b"%d 0 obj\n%s\nendobj\n" % (number, obj))
    xref = len(pdf)
    pdf.extend(b"xref\n0 6\n0000000000 65535 f \n")
    for offset in offsets:
        pdf.extend(b"%010d 00000 n \n" % offset)
    pdf.extend(b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref)
    return bytes(pdf)


def style(value, script="Latin"):
    return {script: [[value] * VECTOR_SIZE for _ in range(5)]}


def fixture_analysis(upload, _recognizer=None):
    pixels = np.asarray(upload.image)
    if pixels.min() == 255 and pixels.max() == 255:
        return Analysis(LanguageResult(), {}, "There is too little clear handwriting here.")
    return Analysis(LanguageResult(("English",)), style(0.15))


class UploadTests(unittest.TestCase):
    def test_file_type_and_size(self):
        jpg = encode(Image.new("RGB", (300, 220)), "JPEG")
        for filename, contents in (
            ("sample.png", jpg), ("sample.jpg", b"garbage"), ("sample.docx", jpg),
            ("sample.jpg", bytes(MAX_UPLOAD_BYTES + 1)),
            ("sample.pdf", b"%PDF-broken"),
        ):
            with self.subTest(filename=filename), self.assertRaises(UploadError):
                decode_upload(filename, contents)
        huge = encode(Image.new("RGB", (10001, 1)))
        with self.assertRaisesRegex(UploadError, "too many pixels"):
            decode_upload("sample.png", huge)
        self.assertEqual(decode_upload("sample.JPEG", jpg).image.size, (300, 220))

    def test_orientation_transparency_and_preview_size(self):
        image = Image.new("RGB", (300, 180), "white")
        exif = image.getexif()
        exif[274] = 6
        contents = encode(image, "JPEG", exif=exif)
        self.assertEqual(decode_upload("sideways.jpg", contents).image.size, (180, 300))
        png = Image.new("RGBA", (2500, 500), (0, 0, 0, 0))
        upload = upload_page(png)
        self.assertEqual(max(upload.image.size), MAX_PAGE_SIDE)
        self.assertEqual(upload.image.getpixel((0, 0)), (255, 255, 255))

    def test_oversized_pdf_compression_keeps_native_text_and_page_order(self):
        noise = np.random.default_rng(7).integers(0, 256, (1800, 1800, 3), dtype=np.uint8)
        scan = encode(Image.fromarray(noise), "JPEG", quality=100, subsampling=0)
        printed = native_text_pdf(b"BT /F1 18 Tf 20 200 Td (Selectable text) Tj ET")
        with closing(pdfium.PdfDocument(printed)) as document, BytesIO() as buffer:
            with closing(document[0]) as page:
                image = pdfium.PdfImage.new(document)
                image.load_jpeg(BytesIO(scan), inline=True)
                image.set_matrix(pdfium.PdfMatrix(160, 0, 0, 160, 20, 20))
                page.insert_obj(image)
                page.gen_content()
            with closing(document.new_page(220, 330)):
                pass
            document.save(buffer)
            contents = buffer.getvalue()

        self.assertGreater(len(contents), UPLOAD_COMPRESSION_BYTES)
        upload = load_upload("large.pdf", contents)
        self.assertLessEqual(len(upload.compressed_contents), UPLOAD_COMPRESSION_BYTES)
        self.assertEqual(upload.contents, contents)
        self.assertEqual(upload.page_count, 2)
        self.assertEqual(upload.file_hash, hashlib.sha256(contents).hexdigest())
        with closing(pdfium.PdfDocument(upload.compressed_contents)) as compressed:
            with closing(compressed[0]) as first, closing(first.get_textpage()) as searchable:
                self.assertIn("Selectable text", searchable.get_text_bounded())
            with closing(compressed[1]) as second:
                self.assertEqual(second.get_size(), (220, 330))
        self.assertIsNotNone(upload.page(1).pdf_ink)
        self.assertEqual(upload.page(2).image.getextrema(), ((255, 255),) * 3)

    def test_pdf_page_count_and_selection(self):
        image = Image.new("RGB", (200, 300), "white")
        single = encode(image, "PDF")
        decoded = decode_upload("single.pdf", single)
        self.assertGreater(decoded.image.height, 300)
        self.assertEqual(decoded.file_hash, hashlib.sha256(single).hexdigest())
        second = Image.new("RGB", (240, 160), "black")
        many = encode(image, "PDF", save_all=True, append_images=[second])
        document = load_upload("multiple.pdf", many)
        self.assertEqual(document.page_count, 2)
        self.assertEqual(document.page(1).image.getpixel((4, 4)), (255, 255, 255))
        self.assertEqual(document.page(2).image.getpixel((4, 4)), (0, 0, 0))
        self.assertNotEqual(document.page(1).file_hash, document.page(2).file_hash)
        self.assertEqual(document.page(2).file_hash, decode_upload("copy.pdf", many, 2).file_hash)
        with self.assertRaisesRegex(UploadError, "Specify a page number"):
            decode_upload("multiple.pdf", many)
        with self.assertRaisesRegex(UploadError, "from 1 to 2"):
            document.page(3)

    def test_pdf_native_text_is_kept_in_preview_only(self):
        pdf = native_text_pdf(b"BT /F1 18 Tf 20 200 Td (Only printed text) Tj ET")
        upload = decode_upload("printed.pdf", pdf)
        self.assertTrue(upload.is_pdf)
        self.assertLess(np.asarray(upload.image).min(), 255)
        self.assertEqual(np.asarray(upload.pdf_ink).min(), 255)

    def test_raster_printed_output_is_excluded_from_writer_style(self):
        readings = [
            Reading(0, (0, 0, 70, 18), "Terminal", 0.95),
            Reading(0, (75, 0, 130, 18), "output", 0.95),
        ]
        prepared = Page(
            np.full((40, 160), 255, dtype=np.uint8),
            np.zeros((40, 160), dtype=np.uint8),
            (Region(0, (0, 0, 160, 40)),),
        )
        recognizer = SimpleNamespace(
            engine=SimpleNamespace(hw_cls=object()),
            find_lines=lambda gray: (),
            read=lambda page: readings,
            handwritten_words=lambda page, words: [],
        )
        upload = Upload(Image.new("RGB", (160, 40), "white"), "screen-output")
        with patch("handwriting.pipeline.prepare_page", return_value=prepared):
            result = analyze(upload, recognizer)

        self.assertEqual(result.writer_skip, PDF_WRITER_SKIP)
        self.assertEqual(result.style, {})
        self.assertEqual(result.text, "Terminal output")

    @unittest.skipUnless(installed(), "Local Indra model is required")
    def test_writer_skips_scanned_print_diagram_and_blank_pages(self):
        from app import Check, document_upload_matches, match_page, pdf_writer
        from handwriting.storage import Writer

        model = IndraRecognizer()
        printed = make_page(["The quick brown fox jumps over the lazy dog.",
                             "Printed paragraphs have regular letter shapes."])
        diagram = Image.new("RGB", printed.size, "white")
        draw = ImageDraw.Draw(diagram)
        draw.rectangle((110, 70, 600, 260), outline="black", width=6)
        draw.line((600, 170, 950, 170, 910, 130), fill="black", width=6)
        draw.text((150, 110), "Input signal", font=ImageFont.load_default(size=36), fill="black")
        blank = Image.new("RGB", printed.size, "white")
        contents = encode(printed, "PDF", save_all=True, append_images=[diagram, blank])
        document = load_upload("mixed.pdf", contents)
        checks, refs = {}, []
        for number in range(1, 4):
            upload = document.page(number)
            result = analyze(upload, model)
            self.assertEqual(result.writer_skip, PDF_WRITER_SKIP)
            self.assertFalse(result.style)
            if number == 1:
                self.assertIn("brown fox", result.text)
            checks[number] = Check(result, None, upload.file_hash, None)
            refs.append(Reference("a", "Saved profile", style(0.15), upload.file_hash))
        settings = MatchSettings()
        self.assertIsNone(match_page(checks[1], refs, settings).writer)
        self.assertEqual(pdf_writer(checks, refs, settings), (None, False))
        checks[4] = Check(Analysis(LanguageResult(), style(0.15)), None, "real-page", None)
        self.assertEqual(pdf_writer(checks, refs, settings), (Writer("a", "Saved profile"), False))
        self.assertEqual([entry.page_number for entry in document_upload_matches(checks, Writer("a", "Saved profile"))], [4])

    @unittest.skipUnless(installed(), "Local Indra model is required")
    def test_recovers_handwriting_on_the_same_pdf_page_as_print_and_a_diagram(self):
        sample = DATASET_DIR / "writer-benchmark/pages/csafe-w0022_s03_pPHR_r01.png"
        if not sample.is_file():
            self.skipTest("The local CSAFE benchmark page is required")
        with Image.open(sample) as image:
            image = image.convert("L")
            image.thumbnail((1200, 460))
            mixed = Image.new("RGB", (1380, 900), "white")
            mixed.paste(image.convert("RGB"), (70, 190))
        draw = ImageDraw.Draw(mixed)
        draw.text((80, 50), "Printed caption for the diagram", font=ImageFont.load_default(size=35), fill="black")
        draw.rectangle((90, 675, 1040, 795), outline="black", width=4)
        draw.line((530, 675, 530, 795), fill="black", width=4)
        draw.text((115, 700), "Input signal", font=ImageFont.load_default(size=28), fill="black")

        result = analyze(decode_upload("mixed.pdf", encode(mixed, "PDF")), IndraRecognizer())
        self.assertIsNone(result.writer_skip)
        self.assertIn("cheese", result.handwritten_text.casefold())
        self.assertIn("Printed caption", result.text)
        self.assertNotIn("caption", result.handwritten_text.casefold())
        self.assertNotIn("signal", result.handwritten_text.casefold())
        self.assertTrue(result.style_regions)

    def test_retake_gates(self):
        image = make_page(["Several steady lines of writing", "Good morning and welcome"])
        self.assertIsNone(prepare_page(upload_page(image)).retry)
        self.assertIsNotNone(prepare_page(upload_page(image.filter(ImageFilter.GaussianBlur(12)))).retry)
        self.assertIsNotNone(prepare_page(upload_page(Image.new("RGB", image.size, "white"))).retry)
        self.assertIsNotNone(prepare_page(upload_page(make_page(["a"]))).retry)

    def test_devanagari_scan_needs_both_print_and_ocr_evidence(self):
        ink = np.zeros((60, 200), dtype=np.uint8)
        page = Page(255 - ink, ink, ())

        def print_score(gray, boxes):
            return [0.02] * len(boxes)

        for confidence, expected in ((0.82, False), (0.97, True)):
            with self.subTest(confidence=confidence):
                readings = [Reading(line, (column * 65, line * 25, column * 65 + 60, line * 25 + 20), word, confidence)
                            for line in range(2) for column, word in enumerate(("मराठी", "शाळेत", "पुस्तक"))]
                self.assertEqual(has_typeset_text(page, readings, print_score), expected)


class LanguageTests(unittest.TestCase):
    def test_only_original_languages_are_detected(self):
        self.assertEqual(LANGUAGES, ("English", "Marathi", "Hindi", "Bengali"))
        readings = [
            Reading(index, (0, index * 24, 50, index * 24 + 20), word, 0.95)
            for index, word in enumerate(("ગુજરાતી", "தமிழ்", "తెలుగు", "ಕನ್ನಡ"))
        ]
        result = detect_languages(readings)
        self.assertEqual(result.languages, ())
        self.assertEqual(result.language_percentages, ())

    def test_same_line_language_switches(self):
        words = ["English", "मला", "मराठी", "आवडते", "বাংলা", "আমি", "हिन्दी", "है"]
        readings = [Reading(0, (i * 40, 0, i * 40 + 36, 22), text, 0.90) for i, text in enumerate(words)]
        result = detect_languages(readings)
        self.assertCountEqual(result.languages, ("English", "Marathi", "Hindi", "Bengali"))
        self.assertFalse(result.uncertain_devanagari)
        self.assertEqual(result.regions[1].box, readings[1].box)
        self.assertEqual({language for language, _ in result.language_percentages}, set(result.languages))
        self.assertEqual(sum(percentage for _, percentage in result.language_percentages), 100)

    def test_isolated_word_cannot_resolve_ambiguous_text(self):
        result = detect_languages([
            Reading(0, (0, 0, 40, 20), "भारत", 0.92),
            Reading(0, (50, 0, 90, 20), "सरकार", 0.92),
            Reading(1, (0, 22, 40, 42), "मला", 0.88),
        ])
        self.assertEqual(result.languages, ())
        self.assertTrue(result.uncertain_devanagari)

    def test_sentence_boundaries_keep_hindi_and_marathi_passages_separate(self):
        readings = [Reading(0, (0, 0, 180, 20), "मला हे आवडते। यह मेरा घर है।", 0.91)]
        result = detect_languages(readings)
        self.assertCountEqual(result.languages, ("Marathi", "Hindi"))
        self.assertFalse(result.uncertain_devanagari)

    def test_a_sentence_can_continue_on_the_next_line(self):
        readings = [Reading(0, (0, 0, 120, 20), "निकालासाठी काम करावे", 0.92),
                    Reading(1, (0, 24, 60, 44), "लागेल।", 0.92)]
        self.assertEqual(detect_languages(readings).languages, ("Marathi",))

    def test_repeated_word_does_not_count_as_a_passage(self):
        readings = [Reading(0, (0, 0, 120, 20), "मराठी मराठी मराठी", 0.99)]
        result = detect_languages(readings)
        self.assertEqual(result.languages, ())
        self.assertTrue(result.uncertain_devanagari)

    def test_marathi_passage_ignores_scattered_english_ocr_on_the_page(self):
        readings = [Reading(0, (0, 0, 50, 20), "or", 0.95), Reading(2, (0, 50, 30, 70), "I", 0.96),
                    Reading(3, (0, 75, 200, 95), "शाळेची साहित्याची मागणी पाठवली।", 0.92),
                    Reading(4, (0, 100, 210, 120), "विद्यार्थी प्रतिनिधी पत्र लिहितात।", 0.90)]
        self.assertEqual(detect_languages(readings).languages, ("Marathi",))
        readings.append(Reading(5, (0, 125, 200, 145), "this is another example", 0.90))
        self.assertEqual(detect_languages(readings).languages, ("English", "Marathi"))

    def test_single_confident_ocr_word_does_not_turn_marathi_into_a_mixed_page(self):
        rows = (("शाळेच्या", "विद्यार्थी", "प्रतिनिधी"), ("था", "पत्र", "लिहित", "इन", "दे"),
                ("आम्ही", "तुमच्या", "शाळेसाठी"))
        readings = [Reading(line, (column * 65, line * 25, column * 65 + 60, line * 25 + 20), word, 0.91)
                    for line, words in enumerate(rows) for column, word in enumerate(words)]
        result = detect_languages(readings, hindi_words=frozenset({"था", "इन", "दे"}))
        self.assertEqual(result.languages, ("Marathi",))
        self.assertEqual(result.language_percentages, (("Marathi", 100),))
        self.assertFalse(result.uncertain_devanagari)

    def test_shared_vocabulary_cannot_confirm_a_low_confidence_hindi_marker(self):
        words = ("आम्ही", "तुमच्या", "शाळेसाठी।", "था", "साहित्य", "आवश्यकता")
        readings = [Reading(0, (i * 65, 0, i * 65 + 60, 20), word, 0.61 if word == "था" else 0.90)
                    for i, word in enumerate(words)]
        result = detect_languages(readings, hindi_words=frozenset({"था", "साहित्य", "आवश्यकता"}))
        self.assertEqual(result.languages, ("Marathi",))
        self.assertFalse(result.uncertain_devanagari)

    def test_language_evidence_ignores_isolated_initials(self):
        readings = [Reading(0, (i * 40, 0, i * 40 + 36, 22), text, 0.82)
                    for i, text in enumerate(("ID", "यह", "बहुत", "अच्छी", "है"))]
        self.assertEqual(detect_languages(readings).languages, ("Hindi",))

    def test_script_hints_alone_do_not_claim_bengali_without_bengali_ocr_text(self):
        readings = [Reading(0, (i * 40, 0, i * 40 + 36, 22), "English", 0.90, "Bengali")
                    for i in range(10)]
        readings.extend((Reading(1, (0, 25, 60, 42), "English", 0.91, "Latin"),
                         Reading(2, (0, 45, 60, 62), "writing", 0.91, "Latin")))
        result = detect_languages(readings)
        self.assertEqual(result.languages, ("English",))
        self.assertEqual(result.language_percentages, (("English", 100),))

    def test_conflicting_script_hints_do_not_promote_weak_bengali_text(self):
        readings = [
            Reading(0, (0, 0, 40, 20), "আবাসে", 0.55, "Bengali"),
            Reading(0, (50, 0, 90, 20), "পরির", 0.55, "Bengali"),
        ]
        readings.extend(
            Reading(1, (i * 40, 25, i * 40 + 36, 42), "", 0.0, "Devanagari")
            for i in range(10)
        )
        result = detect_languages(readings)
        self.assertNotIn("Bengali", result.languages)
        self.assertTrue(result.uncertain_devanagari)

    def test_unavailable_optional_models_do_not_abort_pdf_analysis(self):
        from app import check_page

        class FixtureRecognizer:
            def find_lines(self, _gray):
                return ()

            def read(self, _page):
                return [Reading(0, (20, 20, 100, 50), "handwriting", 0.95)]

            def handwritten_words(self, _page, readings):
                return readings

            def handwritten_passages(self, _page):
                return []

        upload = decode_upload("notes.pdf", encode(make_page(["Handwriting sample"]), "PDF"))

        def unavailable_digit(*_args):
            raise DigitModelUnavailable(Path("mnist-digits.onnx"), "access denied")

        def unavailable_characters(*_args):
            raise DigitModelUnavailable(Path("english-characters.onnx"), "access denied")

        with (patch("app.recognizer", return_value=FixtureRecognizer()),
              patch("handwriting.pipeline.load_digit_model", side_effect=unavailable_digit),
              patch("handwriting.pipeline.load_character_model", side_effect=unavailable_characters)):
            check = check_page(upload)

        result = check.analysis
        self.assertIsNone(check.language_notice)
        self.assertIsNone(result.model_notice)
        self.assertEqual(result.text, "handwriting")

    @unittest.skipUnless(installed(), "Download the OCR models to run the model integration check.")
    def test_local_ocr_multi_script_fixture(self):
        font_path = Path("C:/Windows/Fonts/Nirmala.ttc")
        if not font_path.is_file():
            self.skipTest("The printed integration fixture needs the Nirmala font.")
        model = IndraRecognizer()
        for lines, languages, uncertain in (
            (["Hello English    पण आपण    কলম ফল জল", "Here is a second line with some writing"],
             ("English", "Marathi", "Bengali"), False),
            (["यह बात सच है।    पण आपण परत जाऊ.", "वह मेरे साथ है।    मला परत जायचे आहे."],
             ("Hindi", "Marathi"), False),
            (["कमल नगर भवन"], (), True),
        ):
            with self.subTest(languages=languages, uncertain=uncertain):
                result = analyze(upload_page(make_page(lines, font_path)), model)
                self.assertIsNone(result.retry)
                self.assertCountEqual(result.languages.languages, languages)
                self.assertEqual(result.languages.uncertain_devanagari, uncertain)

    @unittest.skipUnless(installed(), "Download the OCR models to run the model integration check.")
    def test_local_hindi_and_bengali_samples_are_not_confused(self):
        model = IndraRecognizer()
        pages = Path(__file__).resolve().parents[1] / "data" / "multilingual-test" / "pages"
        hindi = analyze(load_upload("hindi-03.jpg", (pages / "hindi-03.jpg").read_bytes()), model)
        self.assertNotIn("Bengali", hindi.languages.languages)
        self.assertTrue(hindi.languages.uncertain_devanagari)
        for page_number in range(1, 6):
            with self.subTest(page=page_number):
                page = pages / f"bengali-{page_number:02}.jpg"
                result = analyze(load_upload(page.name, page.read_bytes()), model)
                self.assertIn("Bengali", result.languages.languages)


class MatchingTests(unittest.TestCase):
    def test_similarity_must_exceed_eighty_percent(self):
        settings = MatchSettings(min_score=0.70)
        self.assertIsNone(choose_writer([Candidate("a", "First", 0.80, 5, True)], settings))
        self.assertIsNotNone(choose_writer([Candidate("a", "First", 0.81, 5, True)], settings))

    def test_separate_letters_support_style_ranking_without_matching_words(self):
        ink = np.zeros((24, 48), dtype=np.uint8)
        ink[4:19, 2:6] = 1
        ink[10:20, 10:16] = 1
        ink[3:16, 20:24] = 1
        page = Page(255 - 255 * ink, ink, ())
        letters = extract_letter_styles(page, [Reading(0, (0, 0, 25, 24), "abc", 0.95)] * 2)
        self.assertEqual(set(letters), {"Letter:a", "Letter:b", "Letter:c"})
        self.assertFalse(extract_letter_styles(page, [Reading(0, (0, 0, 25, 24), "abcd", 0.95)]))
        weaker_reading = [Reading(0, (0, 0, 25, 24), "abc", 0.72)]
        self.assertFalse(extract_letter_styles(page, weaker_reading))
        classifier = SimpleNamespace(agrees=lambda images, labels: np.array([label != "b" for label in labels]))
        self.assertEqual(set(extract_letter_styles(page, weaker_reading, classifier)), {"Letter:a", "Letter:c"})
        query = {**style(0.15), **letters}
        altered = {letter: [[0.95] * VECTOR_SIZE] * 2 for letter in letters}
        references = [Reference("a", "Similar letters", query), Reference("b", "Different letters", style(0.15) | altered)]
        ranking = rank_writers(query, references, MatchSettings())
        self.assertEqual(choose_writer(ranking, MatchSettings()).writer_id, "a")
        self.assertFalse(rank_writers(letters, references, MatchSettings()))

    def test_pdf_page_assignments_leave_low_confidence_as_unknown(self):
        from app import Check, page_writer_assignments
        settings = MatchSettings()
        references = [Reference("a", "Samarth", style(0.15))]
        checks = {1: Check(Analysis(LanguageResult(), style(0.95)), None, "page-1", None)}

        self.assertEqual(page_writer_assignments(checks, references, settings), [(1, ())])

    def test_writer_matching_compares_the_same_handwritten_digit(self):
        query = {"Digit:0": style(0.15)["Latin"], "Digit:1": style(0.70)["Latin"]}
        other_digits = {"Digit:0": style(0.70)["Latin"], "Digit:1": style(0.15)["Latin"]}
        references = [Reference("target", "Writer", query), Reference("other", "Other", other_digits)]
        settings = MatchSettings(min_score=0.97)
        match = choose_writer(rank_writers(query, references, settings), settings)
        self.assertIsNotNone(match)
        self.assertEqual(match.writer_id, "target")
        self.assertTrue(match.numeric_only)
        self.assertFalse(rank_writers({"Digit:0": query["Digit:0"]}, references, settings))

    def test_writer_matching_preserves_distinct_digit_styles_in_one_profile(self):
        def digits(zero, one):
            return {"Digit:0": style(zero)["Latin"], "Digit:1": style(one)["Latin"]}

        first, second = digits(0.20, 0.32), digits(0.75, 0.88)
        references = [Reference("target", "Writer A", first), Reference("target", "Writer A", second),
                      Reference("other", "Writer B", digits(0.23, 0.35)),
                      Reference("other", "Writer B", digits(0.72, 0.85))]
        settings = MatchSettings()
        for variant in (first, second):
            with self.subTest(variant=variant):
                match = choose_writer(rank_writers(variant, references, settings), settings)
                self.assertIsNotNone(match)
                self.assertEqual(match.writer_id, "target")

    def test_confirmed_single_writer_fills_unmatched_pages_but_not_output_pages(self):
        from app import Check, PRINT_OUTPUT_LABEL, Writer, page_writer_assignments, pdf_match

        writer = Writer("a", "Aryan")
        references = [Reference(writer.id, writer.name, style(0.15), "page-1"),
                      Reference("b", "Other writer", style(0.95), "external-page")]
        checks = {
            1: Check(Analysis(LanguageResult(), style(0.15)), None, "page-1", None),
            2: Check(Analysis(LanguageResult(), style(0.95)), None, "page-2", None),
            4: Check(
                Analysis(LanguageResult(), {}, text="Program output", writer_skip=PDF_WRITER_SKIP, printed_output=True),
                None,
                "page-4",
                None,
            ),
        }

        self.assertTrue(pdf_match(checks, references, MatchSettings())[1])
        confirmed, conflict = pdf_match(checks, references, MatchSettings(), same_writer_confirmed=True)
        self.assertFalse(conflict)
        self.assertTrue(confirmed.confirmed_pdf)
        self.assertEqual(confirmed.writer, writer)
        self.assertEqual(
            page_writer_assignments(checks, references, MatchSettings(), fallback_writer=writer, confirmed_pdf=True),
            [(1, ("Aryan",)), (2, ("Aryan",)), (4, (PRINT_OUTPUT_LABEL,))],
        )
        references.append(Reference("b", "Other writer", style(0.95), "page-2"))
        conflicting, conflict = pdf_match(checks, references, MatchSettings(), same_writer_confirmed=True)
        self.assertTrue(conflict)
        self.assertIsNone(conflicting.writer)

    def test_pdf_page_assignments_label_printed_output_separately(self):
        from app import Check, PRINT_OUTPUT_LABEL, match_page, page_writer_assignments

        settings = MatchSettings()
        references = [Reference("a", "Writer", style(0.15))]
        check = Check(
            Analysis(LanguageResult(), style(0.15), text="Printed code output", writer_skip=PDF_WRITER_SKIP,
                     printed_output=True),
            None,
            "output-page",
            None,
        )
        self.assertEqual(page_writer_assignments({4: check}, references, settings),
                         [(4, (PRINT_OUTPUT_LABEL,))])

        saved_check = Check(Analysis(LanguageResult(), style(0.15)), None, "saved-output", None)
        self.assertEqual(match_page(saved_check, references, settings, output_hashes={"saved-output"}).writer, None)
        self.assertEqual(page_writer_assignments({5: saved_check}, references, settings, {"saved-output"}),
                         [(5, (PRINT_OUTPUT_LABEL,))])

    def test_ocr_text_without_a_writer_match_is_not_output_evidence(self):
        from app import Check, is_print_output

        unclear = Analysis(LanguageResult(), {}, text="Detected text from a scan", writer_skip=PDF_WRITER_SKIP)
        self.assertFalse(is_print_output(Check(unclear, None, "unclear", None)))

    def test_pdf_page_assignments_identify_different_writers(self):
        from app import Check, page_writer_assignments

        settings = MatchSettings()
        references = [Reference("a", "Samarth", style(0.15)), Reference("b", "Harsh Satpute", style(0.70))]
        checks = {
            1: Check(Analysis(LanguageResult(), references[0].style), None, "page-1", None),
            2: Check(Analysis(LanguageResult(), {}), None, "diagram-page", None),
            3: Check(Analysis(LanguageResult(), references[1].style), None, "page-3", None),
        }

        self.assertEqual(
            page_writer_assignments(checks, references, settings),
            [(1, ("Samarth",)), (3, ("Harsh Satpute",))],
        )

    def test_complementary_samples_match_different_text_on_one_profile(self):
        settings = MatchSettings()
        first = Reference("a", "Writer A", style(0.15))
        second = Reference("a", "Writer A", style(0.70))
        other = Reference("b", "Writer B", style(0.40))
        query = {"Latin": first.style["Latin"] + second.style["Latin"]}
        self.assertIsNone(choose_writer(rank_writers(query, [first, other], settings), settings))
        ranked = rank_writers(query, [first, second, other], settings)
        self.assertEqual([candidate.writer_id for candidate in ranked], ["a", "b"])
        self.assertEqual(choose_writer(ranked, settings).writer_id, "a")
        self.assertIsNone(choose_writer(rank_writers(style(0.95), [first, second, other], settings), settings))

    def test_mixed_writers_need_separate_groups_of_comparable_handwriting(self):
        settings = MatchSettings()
        first, second = Reference("a", "First", style(0.15)), Reference("b", "Second", style(0.70))
        regions = tuple(StyleRegion((20 * word, 50 * row, 20 * word + 15, 50 * row + 28),
                                    "Latin", [value] * VECTOR_SIZE, row)
                        for row, value in enumerate((0.15, 0.70, 0.15, 0.70)) for word in range(5))
        self.assertEqual({match.writer_id for match in find_mixed_writers(regions, [first, second], settings)}, {"a", "b"})
        self.assertEqual(find_mixed_writers(regions, [first], settings), ())
        one_writer = tuple(region for region in regions if region.line % 2 == 0)
        self.assertEqual(find_mixed_writers(one_writer, [first, second], settings), ())

    def test_cached_reference_without_fingerprint_can_still_be_matched(self):
        legacy = SimpleNamespace(writer_id="a", name="First", style=style(0.15), file_hash="original")
        fingerprint = page_fingerprint(make_page(["Sample handwriting for the reference"]))
        self.assertIsNone(find_saved_page("different", fingerprint, [legacy]))
        self.assertIs(find_saved_page("original", fingerprint, [legacy]), legacy)
        settings = MatchSettings()
        ranked = rank_writers(style(0.15), [legacy], settings)
        self.assertEqual(choose_writer(ranked, settings).writer_id, legacy.writer_id)

    def test_shared_script_and_competing_writer(self):
        settings = MatchSettings()
        query = {**style(0.14), **style(0.8, "Bengali")}
        first = Reference("a", "First", style(0.15))
        far = Reference("b", "Second", style(0.50))
        ranked = rank_writers(query, [first, far], settings)
        self.assertEqual(choose_writer(ranked, settings).writer_id, "a")
        self.assertTrue(ranked[0].shared_script)
        close = Reference("b", "Second", style(0.14))
        self.assertIsNone(choose_writer(rank_writers(query, [first, close], settings), settings))
        self.assertIsNone(choose_writer(rank_writers(style(0.88), [first], settings), settings))
        self.assertEqual(rank_writers(query, [Reference("c", "Third", style(0.8, "Devanagari"))], settings), [])

    def test_one_repeated_shape_does_not_match_a_different_page(self):
        settings = MatchSettings()
        query = {"Latin": [[0.15] * 32 for _ in range(6)]}
        mixed = {"Latin": query["Latin"] + [[0.68] * 32 for _ in range(4)]}
        reference = Reference("a", "First", mixed)
        self.assertIsNone(choose_writer(rank_writers(query, [reference], settings), settings))

    def test_pdf_aggregates_short_pages_and_rejects_conflicting_writers(self):
        from app import Check, pdf_writer

        settings = MatchSettings()
        references = [Reference("a", "First", style(0.15)), Reference("b", "Second", style(0.70))]
        short = Analysis(LanguageResult(), {"Latin": [[0.15] * VECTOR_SIZE]}, "A single word")
        distinct = {page: Check(short, None, str(page), None) for page in range(1, 4)}
        writer, conflict = pdf_writer(distinct, references, settings)
        self.assertEqual(writer.name, "First")
        self.assertFalse(conflict)

        repeated = dict.fromkeys(distinct, distinct[1])
        self.assertEqual(pdf_writer(repeated, references, settings), (None, False))

        same_writer = {
            page: Check(Analysis(LanguageResult(), references[0].style), None, str(page), None)
            for page in range(1, 3)
        }
        writer, conflict = pdf_writer(same_writer, references, settings)
        self.assertEqual(writer.name, "First")
        self.assertFalse(conflict)

        different = {page: Check(Analysis(LanguageResult(), reference.style), None, str(page), None)
                     for page, reference in enumerate(references, 1)}
        self.assertEqual(pdf_writer(different, references, settings), (None, True))

    def test_pdf_requires_combined_evidence_not_one_matching_page(self):
        from app import Check, pdf_writer

        settings = MatchSettings()
        references = [Reference("a", "First", style(0.15)), Reference("b", "Second", style(0.70))]
        checks = {
            1: Check(Analysis(LanguageResult(), style(0.15)), None, "matching-page", None),
            **{
                page: Check(Analysis(LanguageResult(), style(0.95)), None, f"unrelated-{page}", None)
                for page in range(2, 12)
            },
        }

        self.assertEqual(pdf_writer(checks, references, settings), (None, False))

    def test_pdf_preserves_confirmed_writer_for_page_awaiting_style_review(self):
        from app import Check, match_page, page_writer_assignments, pdf_match

        settings = MatchSettings()
        review = tuple(StyleRegion((0, line * 25, 50, line * 25 + 20), "Devanagari", [0.6] * VECTOR_SIZE, line)
                       for line in range(3))
        checks = {
            1: Check(Analysis(LanguageResult(("English",)), style(0.15)), None, "english-page", None),
            2: Check(Analysis(LanguageResult(("Marathi",)), {}, writer_skip=PDF_WRITER_SKIP,
                              reference_review_regions=review), None, "marathi-page", None),
        }
        references = [Reference("english-writer", "First writer", style(0.15), "english-page"),
                      Reference("marathi-writer", "Krishna", style(0.6, "Devanagari"), "separate-sample")]
        reviewed = match_page(checks[2], references, settings)
        self.assertEqual(reviewed.suggested_writer.name, "Krishna")
        self.assertIsNone(reviewed.writer)
        match, conflict = pdf_match(checks, references, settings)
        self.assertIsNone(match.suggested_writer)
        self.assertFalse(conflict)
        self.assertEqual(page_writer_assignments(checks, references, settings),
                         [(1, ("First writer",)), (2, ())])

        references.append(Reference("marathi-writer", "Krishna", style(0.6, "Devanagari"), "marathi-page"))
        match, conflict = pdf_match(checks, references, settings)
        self.assertIsNone(match.suggested_writer)
        self.assertTrue(conflict)
        self.assertEqual(page_writer_assignments(checks, references, settings),
                         [(1, ("First writer",)), (2, ("Krishna",))])

    def test_saved_writer_cannot_override_a_page_in_an_unsupported_script(self):
        from app import Check, pdf_match

        english = Check(Analysis(LanguageResult(("English",)), style(0.15)), None, "english-page", None)
        marathi = Check(Analysis(LanguageResult(("Marathi",)), style(0.60, "Devanagari")), None, "marathi-page", None)
        first = Reference("a", "Saundarya", english.analysis.style, "separate-english-sample")
        second = Reference("b", "Krishna", marathi.analysis.style, marathi.file_hash)
        for pages in ((english, marathi), (marathi, english)):
            with self.subTest(first_page=pages[0].file_hash):
                checks = dict(enumerate(pages, 1))
                match, conflict = pdf_match(checks, [first, second], MatchSettings(), same_writer_confirmed=True)
                self.assertTrue(conflict)
                self.assertIsNone(match.writer)

        bilingual_reference = Reference("b", "Krishna", english.analysis.style, "krishna-english-sample")
        match, conflict = pdf_match({1: english, 2: marathi}, [second, bilingual_reference], MatchSettings(),
                                    same_writer_confirmed=True)
        self.assertFalse(conflict)
        self.assertTrue(match.confirmed_pdf)

    def test_unresolved_devanagari_does_not_block_saving_alongside_english(self):
        from app import Check, pdf_profile_warning

        file = UploadFile("file", "mixed.pdf", 1)
        analysis = Analysis(LanguageResult(("English",), uncertain_devanagari=True), style(0.15))
        checks = {1: Check(analysis, None, "file", None)}
        self.assertIsNone(pdf_profile_warning(file, checks, False))




class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = SampleStore(self.root)
        self.page = upload_page(make_page(["First fixture for saving", "More lines to compare"]))
        self.second = upload_page(make_page(["Another page from the same writer", "Different writing on this page"]))

    def test_register_confirm_and_reopen(self):
        saved = self.store.save(self.page, " Sample  Writer ", LanguageResult(), style(0.15))
        duplicate = self.store.save(self.page, "sample writer", LanguageResult(), style(0.15))
        self.assertTrue(duplicate.already_saved)
        with self.assertRaises(DuplicatePage):
            self.store.save(self.page, "Different writer", LanguageResult(), style(0.15))
        with self.assertRaises(ConfirmWriter) as confirmation:
            self.store.save(self.second, "SAMPLE WRITER", LanguageResult(), style(0.15))
        self.assertEqual(confirmation.exception.writer.id, saved.writer.id)
        self.store.save(self.second, "Sample Writer", LanguageResult(), style(0.15), saved.writer.id)
        reopened = SampleStore(self.root)
        self.assertEqual(len(reopened.references()), 2)
        self.assertEqual(len(list(reopened.samples.glob("*.png"))), 2)

    def test_output_references_persist_separately_from_writer_profiles(self):
        source = UploadFile("whole-pdf", "aryan.pdf", 5)
        file_hash = pdf_page_hash(source.file_hash, source.page_count, 4)
        upload = Upload(self.page.image, file_hash)

        self.assertTrue(self.store.save_output_reference(upload, source, 4, "Program output example"))
        self.assertFalse(self.store.save_output_reference(upload, source, 4, "Program output example"))
        reopened = SampleStore(self.root)

        references = reopened.output_references()
        self.assertEqual([(item.filename, item.page_number, item.text) for item in references],
                         [("aryan.pdf", 4, "Program output example")])
        self.assertTrue(references[0].image_path.is_file())
        self.assertEqual(reopened.output_reference_hashes(), {file_hash})
        self.assertFalse(reopened.references())
        self.assertFalse(reopened.registered_writers())

    def test_confirmed_original_pdf_is_saved_and_reopened(self):
        source = UploadFile("whole-pdf", "notes.pdf", 1)
        original_pdf = b"%PDF-1.4 confirmed upload"
        upload = Upload(self.page.image, pdf_page_hash(source.file_hash, source.page_count, 1))
        saved = self.store.save(
            upload,
            "Writer",
            LanguageResult(),
            style(0.15),
            source=source,
            original_pdf=original_pdf,
        )

        reopened = SampleStore(self.root)
        self.assertEqual(reopened.original_pdf(source.file_hash), original_pdf)
        self.assertEqual(
            reopened.uploads_for_writer(saved.writer.id, confirmed_only=True)[0].file_hash,
            source.file_hash,
        )

    def test_confirmed_output_replaces_writer_attribution(self):
        source = UploadFile("whole-pdf", "numbered.pdf", 7)
        page = 7
        upload = Upload(self.page.image, pdf_page_hash(source.file_hash, source.page_count, page))
        writer = self.store.save(upload, "Writer", LanguageResult(), style(0.15), source=source, page_number=page).writer
        self.assertTrue(self.store.save_output_reference(upload, source, page, "Output", replace_writer=True))
        self.store.record_upload(source, [UploadMatch(page, writer.id, MatchEvidence.CONFIRMED)])
        self.assertFalse(self.store.references())
        self.assertFalse(self.store.uploads_for_writer(writer.id))
        self.assertTrue(self.store.output_references()[0].image_path.is_file())
        self.store.mark_handwritten(source, (page,))
        self.assertFalse(self.store.output_references())
        self.assertEqual(self.store.handwritten_page_hashes(), {upload.file_hash})
        self.assertEqual([ref.writer_id for ref in self.store.references()], [writer.id])
        self.assertEqual(self.store.uploads_for_writer(writer.id), [WriterUpload("numbered.pdf", 7, (7,))])

    def test_approved_batch_rolls_back_if_any_page_is_output(self):
        writer = self.store.save(self.page, "Writer", LanguageResult(), style(0.15)).writer
        source = UploadFile("approved-pdf", "notes.pdf", 2)
        first = Upload(self.page.image, pdf_page_hash(source.file_hash, source.page_count, 1))
        second = Upload(self.page.image, pdf_page_hash(source.file_hash, source.page_count, 2))
        self.store.save_output_reference(second, source, 2, "Output")
        pages = [(1, first, LanguageResult(), style(0.15)), (2, second, LanguageResult(), style(0.15))]
        with self.assertRaisesRegex(ValueError, "labeled as output"):
            self.store.save_confirmed_pages(pages, writer, source)
        self.assertEqual(len(self.store.references()), 1)
        self.assertFalse(self.store.uploads_for_writer(writer.id))
        self.assertEqual(len(list(self.store.samples.glob("*.png"))), 1)

    def test_single_writer_pdf_save_rejects_a_second_profile(self):
        source = UploadFile("mixed-writer-pdf", "notes.pdf", 2)
        first = Upload(self.page.image, pdf_page_hash(source.file_hash, source.page_count, 1))
        second = Upload(self.second.image, pdf_page_hash(source.file_hash, source.page_count, 2))
        self.store.save(first, "Writer A", LanguageResult(("English",)), style(0.15),
                        source=source, page_number=1, single_writer=True)
        with self.assertRaisesRegex(ValueError, "Different writers"):
            self.store.save(second, "Writer B", LanguageResult(("Marathi",)), style(0.25, "Devanagari"),
                            source=source, page_number=2, single_writer=True)
        self.assertEqual([reference.name for reference in self.store.references()], ["Writer A"])

    def test_upload_history_groups_pages_by_writer_and_preserves_stronger_matches(self):
        first = self.store.save(self.page, "First writer", LanguageResult(), style(0.15)).writer
        second = self.store.save(self.second, "Second writer", LanguageResult(), style(0.25)).writer
        file = UploadFile("whole-pdf", "notes.pdf", 4)
        matches = [UploadMatch(1, first.id, MatchEvidence.CONFIRMED),
                   UploadMatch(2, first.id, MatchEvidence.PDF),
                   UploadMatch(4, second.id, MatchEvidence.PAGE)]
        self.store.record_upload(file, matches)
        self.store.record_upload(file, matches)
        self.store.record_upload(file, [UploadMatch(4, first.id, MatchEvidence.PDF)])
        self.store.record_upload(file, [UploadMatch(2, second.id, MatchEvidence.PAGE)])

        reopened = SampleStore(self.root)
        self.assertEqual(reopened.uploads_for_writer(first.id), [WriterUpload("notes.pdf", 4, (1,))])
        self.assertEqual(reopened.uploads_for_writer(second.id), [WriterUpload("notes.pdf", 4, (2, 4))])
        self.assertEqual(len(reopened.references()), 2)

    def test_upload_history_migrates_and_keeps_both_writers_on_a_page(self):
        first = self.store.save(self.page, "First writer", LanguageResult(), style(0.15)).writer
        second = self.store.save(self.second, "Second writer", LanguageResult(), style(0.25)).writer
        file = UploadFile("old-pdf", "old.pdf", 2)
        self.store.record_upload(file, [UploadMatch(1, first.id, MatchEvidence.CONFIRMED)])
        with closing(self.store.connect()) as db, db:
            db.execute("ALTER TABLE uploaded_pages RENAME TO uploaded_pages_new")
            db.execute("""CREATE TABLE uploaded_pages (
                file_hash TEXT NOT NULL REFERENCES uploaded_files(file_hash) ON DELETE CASCADE,
                page_number INTEGER NOT NULL,
                writer_id TEXT NOT NULL REFERENCES writers(id) ON DELETE CASCADE,
                evidence INTEGER NOT NULL CHECK (evidence BETWEEN 1 AND 3),
                PRIMARY KEY (file_hash, page_number))""")
            db.execute("INSERT INTO uploaded_pages SELECT * FROM uploaded_pages_new")
            db.execute("DROP TABLE uploaded_pages_new")

        reopened = SampleStore(self.root)
        self.assertEqual(reopened.uploads_for_writer(first.id), [WriterUpload("old.pdf", 2, (1,))])
        mixed = [UploadMatch(1, writer.id, MatchEvidence.MIXED_PAGE) for writer in (first, second)]
        reopened.record_upload(file, mixed)
        reopened.record_upload(file, mixed)
        reopened.record_upload(file, [UploadMatch(1, first.id, MatchEvidence.PDF)])
        for writer in (first, second):
            self.assertEqual(reopened.uploads_for_writer(writer.id), [WriterUpload("old.pdf", 2, (1,))])

    def test_pdf_recheck_clears_old_inference_and_keeps_saved_references(self):
        saved = self.store.save(self.page, "First writer", LanguageResult(), style(0.15))
        file = UploadFile("whole-pdf", "notes.pdf", 2)
        self.store.record_upload(file, [UploadMatch(1, saved.writer.id, MatchEvidence.CONFIRMED),
                                        UploadMatch(2, saved.writer.id, MatchEvidence.PDF)])
        self.store.record_upload(file, [], replace_file_matches=True)

        self.assertEqual(self.store.uploads_for_writer(saved.writer.id), [WriterUpload("notes.pdf", 2, (1,))])
        self.assertEqual(len(self.store.references()), 1)

    def test_reexported_page_matches_the_saved_writer(self):
        saved = self.store.save(self.page, "Sample Writer", LanguageResult(), style(0.15))
        for file_format, suffix in (("PDF", "pdf"), ("JPEG", "jpg")):
            converted = decode_upload(f"copy.{suffix}", encode(self.page.image, file_format))
            self.assertNotEqual(converted.file_hash, self.page.file_hash)
            reference = find_saved_page(converted.file_hash, page_fingerprint(converted.image), self.store.references())
            self.assertIsNotNone(reference)
            self.assertEqual(reference.writer_id, saved.writer.id)
        other = find_saved_page(self.second.file_hash, page_fingerprint(self.second.image), self.store.references())
        self.assertIsNone(other)

    def test_rollback_and_orphan_recovery(self):
        with self.assertRaises(ValueError):
            self.store.save(self.page, "Broken", LanguageResult(), style(np.nan))
        with closing(self.store.connect()) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM writers").fetchone()[0], 0)
        self.assertEqual(list(self.store.samples.iterdir()), [])
        orphan = self.store.samples / ("a" * 32 + ".png")
        orphan.write_bytes(b"interrupted save")
        SampleStore(self.root)
        self.assertFalse(orphan.exists())

    def test_concurrent_duplicate(self):
        def save(_):
            return self.store.save(self.page, "One", LanguageResult(), style(0.15))
        with ThreadPoolExecutor(max_workers=3) as executor:
            saved = list(executor.map(save, range(3)))
        self.assertEqual(sum(sample.already_saved for sample in saved), 2)
        self.assertEqual(len(self.store.references()), 1)

    def test_different_pages_of_the_same_pdf_can_be_saved(self):
        pdf = encode(self.page.image, "PDF", save_all=True, append_images=[self.second.image])
        document = load_upload("notes.pdf", pdf)
        languages = LanguageResult()
        first = self.store.save(document.page(1), "One", languages, style(0.15))
        second = self.store.save(document.page(2), "One", languages, style(0.15), first.writer.id)
        self.assertFalse(second.already_saved)
        reopened = SampleStore(self.root)
        duplicate = reopened.save(decode_upload("copy.pdf", pdf, 2), "One", languages, style(0.15))
        self.assertTrue(duplicate.already_saved)
        self.assertEqual(len(reopened.references()), 2)

    def test_refreshes_saved_features_without_changing_the_reference(self):
        saved = self.store.save(self.page, "One", LanguageResult(), style(0.15))
        with closing(self.store.connect()) as db, db:
            db.execute("UPDATE samples SET model_version = ?", (LEGACY_MODEL_VERSION,))
        self.assertEqual(self.store.references()[0].style, style(0.15))

        self.store.refresh_references(lambda upload: Analysis(LanguageResult(("English",)), style(0.25)))
        reference = self.store.references()[0]
        self.assertEqual(reference.style, style(0.25))
        self.assertEqual(reference.writer_id, saved.writer.id)
        self.assertEqual(reference.file_hash, self.page.file_hash)
        self.assertEqual(len(list(self.store.samples.glob("*.png"))), 1)
        with closing(self.store.connect()) as db:
            self.assertEqual(db.execute("SELECT model_version FROM samples").fetchone()[0], MODEL_VERSION)

    def test_verified_pdf_page_is_listed_under_writer_without_a_document_match(self):
        contents = encode(self.page.image, "PDF", save_all=True, append_images=[self.second.image])
        document = load_upload("notes.pdf", contents)
        file = UploadFile(document.file_hash, "notes.pdf", 2)
        saved = self.store.save(document.page(2), "Prakash", LanguageResult(), style(0.15),
                                source=file, page_number=2)

        self.store.record_upload(file, [], replace_file_matches=True)
        self.assertEqual(self.store.uploads_for_writer(saved.writer.id), [WriterUpload("notes.pdf", 2, (2,))])
        self.assertEqual(len(self.store.references()), 1)


class MongoStorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enable_gridfs_integration()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.client = mongomock.MongoClient()
        self.store = MongoSampleStore("mongodb://localhost", client=self.client)
        self.page = upload_page(make_page(["First Mongo sample for saving", "More lines to compare"]))

    def test_writer_sample_and_approved_pdf_persist_in_gridfs(self):
        source = UploadFile("whole-pdf", "notes.pdf", 1)
        upload = Upload(self.page.image, pdf_page_hash(source.file_hash, source.page_count, 1))
        original_pdf = b"%PDF-1.4 confirmed upload"

        saved = self.store.save(
            upload,
            "Mongo Writer",
            LanguageResult(),
            style(0.15),
            source=source,
            original_pdf=original_pdf,
        )

        self.assertEqual(self.store.original_pdf(source.file_hash), original_pdf)
        self.assertEqual(
            self.store.uploads_for_writer(saved.writer.id, confirmed_only=True)[0].file_hash,
            source.file_hash,
        )
        reopened = MongoSampleStore("mongodb://localhost", client=self.client)
        self.assertEqual(reopened.registered_writers(), [saved.writer])
        self.assertEqual(len(reopened.references()), 1)
        self.assertEqual(reopened.languages_for_writer(saved.writer.id), ())

    def test_migration_copies_sqlite_metadata_and_images_idempotently(self):
        sqlite_store = SampleStore(self.root)
        source = UploadFile("migration-pdf", "local.pdf", 2)
        upload = Upload(self.page.image, pdf_page_hash(source.file_hash, source.page_count, 1))
        output_page = Upload(self.page.image, pdf_page_hash(source.file_hash, source.page_count, 2))
        original_pdf = b"%PDF-1.4 local confirmed file"
        saved = sqlite_store.save(
            upload,
            "Local Writer",
            LanguageResult(),
            style(0.15),
            source=source,
            original_pdf=original_pdf,
        )
        sqlite_store.save_output_reference(output_page, source, 2, "Generated output")

        first = self.store.migrate_from_sqlite(self.root)
        second = self.store.migrate_from_sqlite(self.root)
        preview = migration_preview(self.root)

        self.assertEqual(preview["original_pdfs"], 1)
        self.assertEqual(first["writers_migrated"], 1)
        self.assertEqual(first["writer_samples_migrated"], 1)
        self.assertEqual(second["writers_skipped"], 1)
        self.assertEqual(second["writer_samples_skipped"], 1)
        self.assertEqual(first["output_samples_migrated"], 1)
        self.assertEqual(second["output_samples_skipped"], 1)
        self.assertEqual([writer.name for writer in self.store.registered_writers()], ["Local Writer"])
        self.assertEqual(len(self.store.references()), 1)
        self.assertEqual(self.store.output_reference_hashes(), {output_page.file_hash})
        self.assertEqual(self.store.original_pdf(source.file_hash), original_pdf)
        self.assertEqual(self.store.uploads_for_writer(saved.writer.id, confirmed_only=True)[0].file_hash,
                         source.file_hash)

    def test_migration_relinks_samples_when_writer_name_already_exists_in_mongodb(self):
        sqlite_store = SampleStore(self.root)
        source = UploadFile("same-name-migration", "local.pdf", 1)
        upload = Upload(self.page.image, pdf_page_hash(source.file_hash, source.page_count, 1))
        sqlite_store.save(upload, "Local Writer", LanguageResult(), style(0.15), source=source)

        with closing(sqlite_store.connect()) as db:
            db.row_factory = sqlite3.Row
            writer = db.execute("SELECT * FROM writers").fetchone()
            sample = db.execute("SELECT * FROM samples").fetchone()
            page = db.execute("SELECT * FROM uploaded_pages").fetchone()
            local_writer_id = writer["id"]
            atlas_writer_id = "atlas-writer-id"
            self.store.writers.insert_one({
                "_id": atlas_writer_id,
                "display_name": writer["display_name"],
                "name_key": writer["name_key"],
                "created_at": writer["created_at"],
            })
            image_path = self.root / sample["image_path"]
            image_file_id = self.store._store_file(
                image_path.read_bytes(),
                image_path.name,
                "image/png",
                {"kind": "writer_sample", "file_hash": sample["file_hash"], "writer_id": local_writer_id},
            )
            self.store.samples.insert_one({
                "_id": sample["id"],
                "writer_id": local_writer_id,
                "image_file_id": image_file_id,
                "file_hash": sample["file_hash"],
                "languages_json": sample["languages_json"],
                "features_json": sample["features_json"],
                "model_version": sample["model_version"],
                "created_at": sample["created_at"],
            })
            legacy_page_id = f"{page['file_hash']}:{page['page_number']}:{local_writer_id}"
            self.store.uploaded_pages.insert_one({
                "_id": legacy_page_id,
                "file_hash": page["file_hash"],
                "page_number": page["page_number"],
                "writer_id": local_writer_id,
                "evidence": page["evidence"],
            })

        result = self.store.migrate_from_sqlite(self.root)

        migrated_sample = self.store.samples.find_one({"_id": sample["id"]})
        self.assertEqual(migrated_sample["writer_id"], atlas_writer_id)
        self.assertEqual(result["writer_samples_relinked"], 1)
        references = self.store.references()
        self.assertEqual(len(references), 1)
        self.assertEqual(references[0].writer_id, atlas_writer_id)
        self.assertIsNone(self.store.uploaded_pages.find_one({"_id": legacy_page_id}))
        remapped_page_id = f"{page['file_hash']}:{page['page_number']}:{atlas_writer_id}"
        self.assertIsNotNone(self.store.uploaded_pages.find_one({"_id": remapped_page_id}))

    def test_output_sample_can_be_reclassified_as_handwriting(self):
        source = UploadFile("mixed-file", "mixed.pdf", 2)
        writer_page = Upload(self.page.image, pdf_page_hash(source.file_hash, 2, 1))
        writer = self.store.save(
            writer_page,
            "Writer",
            LanguageResult(),
            style(0.15),
            source=source,
        ).writer
        output_page = Upload(self.page.image, pdf_page_hash(source.file_hash, 2, 2))

        self.assertTrue(self.store.save_output_reference(output_page, source, 2, "Printed output"))
        output = self.store.output_references()[0]
        self.assertEqual(output.file_hash, output_page.file_hash)
        self.assertTrue(output.image_bytes)

        self.store.mark_handwritten(source, (2,))

        self.assertEqual(self.store.output_references(), [])
        self.assertEqual(self.store.handwritten_page_hashes(), {output_page.file_hash})
        self.assertEqual(self.store.uploads_for_writer(writer.id), [
            WriterUpload("mixed.pdf", 2, (1,)),
        ])


class EvaluationTests(unittest.TestCase):
    def test_refuses_source_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "manifest.json"
            manifest.write_text(json.dumps({"pages": [
                {"id": "a", "source_id": "one", "writer": "writer", "split": "reference", "path": "one.png"},
                {"id": "b", "source_id": "one", "writer": "writer", "split": "test", "path": "crop.png"},
            ]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Variations"):
                load_labels(manifest)


class AppFlowTests(unittest.TestCase):
    def test_large_png_is_compressed_when_uploaded(self):
        from streamlit.testing.v1 import AppTest

        image = Image.new("RGB", (2000, 1900), "white")
        ImageDraw.Draw(image).rectangle((0, 0, 50, 50), fill="black")
        contents = encode(image, compress_level=0)
        self.assertGreater(len(contents), UPLOAD_COMPRESSION_BYTES)
        file = SimpleNamespace(file_id="large-image", name="notes.png", getvalue=lambda: contents)
        with patch("streamlit.file_uploader", return_value=file) as file_uploader:
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
            self.assertFalse(app.exception)
            self.assertEqual(file_uploader.call_args.kwargs["max_upload_size"], 100)
            self.assertTrue(any(element.value.startswith("Compressed from") for element in app.success))
            self.assertEqual(app.get("download_button")[0].proto.label, "Download compressed file")
            self.assertFalse(next(button for button in app.button if button.label == "Check page").disabled)
            document = app.session_state["document"]
            self.assertLessEqual(len(document.compressed_contents), UPLOAD_COMPRESSION_BYTES)
            self.assertEqual(document.image.getpixel((0, 0)), (0, 0, 0))
            self.assertEqual(document.file_hash, hashlib.sha256(contents).hexdigest())

    def test_exact_pdf_reference_is_shown_separately_when_style_check_skips_it(self):
        from streamlit.testing.v1 import AppTest

        first = make_page(["Notes above a diagram", "This is the sample that was saved earlier"])
        second = Image.new("RGB", first.size, "white")
        contents = encode(first, "PDF", save_all=True, append_images=[second])
        file = SimpleNamespace(file_id="saved-pdf", name="notes.pdf", getvalue=lambda: contents)

        def skipped_analysis(upload, _model):
            retry = "There is too little clear handwriting here." if np.asarray(upload.image).min() == 255 else None
            return Analysis(LanguageResult(), {}, retry=retry, writer_skip=PDF_WRITER_SKIP)

        with tempfile.TemporaryDirectory() as folder:
            store = SampleStore(Path(folder))
            saved = store.save(decode_upload(file.name, contents, 1), "Prakash", LanguageResult(), style(0.15))
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20)
            with (patch("handwriting.config.DATA_DIR", Path(folder)),
                  patch("streamlit.file_uploader", return_value=file),
                  patch("handwriting.pipeline.analyze", side_effect=skipped_analysis)):
                app.run()
                next(button for button in app.button if button.label == "Check all pages").click().run()
                self.assertFalse(app.exception)
                self.assertEqual([item.value for item in app.text], ["Prakash"])
                self.assertIn("### Saved writer", [item.value for item in app.markdown])
                self.assertNotIn("### Closest writer", [item.value for item in app.markdown])

                app.number_input[0].set_value(2).run()
                self.assertEqual([item.value for item in app.text], ["Prakash"])
                self.assertIn("### Writer for handwritten pages", [item.value for item in app.markdown])
                self.assertEqual(store.uploads_for_writer(saved.writer.id), [])

    @unittest.skipUnless(installed(), "Local Indra model is required")
    def test_printed_pdf_does_not_show_previously_saved_writer(self):
        from streamlit.testing.v1 import AppTest

        contents = native_text_pdf(b"BT /F1 18 Tf 20 200 Td (Only printed text) Tj ET")
        file = SimpleNamespace(file_id="printed", name="printed.pdf", getvalue=lambda: contents)
        with tempfile.TemporaryDirectory() as folder:
            store = SampleStore(Path(folder))
            saved = store.save(decode_upload(file.name, contents), "Registered writer", LanguageResult(), style(0.15))
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20)
            with (patch("handwriting.config.DATA_DIR", Path(folder)),
                  patch("streamlit.file_uploader", return_value=file)):
                app.run().button[0].click().run()
                self.assertFalse(app.exception)
                self.assertIn("Output", [message.value for message in app.info])
                self.assertNotIn(saved.writer.name, [element.value for element in app.text])
                self.assertFalse(app.text_input)

    def test_normalize_pdf_page_restores_string_and_out_of_range_values(self):
        from app import normalize_pdf_page

        self.assertEqual(normalize_pdf_page("2", 3), 2)
        self.assertEqual(normalize_pdf_page("invalid", 3), 1)
        self.assertEqual(normalize_pdf_page(8, 3), 3)

    def test_add_checked_page_to_existing_profile_hides_writer_scores_and_passages(self):
        from streamlit.testing.v1 import AppTest

        image = make_page(["An entirely different passage", "This confirms a second reference"])
        file = SimpleNamespace(file_id="second", name="second.png", getvalue=lambda: encode(image))
        result = Analysis(
            LanguageResult(("English",)),
            style(0.15),
            text="An entirely different passage",
            handwritten_text="Private handwritten passage",
        )
        with tempfile.TemporaryDirectory() as folder:
            store = SampleStore(Path(folder))
            first = store.save(upload_page(make_page(["One page to enroll", "Some original text"])),
                               "Writer A", LanguageResult(), style(0.15)).writer
            second = store.save(upload_page(make_page(["Other words here", "A different writer"])),
                                "Writer B", LanguageResult(), style(0.63)).writer
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
            with (patch("handwriting.config.DATA_DIR", Path(folder)),
                  patch("handwriting.pipeline.analyze", return_value=result),
                  patch("streamlit.file_uploader", return_value=file)):
                app.run().button[0].click().run()
                self.assertFalse(app.exception)
                text = [element.value for element in app.text]
                self.assertIn("Writer A", text)
                self.assertNotIn("Writer B", text)
                self.assertFalse(any("%" in value for value in text))
                self.assertNotIn("Show writer scores", [box.label for box in app.checkbox])
                self.assertNotIn("Handwritten passages", [element.label for element in app.expander])
                self.assertNotIn(result.text, text)
                self.assertNotIn(result.handwritten_text, text)
                self.assertEqual(len(store.references()), 2)
                self.assertFalse(store.uploads_for_writer(first.id))
                add_sample = next(button for button in app.button if button.label == "Add image to profile")
                self.assertTrue(add_sample.disabled)
                next(box for box in app.checkbox if "written by Writer A" in box.label).check().run()
                next(button for button in app.button if button.label == "Add image to profile").click().run()
                self.assertFalse(app.exception)
                self.assertIn("Writer saved", [element.value for element in app.success])
                self.assertIn("Writer A", [element.value for element in app.text])
            reloaded = SampleStore(Path(folder))
            self.assertEqual(sorted(reference.writer_id for reference in reloaded.references()),
                             sorted([first.id, first.id, second.id]))
            self.assertEqual(reloaded.uploads_for_writer(first.id), [WriterUpload("second.png", 1, (1,))])

    def test_closest_profile_learns_a_new_style_after_approval(self):
        from streamlit.testing.v1 import AppTest

        image = make_page(["A new handwriting style", "A second line to compare"])
        file = SimpleNamespace(file_id="suggested", name="new-style.png", getvalue=lambda: encode(image))
        result = Analysis(LanguageResult(("English",)), style(0.167))
        with tempfile.TemporaryDirectory() as folder:
            store = SampleStore(Path(folder))
            first = store.save(upload_page(make_page(["A first sample", "Several more words"])),
                               "Writer A", result.languages, style(0.15)).writer
            store.save(upload_page(make_page(["A separate sample", "Other original words"])),
                       "Writer B", result.languages, style(0.38))
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
            with (patch("handwriting.config.DATA_DIR", Path(folder)),
                  patch("handwriting.pipeline.analyze", return_value=result),
                  patch("streamlit.file_uploader", return_value=file)):
                app.run().button[0].click().run()
                self.assertFalse(app.exception)
                self.assertIn("### Closest writer", [element.value for element in app.markdown])
                self.assertIn("Writer A", [element.value for element in app.text])
                self.assertNotIn("Writer B", [element.value for element in app.text])
                self.assertFalse(store.uploads_for_writer(first.id))
                self.assertEqual(len(store.references()), 2)
                next(box for box in app.checkbox if "written by Writer A" in box.label).check().run()
                next(button for button in app.button if button.label == "Add image to profile").click().run()
                self.assertIn("Writer saved", [element.value for element in app.success])

                next_image = make_page(["A fresh sample in the new style", "Different words from the saved page"])
                file.file_id = "fresh-style"
                file.name = "fresh-style.png"
                file.getvalue = lambda: encode(next_image)
                app.run().button[0].click().run()
                self.assertFalse(app.exception)
                self.assertIn("### Closest writer", [element.value for element in app.markdown])
                self.assertIn("Writer A", [element.value for element in app.text])
                self.assertEqual(len(store.references()), 3)
                self.assertEqual(store.uploads_for_writer(first.id), [WriterUpload("new-style.png", 1, (1,))])

    def test_closest_writer_cutoff_for_images_and_pdfs(self):
        from streamlit.testing.v1 import AppTest

        image = make_page(["A handwritten paragraph is available here", "The page has enough writing to save"])
        second = make_page(["More handwritten notes", "These notes use a different arrangement"])
        uploads = {"png": encode(image), "pdf": encode(image, "PDF", save_all=True, append_images=[second])}
        result = Analysis(LanguageResult(("English",)), style(0.15))
        entry = str(Path(__file__).resolve().parents[1] / "app.py")
        with tempfile.TemporaryDirectory() as folder:
            store = SampleStore(Path(folder))
            writer = store.save(upload_page(make_page(["A previously saved example"])),
                                "Writer A", result.languages, result.style).writer
            for extension, contents in uploads.items():
                for score in (0.69, 0.70, 0.71):
                    with self.subTest(extension=extension, score=score):
                        file = SimpleNamespace(file_id=f"{extension}-{score}", name=f"page.{extension}",
                                               getvalue=lambda: contents)
                        ranked = [Candidate(writer.id, writer.name, score, 5, True)]
                        with (patch("handwriting.config.DATA_DIR", Path(folder)),
                              patch("handwriting.pipeline.analyze", return_value=result),
                              patch("handwriting.writer_matching.rank_writers", return_value=ranked),
                              patch("streamlit.file_uploader", return_value=file)):
                            app = AppTest.from_file(entry, default_timeout=30).run()
                            action = "Check all pages" if extension == "pdf" else "Check page"
                            next(button for button in app.button if button.label == action).click().run()
                        self.assertFalse(app.exception)
                        self.assertEqual("### Closest writer" in [item.value for item in app.markdown], score > 0.70)
                        self.assertEqual(writer.name in [item.value for item in app.text], score > 0.70)
                        self.assertEqual("Writer name" in [item.label for item in app.text_input], score <= 0.70)
            self.assertEqual(len(store.references()), 1)

    def test_close_writer_scores_are_not_exposed_in_ui(self):
        from streamlit.testing.v1 import AppTest

        image = make_page(["Another passage with enough handwriting", "A page for comparison"])
        file = SimpleNamespace(file_id="uncertain", name="uncertain.png", getvalue=lambda: encode(image))
        result = Analysis(LanguageResult(("English",)), style(0.15))
        with tempfile.TemporaryDirectory() as folder:
            store = SampleStore(Path(folder))
            for name, line in (("Writer A", "The first page"), ("Writer B", "The second page")):
                store.save(upload_page(make_page([line, "A sample with handwriting"])), name, result.languages, result.style)
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20)
            with (patch("handwriting.config.DATA_DIR", Path(folder)),
                  patch("handwriting.pipeline.analyze", return_value=result),
                  patch("streamlit.file_uploader", return_value=file)):
                app.run().button[0].click().run()
                self.assertIn("Uncertain match", [element.value for element in app.warning])
                self.assertFalse(app.exception)
                self.assertNotIn("Show writer scores", [box.label for box in app.checkbox])
                self.assertNotIn("Writer A", [element.value for element in app.text])
                self.assertNotIn("Writer B", [element.value for element in app.text])

    def test_mixed_page_warns_and_lists_both_writers(self):
        from streamlit.testing.v1 import AppTest

        regions = tuple(StyleRegion((20 * word, 50 * row, 20 * word + 15, 50 * row + 28),
                                    "Latin", [value] * VECTOR_SIZE, row)
                        for row, value in enumerate((0.15, 0.15, 0.70, 0.70)) for word in range(5))
        mixed = Analysis(LanguageResult(("English",)), {"Latin": [region.vector for region in regions]},
                         style_regions=regions)
        with tempfile.TemporaryDirectory() as folder:
            store = SampleStore(Path(folder))
            for name, value in (("Writer A", 0.15), ("Writer B", 0.70)):
                store.save(upload_page(make_page([name, "A distinct reference page"])), name, mixed.languages, style(value))
            data = encode(make_page(["One person wrote this line", "Another person wrote here"]))
            file = SimpleNamespace(file_id="mixed", name="shared-notes.png", getvalue=lambda: data)
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
            with (patch("handwriting.config.DATA_DIR", Path(folder)), patch("streamlit.file_uploader", return_value=file),
                  patch("handwriting.pipeline.analyze", return_value=mixed)):
                app.run().button[0].click().run()
                self.assertFalse(app.exception)
                self.assertTrue({"Writer A", "Writer B"} <= {element.value for element in app.text})
                self.assertTrue(any("different within this page" in item.value for item in app.markdown))
                self.assertTrue(any("More than one writer" in item.value for item in app.warning))
                self.assertFalse(app.text_input)
            for reference in store.references():
                self.assertFalse(store.uploads_for_writer(reference.writer_id))

    def test_different_writer_pdf_warns_and_allows_separate_page_enrollment(self):
        from streamlit.testing.v1 import AppTest

        first = make_page(["Several steady lines of writing", "Good morning and welcome"])
        second = make_page(["Another person's distinct handwriting", "A different page for this test"])
        contents = encode(first, "PDF", save_all=True, append_images=[second])
        file = SimpleNamespace(file_id="different-writers", name="notes.pdf", getvalue=lambda: contents)
        analyses = iter((
            Analysis(LanguageResult(("English",)), style(0.15)),
            Analysis(LanguageResult(("English",)), style(0.15)),
            Analysis(LanguageResult(("Marathi",)), style(0.70)),
        ))

        with tempfile.TemporaryDirectory() as folder:
            store = SampleStore(Path(folder))
            store.save(upload_page(first), "Samarth", LanguageResult(), style(0.15))
            store.save(upload_page(second), "Harsh Satpute", LanguageResult(), style(0.70))
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
            with (patch("handwriting.config.DATA_DIR", Path(folder)),
                  patch("streamlit.file_uploader", return_value=file),
                  patch("handwriting.pipeline.analyze", side_effect=lambda *args, **kwargs: next(analyses))):
                app.run()
                next(button for button in app.button if button.label == "Check page").click().run()
                self.assertNotIn("Add PDF to profile", [button.label for button in app.button])
                self.assertIn("Samarth", [element.value for element in app.text])
                self.assertNotIn("### Writers by page", [element.value for element in app.markdown])
                self.assertNotIn("Languages in this PDF", [element.value for element in app.caption])
                next(button for button in app.button if button.label == "Check all pages").click().run()
                self.assertFalse(app.exception)
                self.assertTrue(any(
                    "Different pages appear to be written by different people" in item.value
                    and "Samarth" in item.value
                    and "Harsh Satpute" in item.value
                    for item in app.warning
                ), msg=f"Warnings: {[item.value for item in app.warning]}; text: {[item.value for item in app.text]}")
                self.assertIn("Page 1: Samarth", [element.value for element in app.text])
                self.assertIn("Page 2: Harsh Satpute", [element.value for element in app.text])
                self.assertNotIn("Add PDF to profile", [button.label for button in app.button])
                self.assertIn("Save this page to a writer profile", [expander.label for expander in app.expander])
                self.assertIn("Writer name", [item.label for item in app.text_input])
                for page in (1, 2):
                    with self.subTest(page=page):
                        app.number_input[0].set_value(page).run()
                        labels = [element.proto.body for element in app.get("html")]
                        summary, = [label for label in labels if 'aria-label="Languages by page"' in label]
                        self.assertIn("<li>Page 1: English</li><li>Page 2: Marathi</li>", summary)
                        self.assertIn("Save this page to a writer profile", [expander.label for expander in app.expander])
                        self.assertIn("Writer name", [item.label for item in app.text_input])

    def test_multilingual_pdf_can_be_saved_to_one_confirmed_writer(self):
        from streamlit.testing.v1 import AppTest

        first = make_page(["First page with bilingual writing", "Second line"])
        second = make_page(["Another page of writing", "Second line"])
        contents = encode(first, "PDF", save_all=True, append_images=[second])
        file = SimpleNamespace(file_id="bilingual", name="bilingual.pdf", getvalue=lambda: contents)
        analyses = iter((Analysis(LanguageResult(("English", "Marathi")), style(0.15)),
                         Analysis(LanguageResult(("English",)), style(0.15))))
        root = Path(__file__).resolve().parents[1]
        with (tempfile.TemporaryDirectory() as folder,
              patch("handwriting.config.DATA_DIR", Path(folder)),
              patch("streamlit.file_uploader", return_value=file),
              patch("handwriting.pipeline.analyze", side_effect=lambda *args, **kwargs: next(analyses))):
            app = AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
            next(box for box in app.checkbox if box.label == "All pages are by the same writer").check().run()
            next(button for button in app.button if button.label == "Check all pages").click().run()
            self.assertFalse(app.exception)
            summary, = [element.proto.body for element in app.get("html")
                        if 'aria-label="Languages by page"' in element.proto.body]
            self.assertIn("<li>Page 1: English, Marathi</li><li>Page 2: English</li>", summary)
            store = SampleStore(Path(folder))
            self.assertFalse(store.references())
            app.text_input[0].set_value("Bilingual writer").run()
            next(box for box in app.checkbox if "this person wrote the handwriting in this PDF" in box.label).check().run()
            next(button for button in app.button if button.label == "Save writer").click().run()
            self.assertFalse(app.exception)
            writer, = store.registered_writers()
            self.assertEqual(store.uploads_for_writer(writer.id, confirmed_only=True), [WriterUpload("bilingual.pdf", 2, (1, 2))])
            self.assertEqual(store.languages_for_writer(writer.id), ("English", "Marathi"))
            saved_upload, = store.uploads_for_writer(writer.id, confirmed_only=True)
            if saved_upload.file_hash is None:
                self.fail("Saved upload is missing its file hash.")
            self.assertEqual(store.original_pdf(saved_upload.file_hash), contents)
            self.assertTrue(any("Languages in profile: English, Marathi" in element.value for element in app.caption))
            self.assertEqual([item.value for item in app.text].count("Bilingual writer"), 1)
            self.assertFalse(any("Page 1: Bilingual writer" == item.value for item in app.text))

    def test_pdf_approval_excludes_blank_pages_and_links_existing_samples(self):
        from streamlit.testing.v1 import AppTest

        first = make_page(["Several steady lines of writing", "Good morning and welcome"])
        short = make_page(["Welcome"])
        blank = Image.new("RGB", first.size, "white")
        contents = encode(first, "PDF", save_all=True, append_images=[short, blank])
        file = SimpleNamespace(file_id="same-writer", name="notes.pdf", getvalue=lambda: contents)
        with tempfile.TemporaryDirectory() as folder:
            store = SampleStore(Path(folder))
            saved = decode_upload(file.name, contents, 1)
            store.save(saved, "PDF writer", LanguageResult(), style(0.15))
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
            with (patch("handwriting.config.DATA_DIR", Path(folder)),
                  patch("streamlit.file_uploader", return_value=file),
                  patch("handwriting.pipeline.analyze", side_effect=fixture_analysis)):
                app.run()
                app.number_input[0].set_value(2).run()
                next(button for button in app.button if button.label == "Check page").click().run()
                self.assertNotIn("Add PDF to profile", [button.label for button in app.button])
                self.assertEqual(len(store.references()), 1)

                app.checkbox[0].check().run()
                self.assertTrue(any("Check all pages" in element.value for element in app.warning))
                next(button for button in app.button if button.label == "Check all pages").click().run()
                self.assertFalse(app.exception)
                self.assertIn("PDF writer", [element.value for element in app.text])
                self.assertNotIn("Page 1: PDF writer", [element.value for element in app.text])
                self.assertNotIn("Page 2: PDF writer", [element.value for element in app.text])
                detected, = [element.proto.body for element in app.get("html")
                             if 'aria-label="Detected languages"' in element.proto.body]
                self.assertEqual(detected.count("<li>English</li>"), 1)
                writer = store.references()[0]
                self.assertFalse(store.uploads_for_writer(writer.writer_id))
                self.assertTrue(next(button for button in app.button if button.label == "Add PDF to profile").disabled)
                next(box for box in app.checkbox if "written by PDF writer" in box.label).check().run()
                next(button for button in app.button if button.label == "Add PDF to profile").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(store.uploads_for_writer(writer.writer_id), [WriterUpload("notes.pdf", 3, (1, 2))])

                app.session_state["document"] = SimpleNamespace(page_count=3)
                app.run()
                self.assertEqual(app.number_input[0].value, 2)
                self.assertTrue(app.checkbox[0].value)
                self.assertIn("PDF writer", [element.value for element in app.text])

                app.number_input[0].set_value(3).run()
                self.assertTrue(app.warning)
                self.assertEqual([element.value for element in app.text].count("PDF writer"), 1)
                self.assertIn("### Writer for handwritten pages", [element.value for element in app.markdown])
                self.assertNotIn("### Closest writer", [element.value for element in app.markdown])
                self.assertEqual(len(store.references()), 2)

    def test_pdf_does_not_name_writer_from_one_matching_page(self):
        from streamlit.testing.v1 import AppTest

        first = make_page(["Several steady lines of writing", "Good morning and welcome"])
        second = make_page(["An unrelated writer uses different letter shapes", "Another unrelated line here"])
        contents = encode(first, "PDF", save_all=True, append_images=[second])
        file = SimpleNamespace(file_id="unconfirmed-writer", name="unmatched.pdf", getvalue=lambda: contents)
        analyses = iter((Analysis(LanguageResult(), style(0.15)), Analysis(LanguageResult(), style(0.95))))

        with tempfile.TemporaryDirectory() as folder:
            store = SampleStore(Path(folder))
            reference = store.save(upload_page(first), "Harsh Satpute", LanguageResult(), style(0.15)).writer
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
            with (patch("handwriting.config.DATA_DIR", Path(folder)),
                  patch("streamlit.file_uploader", return_value=file),
                  patch("handwriting.pipeline.analyze", side_effect=lambda *args, **kwargs: next(analyses))):
                app.run()
                next(button for button in app.button if button.label == "Check all pages").click().run()
                self.assertFalse(app.exception)
                self.assertTrue(any("No confident writer match across this PDF" in item.value for item in app.warning))
                self.assertNotIn("### Closest writer", [item.value for item in app.markdown])
                self.assertIn("Page 1: Harsh Satpute", [element.value for element in app.text])
                self.assertIn("Page 2: Name needed", [element.value for element in app.text])
                self.assertFalse(store.uploads_for_writer(reference.id))

    def test_unmatched_writer_is_prompted_for_a_name(self):
        from streamlit.testing.v1 import AppTest

        contents = encode(make_page(["Several steady lines of writing", "Good morning and welcome"]))
        file = SimpleNamespace(file_id="new-writer", name="page.png", getvalue=lambda: contents)
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
        with (tempfile.TemporaryDirectory() as folder,
              patch("handwriting.config.DATA_DIR", Path(folder)),
              patch("streamlit.file_uploader", return_value=file),
              patch("handwriting.pipeline.analyze", side_effect=fixture_analysis)):
            app.run()
            next(button for button in app.button if button.label == "Check page").click().run()
            app.text_input[0].set_value("New writer").run()
            next(button for button in app.button if button.label == "Save writer").click().run()
            self.assertTrue(any("Verify the writer label" in item.value for item in app.error))
            next(box for box in app.checkbox if box.label == "I verified the writer label for this sample.").check().run()
            next(button for button in app.button if button.label == "Save writer").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(
                [writer.name for writer in SampleStore(Path(folder)).registered_writers()],
                ["New writer"],
            )

        self.assertNotIn("Unknown Writer", [element.value for element in app.text])
        self.assertNotIn("Unknown Writer", [element.value for element in app.info])
        self.assertNotIn("Unknown Writer", [element.value for element in app.warning])

    def test_different_pdf_pages_can_be_saved_to_separate_writer_profiles(self):
        from streamlit.testing.v1 import AppTest

        first = make_page(["Samarth writes the first reference page", "Several more words here"])
        second = make_page(["Harsh Satpute writes the second page", "This is another person's notes"])
        contents = encode(first, "PDF", save_all=True, append_images=[second])
        file = SimpleNamespace(file_id="two-writers", name="two-writers.pdf", getvalue=lambda: contents)
        analyses = [
            Analysis(LanguageResult(("English",)), style(0.15)),
            Analysis(LanguageResult(("English",)), style(0.95)),
        ]
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
        with (tempfile.TemporaryDirectory() as folder,
              patch("handwriting.config.DATA_DIR", Path(folder)),
              patch("streamlit.file_uploader", return_value=file),
              patch("handwriting.pipeline.analyze", side_effect=analyses)):
            app.run()
            next(button for button in app.button if button.label == "Check all pages").click().run()
            app.text_input[0].set_value("Samarth").run()
            next(box for box in app.checkbox if box.label == "I verified the writer label for this sample.").check().run()
            next(button for button in app.button if button.label == "Save writer").click().run()
            self.assertFalse(app.exception)

            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
            with (patch("handwriting.config.DATA_DIR", Path(folder)),
                  patch("streamlit.file_uploader", return_value=file),
                  patch("handwriting.pipeline.analyze", side_effect=analyses)):
                app.run()
                app.number_input[0].set_value(2).run()
                next(button for button in app.button if button.label == "Check all pages").click().run()
            self.assertFalse(app.exception)
            app.text_input[0].set_value("Harsh Satpute").run()
            next(box for box in app.checkbox if box.label == "I verified the writer label for this sample.").check().run()
            next(button for button in app.button if button.label == "Save writer").click().run()
            self.assertFalse(app.exception)

            store = SampleStore(Path(folder))
            profiles = {writer.name: writer for writer in store.registered_writers()}
            self.assertEqual(len(store.references()), 2)
            self.assertEqual(store.uploads_for_writer(profiles["Samarth"].id, confirmed_only=True),
                             [WriterUpload("two-writers.pdf", 2, (1,))])
            self.assertEqual(store.uploads_for_writer(profiles["Harsh Satpute"].id, confirmed_only=True),
                             [WriterUpload("two-writers.pdf", 2, (2,))])
            saved_upload, = store.uploads_for_writer(profiles["Samarth"].id, confirmed_only=True)
            if saved_upload.file_hash is None:
                self.fail("Saved upload is missing its file hash.")
            self.assertIsNone(store.original_pdf(saved_upload.file_hash))

    def test_writer_review_saves_a_skipped_page_after_confirmation(self):
        from streamlit.testing.v1 import AppTest

        contents = encode(make_page(["Several steady lines of writing", "Good morning and welcome"]))
        file = SimpleNamespace(file_id="writer-review", name="page.png", getvalue=lambda: contents)
        regions = tuple(StyleRegion((0, line * 25, 50, line * 25 + 20), "Devanagari", [0.15] * VECTOR_SIZE, line)
                        for line in range(3))
        analysis = Analysis(LanguageResult(("Marathi",)), {}, writer_skip=PDF_WRITER_SKIP, reference_review_regions=regions)
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
        with (tempfile.TemporaryDirectory() as folder,
              patch("handwriting.config.DATA_DIR", Path(folder)),
              patch("streamlit.file_uploader", return_value=file),
              patch("handwriting.pipeline.analyze", return_value=analysis)):
            app.run()
            next(button for button in app.button if button.label == "Check page").click().run()
            self.assertIn("Enter writer name", [expander.label for expander in app.expander])
            app.text_input[0].set_value("Reviewed writer").run()
            next(button for button in app.button if button.label == "Save writer").click().run()
            store = SampleStore(Path(folder))
            self.assertFalse(store.references())
            app.checkbox[0].check().run()
            next(button for button in app.button if button.label == "Save writer").click().run()
            self.assertFalse(app.exception)
            reference, = store.references()
            self.assertEqual(reference.name, "Reviewed writer")
            self.assertEqual(len(reference.style["Devanagari"]), 3)
            self.assertIn("Reviewed writer", [element.value for element in app.text])

    def test_saved_output_label_on_a_middle_page_can_be_restored(self):
        from streamlit.testing.v1 import AppTest

        pages = [make_page([f"Page {number} output", "Generated text for this page"]) for number in range(1, 8)]
        contents = encode(pages[0], "PDF", save_all=True, append_images=pages[1:])
        file = SimpleNamespace(file_id="output-pdf", name="aryan.pdf", getvalue=lambda: contents)
        document = load_upload(file.name, contents)
        source = UploadFile(document.file_hash, file.name, document.page_count)
        result = Analysis(
            LanguageResult(("English",)),
            style(0.15),
            text="Program output",
            handwritten_text="Private handwritten passage",
            has_handwritten_numbers=True,
            numeric_fraction=0.79,
        )
        with tempfile.TemporaryDirectory() as folder:
            store = SampleStore(Path(folder))
            store.save(document.page(1), "Writer", result.languages, result.style)
            store.save_output_reference(document.page(3), source, 3, result.text)
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
            with (patch("handwriting.config.DATA_DIR", Path(folder)),
                  patch("streamlit.file_uploader", return_value=file),
                  patch("handwriting.pipeline.analyze", return_value=result)):
                app.run()
                next(button for button in app.button if button.label == "Check all pages").click().run()
                self.assertNotIn("Page label", [element.label for element in app.expander])
                self.assertNotIn("Mark this page as output", [button.label for button in app.button])
                self.assertEqual([item.value for item in app.text].count("Writer"), 1)
                self.assertNotIn("This page contains handwritten numbers.", [notice.value for notice in app.info])
                app.number_input[0].set_value(3).run()
                self.assertFalse(app.exception)
                self.assertEqual([element.value for element in app.text if element.value.endswith(": Output")],
                                 ["Page 3: Output"])
                self.assertIn("### Writer for handwritten pages", [element.value for element in app.markdown])
                self.assertEqual([item.value for item in app.text].count("Writer"), 1)
                self.assertNotIn("Show writer scores", [element.label for element in app.checkbox])
                self.assertNotIn("Handwritten passages", [element.label for element in app.expander])
                self.assertNotIn("Private handwritten passage", [element.value for element in app.text])
                self.assertEqual([(reference.filename, reference.page_number) for reference in store.output_references()],
                                 [("aryan.pdf", 3)])
                next(button for button in app.button if button.label == "Mark this page as handwriting").click().run()
                self.assertFalse(app.exception)
                self.assertEqual([element.value for element in app.text].count("Writer"), 1)
                self.assertFalse(store.output_references())
                self.assertEqual(len(store.references()), 1)

    def test_same_writer_pdf_requires_approval_before_enrolling_handwriting(self):
        from streamlit.testing.v1 import AppTest

        pages = [make_page([f"Page {number} handwritten notes", "Several more handwritten words"])
                 for number in range(1, 7)]
        contents = encode(pages[0], "PDF", save_all=True, append_images=pages[1:])
        decoded = load_upload("aryan.pdf", contents)
        file = SimpleNamespace(file_id="same-writer-pdf", name="aryan.pdf", getvalue=lambda: contents)
        source = UploadFile(decoded.file_hash, "aryan.pdf", 6)
        handwriting = Analysis(LanguageResult(("English",)), style(0.15))
        different_style = Analysis(LanguageResult(("English",)), style(0.95))
        output = Analysis(LanguageResult(("English",)), {}, text="Program output", writer_skip=PDF_WRITER_SKIP,
                          printed_output=True)
        analyses = [handwriting, output, different_style, output, different_style, different_style]

        with tempfile.TemporaryDirectory() as folder:
            store = SampleStore(Path(folder))
            writer = store.save(
                decoded.page(1), "aryan pandey", LanguageResult(("English",)), style(0.15),
                source=source, page_number=1,
            ).writer
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
            with (patch("handwriting.config.DATA_DIR", Path(folder)),
                  patch("streamlit.file_uploader", return_value=file),
                  patch("handwriting.pipeline.analyze", side_effect=analyses)):
                app.run()
                next(box for box in app.checkbox if box.label == "All pages are by the same writer").check().run()
                next(button for button in app.button if button.label == "Check all pages").click().run()

                self.assertFalse(app.exception)
                self.assertEqual(len(store.references()), 1)
                self.assertEqual(store.uploads_for_writer(writer.id), [WriterUpload("aryan.pdf", 6, (1,))])
                self.assertIn("### Confirmed writer", [element.value for element in app.markdown])
                self.assertIn("Page 2: Output", [element.value for element in app.text])
                self.assertNotIn("Page 3: aryan pandey", [element.value for element in app.text])
                self.assertIn("Page 4: Output", [element.value for element in app.text])
                self.assertNotIn("Page 6: aryan pandey", [element.value for element in app.text])
                add_pdf = next(button for button in app.button if button.label == "Add PDF to profile")
                self.assertTrue(add_pdf.disabled)
                next(box for box in app.checkbox if "written by aryan pandey" in box.label).check().run()
                next(button for button in app.button if button.label == "Add PDF to profile").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(store.uploads_for_writer(writer.id), [WriterUpload("aryan.pdf", 6, (1, 3, 5, 6))])

            references = SampleStore(Path(folder)).references()
            self.assertEqual(len(references), 4)
            self.assertEqual({reference.writer_id for reference in references}, {writer.id})
            output_references = SampleStore(Path(folder)).output_references()
            self.assertFalse(output_references)

    def test_check_page_shows_only_its_writer_even_after_a_pdf_summary(self):
        from streamlit.testing.v1 import AppTest

        pages = [make_page([f"Page {number} handwritten notes", "Several more handwritten words"])
                 for number in range(1, 4)]
        contents = encode(pages[0], "PDF", save_all=True, append_images=pages[1:])
        file = SimpleNamespace(file_id="two-saved-writers", name="notes.pdf", getvalue=lambda: contents)
        document = load_upload(file.name, contents)
        source = UploadFile(document.file_hash, file.name, document.page_count)
        analysis = Analysis(LanguageResult(("English",)), style(0.15))

        with tempfile.TemporaryDirectory() as folder:
            store = SampleStore(Path(folder))
            for number, name in enumerate(("First writer", "Second writer"), start=1):
                store.save(
                    document.page(number), name, analysis.languages, analysis.style,
                    source=source, page_number=number,
                )
            store.save_output_reference(document.page(3), source, 3, "Program output")

            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
            with (patch("handwriting.config.DATA_DIR", Path(folder)),
                  patch("streamlit.file_uploader", return_value=file),
                  patch("handwriting.pipeline.analyze", return_value=analysis)):
                app.run()
                next(button for button in app.button if button.label == "Check page").click().run()

                self.assertFalse(app.exception)
                self.assertEqual(set(app.session_state["checked_pages"]), {1})
                self.assertIn("### Saved writer", [element.value for element in app.markdown])
                self.assertNotIn("### Writers by page", [element.value for element in app.markdown])
                self.assertEqual([element.value for element in app.text], ["First writer"])
                self.assertFalse(any("Second writer" in element.value for element in app.warning))

                next(button for button in app.button if button.label == "Check all pages").click().run()
                self.assertFalse(app.exception)
                self.assertIn("### Writers by page", [element.value for element in app.markdown])
                self.assertTrue({"Page 1: First writer", "Page 2: Second writer", "Page 3: Output"}
                                <= {element.value for element in app.text})

                app.number_input[0].set_value(2).run()
                next(button for button in app.button if button.label == "Check page").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(set(app.session_state["checked_pages"]), {1, 2, 3})
                self.assertNotIn("### Writers by page", [element.value for element in app.markdown])
                self.assertIn("Second writer", [element.value for element in app.text])
                self.assertFalse(any("First writer" in element.value for element in (*app.text, *app.warning)))

    def test_detected_printed_output_does_not_ask_for_writer_name(self):
        from streamlit.testing.v1 import AppTest

        image = make_page(["Program output", "Printed content on screen"])
        file = SimpleNamespace(file_id="printed-output", name="output.png", getvalue=lambda: encode(image))
        result = Analysis(LanguageResult(), {}, text="Program output", writer_skip=PDF_WRITER_SKIP, printed_output=True)
        with tempfile.TemporaryDirectory() as folder:
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
            with (patch("handwriting.config.DATA_DIR", Path(folder)),
                  patch("streamlit.file_uploader", return_value=file),
                  patch("handwriting.pipeline.analyze", return_value=result)):
                app.run()
                next(button for button in app.button if button.label == "Check page").click().run()
                self.assertFalse(app.exception)
                self.assertIn("Output", [item.value for item in app.info])
                self.assertNotIn("Confirm output label", [button.label for button in app.button])
                self.assertNotIn("Writer name", [item.label for item in app.text_input])
                self.assertNotIn("Extracted text", [item.value for item in app.text])
                next(button for button in app.button if button.label == "Mark this page as handwriting").click().run()
                self.assertFalse(app.exception)
                self.assertNotIn("Output", [item.value for item in app.info])
                self.assertEqual(len(SampleStore(Path(folder)).handwritten_page_hashes()), 1)

    def test_writer_name_dialog_has_no_manual_output_action(self):
        from streamlit.testing.v1 import AppTest

        image = make_page(["Console output", "Printed text on screen"])
        file = SimpleNamespace(file_id="screen-output", name="screen.png", getvalue=lambda: encode(image))
        result = Analysis(LanguageResult(("English",)), style(0.15), text="Console output")
        with tempfile.TemporaryDirectory() as folder:
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
            with (patch("handwriting.config.DATA_DIR", Path(folder)),
                  patch("streamlit.file_uploader", return_value=file),
                  patch("handwriting.pipeline.analyze", return_value=result)):
                app.run()
                next(button for button in app.button if button.label == "Check page").click().run()
                self.assertFalse(app.exception)
                self.assertIn("Writer name", [item.label for item in app.text_input])
                self.assertNotIn("This is printed / program output", [button.label for button in app.button])
                self.assertNotIn("Mark this page as output", [button.label for button in app.button])

            store = SampleStore(Path(folder))
            self.assertFalse(store.output_references())
            self.assertFalse(store.registered_writers())

    def test_select_and_check_pdf_pages(self):
        from streamlit.testing.v1 import AppTest

        first = make_page(["First page of verified handwriting"])
        blank = Image.new("RGB", first.size, "white")
        contents = encode(first, "PDF", save_all=True, append_images=[blank])
        upload = SimpleNamespace(file_id="two", name="notes.pdf", getvalue=lambda: contents)
        with tempfile.TemporaryDirectory() as directory:
            with (patch("handwriting.config.DATA_DIR", Path(directory)),
                  patch("streamlit.file_uploader", return_value=upload),
                  patch("handwriting.pipeline.analyze", side_effect=fixture_analysis)):
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
                next(button for button in app.button if button.label == "Check all pages").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.session_state["checked_pages"]), 2)
                app.number_input[0].set_value(2).run()
                self.assertTrue(app.warning)


if __name__ == "__main__":
    unittest.main()
