"""Decode a bounded upload and segment the normalized page into ink regions."""

import hashlib
import math
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageOps

from .config import MAX_IMAGE_PIXELS, MAX_IMAGE_SIDE, MAX_PAGE_SIDE, MAX_UPLOAD_BYTES, MAX_UPLOAD_MB, UPLOAD_COMPRESSION_BYTES

Box = tuple[int, int, int, int]
FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".pdf": "PDF"}
PDF_LOCK = Lock()
FINGERPRINT_SIDE = 192


class UploadError(ValueError):
    pass


@dataclass(frozen=True)
class Upload:
    image: Image.Image
    file_hash: str
    is_pdf: bool = False
    pdf_ink: Image.Image | None = None
    compressed_contents: bytes | None = None


@dataclass(frozen=True)
class PdfUpload:
    contents: bytes
    file_hash: str
    page_count: int
    compressed_contents: bytes | None = None

    def page(self, number: int) -> Upload:
        if type(number) is not int or not 1 <= number <= self.page_count:
            raise UploadError(f"Choose a PDF page from 1 to {self.page_count}.")
        try:
            with PDF_LOCK, closing(pdfium.PdfDocument(self.compressed_contents or self.contents)) as document:
                with closing(document[number - 1]) as page:
                    width, height = page.get_size()
                    if not all(math.isfinite(size) and size >= 1 for size in (width, height)):
                        raise UploadError(f"PDF page {number} has an invalid page size.")
                    scale = min(200 / 72, (MAX_PAGE_SIDE - 1) / max(width, height))
                    with closing(page.render(scale=scale)) as bitmap:
                        image = bitmap.to_pil().convert("RGB")
                    text_objects = [obj for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_TEXT], max_depth=8)
                                    if pdfium_c.FPDFTextObj_GetTextRenderMode(obj) != pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE]
                    ink = None
                    if text_objects:
                        for obj in text_objects:
                            if not pdfium_c.FPDFTextObj_SetTextRenderMode(obj, pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE):
                                raise UploadError(f"Printed text could not be separated from PDF page {number}.")
                        # The change stays on this in-memory page. The uploaded file and preview remain intact.
                        with closing(page.render(scale=scale)) as bitmap:
                            ink = bitmap.to_pil().convert("L")
        except UploadError:
            raise
        except (OSError, ValueError, OverflowError, pdfium.PdfiumError) as error:
            raise UploadError(f"PDF page {number} could not be read. Try exporting the PDF again.") from error
        image.info.clear()
        return Upload(image, pdf_page_hash(self.file_hash, self.page_count, number), is_pdf=True, pdf_ink=ink)


def pdf_page_hash(file_hash: str, page_count: int, number: int) -> str:
    if page_count == 1:
        return file_hash
    return hashlib.sha256(f"pdf-page:{file_hash}:{number}".encode("ascii")).hexdigest()


@dataclass(frozen=True)
class Region:
    line: int
    box: Box


@dataclass(frozen=True)
class Page:
    gray: np.ndarray
    ink: np.ndarray
    regions: tuple[Region, ...]
    retry: str | None = None
    sparse: bool = False


def page_fingerprint(image: Image.Image) -> bytes | None:
    gray = np.asarray(image.convert("L").resize((FINGERPRINT_SIDE, FINGERPRINT_SIDE), Image.Resampling.BOX))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    ink = cv2.subtract(background, gray)
    ink[ink <= 5] = 0
    rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 43), np.uint8))
    ink = cv2.subtract(ink, rules)
    return ink.tobytes() if np.count_nonzero(ink) >= 80 else None


def same_page(first: bytes, second: bytes) -> bool:
    if first == second:
        return True
    shape = (FINGERPRINT_SIDE, FINGERPRINT_SIDE)
    first_image = np.frombuffer(first, np.uint8).reshape(shape)
    second_image = np.frombuffer(second, np.uint8).reshape(shape)
    inset = second_image[2:-2, 2:-2]
    similarity = cv2.matchTemplate(first_image, inset, cv2.TM_CCORR_NORMED)
    return float(similarity.max()) >= 0.985


def compress_pdf_page_images(page: pdfium.PdfPage, max_side: int, quality: int) -> bool:
    changed = False
    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=1):
        stream_size = pdfium_c.FPDFImageObj_GetImageDataRaw(obj, None, 0)
        if stream_size < 4096 or pdfium_c.FPDFPageObj_HasTransparency(obj):
            continue
        width, height = obj.get_size()
        if not width or not height or width * height > MAX_IMAGE_PIXELS:
            continue

        # Render the image in its own orientation at a bounded size, including any mask.
        scale = min(1, max_side / max(width, height))
        matrix = obj.get_matrix()
        obj.set_matrix(pdfium.PdfMatrix(max(1, round(width * scale)), 0, 0, max(1, round(height * scale)), 0, 0))
        try:
            with closing(obj.get_bitmap(render=True)) as bitmap:
                pixels = bitmap.to_pil()
                if pixels.getchannel("A").getextrema()[0] != 255:
                    continue
                buffer = BytesIO()
                pixels.convert("RGB").save(buffer, "JPEG", quality=quality, optimize=True)
        finally:
            obj.set_matrix(matrix)
        if buffer.tell() < stream_size:
            buffer.seek(0)
            obj.load_jpeg(buffer, pages=[page], inline=True)
            changed = True
    if changed:
        page.gen_content()
    return changed


def compress_pdf(contents: bytes, page_count: int) -> bytes | None:
    smallest = contents
    # Try a lossless rewrite first. Re-encode scans only if the document still exceeds the target.
    for max_side, quality in ((0, 0), (MAX_PAGE_SIDE, 88), (1650, 78), (1350, 72)):
        try:
            with PDF_LOCK, closing(pdfium.PdfDocument(contents)) as document:
                if max_side:
                    changed = False
                    for page_number in range(page_count):
                        with closing(document[page_number]) as page:
                            changed |= compress_pdf_page_images(page, max_side, quality)
                    if not changed:
                        continue
                with BytesIO() as buffer:
                    document.save(buffer)
                    if buffer.tell() >= len(smallest):
                        continue
                    candidate = buffer.getvalue()
                with closing(pdfium.PdfDocument(candidate)) as compressed:
                    if len(compressed) != page_count:
                        continue
        except pdfium.PdfiumError:
            continue
        smallest = candidate
        if len(smallest) <= UPLOAD_COMPRESSION_BYTES:
            break
    return smallest if smallest is not contents else None


def encode_compact_image(image: Image.Image, image_format: str) -> bytes:
    for max_side in (MAX_PAGE_SIDE, 1800):
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        with BytesIO() as buffer:
            image.save(buffer, image_format, optimize=True, quality=90)
            encoded = buffer.getvalue()
        if len(encoded) <= UPLOAD_COMPRESSION_BYTES:
            break
    return encoded


def load_upload(name: str, contents: bytes) -> Upload | PdfUpload:
    if len(contents) > MAX_UPLOAD_BYTES:
        raise UploadError(f"This file is over {MAX_UPLOAD_MB} MB. Upload a smaller file.")
    expected = FORMATS.get(Path(name).suffix.lower())
    if expected is None:
        raise UploadError("Upload a JPG, JPEG, PNG, or PDF.")
    oversized = len(contents) > UPLOAD_COMPRESSION_BYTES
    compressed_contents = None
    try:
        if expected == "PDF":
            if b"%PDF-" not in contents[:1024]:
                raise UploadError("This file is not a valid PDF. Export it again and retry.")
            with PDF_LOCK, closing(pdfium.PdfDocument(contents)) as document:
                page_count = len(document)
            if page_count == 0:
                raise UploadError("This PDF contains no pages. Upload a PDF with handwriting.")
            if oversized:
                compressed_contents = compress_pdf(contents, page_count)
            return PdfUpload(contents, hashlib.sha256(contents).hexdigest(), page_count, compressed_contents)
        with Image.open(BytesIO(contents), formats=[expected]) as source:
            width, height = source.size
            if max(width, height) > MAX_IMAGE_SIDE or width * height > MAX_IMAGE_PIXELS:
                raise UploadError("This image has too many pixels. Resize it and upload again.")
            if getattr(source, "n_frames", 1) != 1:
                raise UploadError("Upload a still image with exactly one page.")
            oriented = ImageOps.exif_transpose(source)
            oriented.thumbnail((MAX_PAGE_SIDE, MAX_PAGE_SIDE), Image.Resampling.LANCZOS)
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                image = Image.new("RGB", rgba.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
            else:
                image = oriented.convert("RGB")
        if oversized:
            encoded = encode_compact_image(image, expected)
            if len(encoded) < len(contents):
                compressed_contents = encoded
                with Image.open(BytesIO(encoded)) as compressed:
                    image = compressed.convert("RGB")
    except UploadError:
        raise
    except Image.DecompressionBombError as error:
        raise UploadError("This image has too many pixels. Resize it and upload again.") from error
    except (OSError, ValueError, SyntaxError, pdfium.PdfiumError) as error:
        raise UploadError(
            "This file could not be read. Upload a clear JPG, PNG, or an unlocked PDF."
        ) from error
    image.info.clear()
    return Upload(image, hashlib.sha256(contents).hexdigest(), compressed_contents=compressed_contents)


def decode_upload(name: str, contents: bytes, page_number: int | None = None) -> Upload:
    upload = load_upload(name, contents)
    if isinstance(upload, PdfUpload):
        if page_number is None and upload.page_count > 1:
            raise UploadError("Specify a page number for this multi-page PDF.")
        return upload.page(1 if page_number is None else page_number)
    if page_number not in (None, 1):
        raise UploadError("An image has only one page.")
    return upload


def spans(active: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.pad(active.astype(np.int8), (1, 1))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def close_gaps(ranges: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in ranges:
        if merged and start - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def text_mask(gray: np.ndarray) -> np.ndarray:
    level, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    ink = (gray <= min(level + 12, 222)).astype(np.uint8)
    height, width = gray.shape
    border = max(1, round(min(width, height) * 0.012))
    ink[:border] = ink[-border:] = 0
    ink[:, :border] = ink[:, -border:] = 0
    # Opening only removes near-page-width rules, leaving ordinary word headlines.
    rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(15, width // 3)), np.uint8))
    ink[rules > 0] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    _, _, widths, heights, areas = stats.T
    keep = (areas >= max(3, round(gray.size / 340_000))) & (heights <= height * 0.32)
    keep &= (widths <= width * 0.8) & (widths * heights <= gray.size * 0.12)
    keep[0] = False
    return keep[:count][labels].astype(np.uint8)


def deskew(gray: np.ndarray, ink: np.ndarray) -> np.ndarray:
    if np.count_nonzero(ink) < 100:
        return gray
    height, width = gray.shape
    factor = min(1, 600 / max(height, width))
    thumb = cv2.resize(
        ink.astype(np.float32), (max(1, round(width * factor)), max(1, round(height * factor))),
        interpolation=cv2.INTER_AREA,
    )
    h, w = thumb.shape

    def score(degrees: float) -> float:
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1)
        rows = cv2.warpAffine(thumb, matrix, (w, h)).sum(axis=1)
        return float(np.mean(np.square(np.diff(rows))))

    upright = score(0)
    angles = np.arange(-10, 10.1, 1)
    best = max(angles, key=score)
    best = max(np.arange(best - 0.75, best + 0.8, 0.25), key=score)
    if abs(best) < 0.6 or score(best) < upright * 1.12:
        return gray
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), best, 1)
    return cv2.warpAffine(gray, matrix, (width, height), borderValue=255)


def segment(ink: np.ndarray, line_boxes: tuple[Box, ...] | None = None) -> tuple[Region, ...]:
    height, width = ink.shape
    detected_lines = line_boxes is not None
    if line_boxes is None:
        row_ranges = close_gaps(spans(ink.sum(axis=1) >= max(2, round(width * 0.002))), max(2, height // 260))
        line_boxes = tuple((0, top, width, bottom) for top, bottom in row_ranges)
    regions: list[Region] = []
    for line, (start, top, end, bottom) in enumerate(line_boxes):
        line_height = bottom - top
        if line_height < 6 or line_height > height * 0.32:
            continue
        row = ink[top:bottom, start:end]
        min_column_ink = max(1, round(line_height * 0.06)) if detected_lines else 1
        gap = 0.17 if detected_lines else 0.22
        groups = close_gaps(spans(row.sum(axis=0) >= min_column_ink), max(2, round(line_height * gap)))
        for left, right in groups:
            crop = row[:, left:right]
            if right - left < max(4, line_height * 0.23) or crop.sum() < max(14, line_height):
                continue
            min_row_ink = max(1, round((right - left) * 0.035)) if detected_lines else 1
            ys = np.flatnonzero(crop.sum(axis=1) >= min_row_ink)
            if ys.size:
                regions.append(Region(line, (start + left, top + int(ys[0]), start + right, top + int(ys[-1]) + 1)))
    return tuple(regions)


def normalize_lighting(raw: np.ndarray) -> np.ndarray:
    # Low-resolution illumination estimate avoids blurring the actual strokes.
    height, width = raw.shape
    factor = min(1, 340 / max(raw.shape))
    small = cv2.resize(raw, (max(1, round(width * factor)), max(1, round(height * factor))),
                       interpolation=cv2.INTER_AREA)
    background = cv2.GaussianBlur(small, (0, 0), 7)
    background = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(raw, np.maximum(background, 32), scale=255)


def isolate_pdf_text(page: Page, find_lines: Callable[[np.ndarray], tuple[Box, ...]]) -> Page:
    gray = page.gray
    height, width = gray.shape
    ink = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 9)
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(21, width // 17)), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(21, height // 24), 1), np.uint8))
    rules = cv2.dilate(horizontal | vertical, np.ones((3, 3), np.uint8))
    clean = cv2.inpaint(gray, rules, 3, cv2.INPAINT_TELEA) if rules.any() else gray
    boxes = find_lines(clean)
    return Page(clean, text_mask(clean), tuple(Region(line, box) for line, box in enumerate(boxes)))


def prepare_page(upload: Upload, find_lines: Callable[[np.ndarray], tuple[Box, ...]] | None = None) -> Page:
    raw = np.asarray(upload.image.convert("L"))
    if min(raw.shape) < 140:
        empty = np.zeros_like(raw)
        return Page(raw, empty, (), "This page is too small. Upload a larger, clearer photo or scan.")
    gray = normalize_lighting(raw)
    ink = text_mask(gray)
    corrected = deskew(gray, ink)
    if corrected is not gray:
        gray, ink = corrected, text_mask(corrected)
    regions = segment(ink)
    # Margins, shadows and notebook rules can join adjacent rows in a projection.
    # A fitted line detector can recover handwriting lost in those merged rows.
    occupied_rows = float(np.mean(ink.sum(axis=1) >= max(2, round(gray.shape[1] * 0.002))))
    if find_lines is not None and ink.any():
        boxes = find_lines(gray)
        local_ink = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12)
        localized = segment(local_ink, boxes)
        if len(localized) >= 3 and (occupied_rows >= 0.65 or len(localized) >= max(8, len(regions) * 1.45)):
            ink, regions = local_ink, localized
    density = float(ink.mean())
    too_little = "There is too little clear handwriting here. Add more handwriting or upload a clearer photo."
    if not regions or density > 0.32:
        return Page(gray, ink, regions, too_little)
    # Measure edge strength around handwriting, independent of blank margins.
    neighborhood = cv2.dilate(ink, np.ones((5, 5), np.uint8)).astype(bool)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    if float(laplacian[neighborhood].var()) < 66:
        retry = "This page looks blurry. Retake the photo in good light with the handwriting in focus."
        return Page(gray, ink, regions, retry)
    if density < 0.00035 or len(regions) < 3:
        return Page(gray, ink, regions, too_little, sparse=True)
    return Page(gray, ink, regions)
