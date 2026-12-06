"""Explainable, script-aware nearest-neighbor writer matching."""

from collections.abc import Iterable, Sequence
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.special import expit
from sklearn.metrics.pairwise import euclidean_distances

from .characters import CharacterRecognizer
from .config import MIN_WRITER_SIMILARITY, STYLE_VECTOR_SIZE, MatchSettings
from .digits import normalize_digit
from .language_detection import Reading, ScriptRegion
from .preprocessing import Box, Page, Region, same_page, spans

UNCLASSIFIED = "Unclassified"
LETTER_PREFIX = "Letter:"
DIGIT_PREFIX = "Digit:"
CHARACTER_PREFIXES = (LETTER_PREFIX, DIGIT_PREFIX)
VECTOR_SIZE = STYLE_VECTOR_SIZE
Style = dict[str, list[list[float]]]


@dataclass(frozen=True)
class Reference:
    writer_id: str
    name: str
    style: Style
    file_hash: str | None = None
    fingerprint: bytes | None = None


@dataclass(frozen=True)
class Candidate:
    writer_id: str
    name: str
    score: float
    comparable_regions: int
    shared_script: bool
    numeric_only: bool = False


@dataclass(frozen=True)
class StyleRegion:
    box: Box
    script: str
    vector: list[float]
    line: int


def find_saved_page(file_hash: str | None, fingerprint: bytes | None, references: list[Reference]) -> Reference | None:
    exact = next((reference for reference in references if file_hash and reference.file_hash == file_hash), None)
    if exact or fingerprint is None:
        return exact
    matches = {}
    for reference in references:
        saved = getattr(reference, "fingerprint", None)
        if saved is not None and same_page(fingerprint, saved):
            matches[reference.writer_id] = reference
    return next(iter(matches.values())) if len(matches) == 1 else None


def combine_page_styles(pages: list[Style]) -> Style:
    combined: Style = defaultdict(list)
    for style in pages:
        for script, vectors in style.items():
            indices = np.linspace(0, len(vectors) - 1, min(len(vectors), 24), dtype=int)
            combined[script].extend(vectors[index] for index in indices)
    return {script: [vectors[i] for i in np.linspace(0, len(vectors) - 1, min(len(vectors), 240), dtype=int)]
            for script, vectors in combined.items()}


def orientation_histogram(angles: np.ndarray, weights: np.ndarray) -> np.ndarray:
    hist, _ = np.histogram(angles, bins=8, range=(0, np.pi), weights=weights)
    return np.sqrt(hist / max(float(hist.sum()), 0.01))


def describe(crop: np.ndarray, gap: float) -> list[float]:
    height, width = crop.shape
    target_width = max(4, min(720, round(width * 40 / height)))
    mask = cv2.resize(crop.astype(np.float32), (target_width, 40), interpolation=cv2.INTER_LINEAR)
    mask = np.pad(mask, 1)
    gx = cv2.Sobel(mask, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(mask, cv2.CV_32F, 0, 1)
    angle = np.mod(np.arctan2(gy, gx), np.pi)
    magnitude = np.hypot(gx, gy)
    bands = (slice(None), slice(1, 15), slice(28, 41))
    orientations = [orientation_histogram(angle[band], magnitude[band]) for band in bands]
    orientations = [hist * weight for hist, weight in zip(orientations, (0.65, 0.28, 0.28))]

    binary = (mask >= 0.5).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    widths, heights = stats[1:, 2], stats[1:, 3]
    components = heights >= 6
    distances = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    cores = distances[(distances > 0) & (distances >= cv2.dilate(distances, np.ones((3, 3), np.uint8)))]
    blanks = [end - start for start, end in spans(~binary[:, 1:-1].any(axis=0))]

    # Correlation of x and y within components captures directional slant.
    slants = []
    for index in np.flatnonzero(components) + 1:
        x, y, w, h, _ = stats[index]
        ys, xs = np.nonzero(labels[y:y + h, x:x + w] == index)
        if xs.std() > 0.1 and ys.std() > 0.1:
            slants.append(float(np.corrcoef(xs, ys)[0, 1]))
    scalars = np.array([
        np.mean(binary[1:-1, 1:-1]) * 2,
        np.median(cores) / 6 if cores.size else 0,
        np.percentile(cores, 90) / 9 if cores.size else 0,
        np.median(widths[components] / heights[components]) if components.any() else 0,
        len(widths) * 16 / target_width,
        np.mean(blanks) / 14 if blanks else 0,
        (np.mean(slants) + 1) / 2 if slants else 0.5,
        gap,
    ])
    weights = np.array([0.60, 0.85, 0.68, 0.42, 0.45, 0.42, 0.60, 0.38])
    return np.concatenate([*orientations, np.clip(scalars, 0, 1) * weights]).round(5).tolist()


def overlap(first: Box, second: Box) -> int:
    return max(0, min(first[2], second[2]) - max(first[0], second[0]))


def extract_style_regions(page: Page, tagged_regions: tuple[ScriptRegion, ...]) -> tuple[StyleRegion, ...]:
    tags: dict[int, list[ScriptRegion]] = defaultdict(list)
    for region in tagged_regions:
        tags[region.line].append(region)
    described = []
    previous: Region | None = None
    regions = page.regions
    if len(regions) > 240:
        indices = np.linspace(0, len(regions) - 1, 240, dtype=int)
        regions = tuple(regions[index] for index in indices)
    for region in regions:
        left, top, right, bottom = region.box
        intersecting = [tag for tag in tags[region.line] if overlap(region.box, tag.box) > 0]
        scripts = {tag.script for tag in intersecting}
        if len(scripts) > 1 and len({tag.box for tag in intersecting}) > 1:
            pieces = [(tag.script, max(left, tag.box[0]), min(right, tag.box[2])) for tag in intersecting]
        else:
            script = next(iter(scripts)) if len(scripts) == 1 else UNCLASSIFIED
            pieces = [(script, left, right)]
        gap = 0.34
        if previous and previous.line == region.line:
            gap = (left - previous.box[2]) / max(1, bottom - top)
        previous = region
        for script, start, end in pieces:
            crop = page.ink[top:bottom, start:end]
            if crop.shape[1] >= 5 and crop.sum() >= 16:
                described.append(StyleRegion((start, top, end, bottom), script, describe(crop, gap), region.line))
    return tuple(described)


def summarize_style(regions: Iterable[StyleRegion]) -> Style:
    style: Style = defaultdict(list)
    for region in regions:
        style[region.script].append(region.vector)
    return dict(style)


def extract_style(page: Page, tagged_regions: tuple[ScriptRegion, ...]) -> Style:
    return summarize_style(extract_style_regions(page, tagged_regions))


def extract_letter_styles(page: Page, readings: Iterable[Reading], character_model: CharacterRecognizer | None = None) -> Style:
    letters: Style = defaultdict(list)
    candidates = []
    minimum = 0.65 if character_model else 0.80
    for reading in readings:
        word = reading.text.strip(".,;:!?'\"()")
        if reading.confidence < minimum or not (word.isascii() and word.isalpha() and len(word) >= 2):
            continue
        left, top, right, bottom = reading.box
        crop = page.ink[top:bottom, left:right]
        glyphs = spans(crop.any(axis=0))
        # Avoid assigning the wrong letter when handwriting touches or the word box is incomplete.
        if len(glyphs) != len(word):
            continue
        for letter, (start, end) in zip(word, glyphs):
            glyph = crop[:, start:end]
            rows = np.flatnonzero(glyph.any(axis=1))
            if rows.size >= 5 and glyph.sum() >= 12:
                glyph = glyph[rows[0]:rows[-1] + 1]
                key = LETTER_PREFIX + letter
                if reading.confidence >= 0.80:
                    if len(letters[key]) < 20:
                        letters[key].append(describe(glyph, 0))
                else:
                    candidates.append((letter, glyph))
    if character_model and candidates:
        images = np.stack([normalize_digit(glyph.astype(np.uint8) * 255) for _, glyph in candidates])
        verified = character_model.agrees(images, [letter for letter, _ in candidates])
        for (letter, glyph), match in zip(candidates, verified):
            if match and len(letters[LETTER_PREFIX + letter]) < 20:
                letters[LETTER_PREFIX + letter].append(describe(glyph, 0))
    return dict(letters)


def extract_digit_styles(digits: Iterable[tuple[int | str, np.ndarray]]) -> Style:
    styles: Style = defaultdict(list)
    for digit, image in digits:
        ink = image >= 32
        y, x = np.nonzero(ink)
        if y.size >= 5:
            samples = styles[f"{DIGIT_PREFIX}{digit}"]
            if len(samples) < 24:
                samples.append(describe(ink[y.min():y.max() + 1, x.min():x.max() + 1], 0))
    return dict(styles)


def compare_regions(query: np.ndarray, reference: np.ndarray) -> float:
    distances = euclidean_distances(query, reference)
    coverage = []
    for direction in (distances, distances.T):
        neighbors = min(3, direction.shape[1])
        nearest = np.partition(direction, neighbors - 1, axis=1)[:, :neighbors].mean(axis=1)
        coverage.append(0.7 * np.median(nearest) + 0.3 * np.quantile(nearest, 0.75))
    centroid_distance = np.linalg.norm(np.median(query, axis=0) - np.median(reference, axis=0))
    # Both pages should have comparable regions. A small cluster of matching
    # shapes on one page is weak evidence when the rest of the reference differs.
    distance = 0.6 * np.mean(coverage) + 0.4 * centroid_distance
    return float(np.exp(-distance * 1.17))


def style_quantiles(vectors: np.ndarray) -> np.ndarray:
    return np.quantile(vectors, [0.15, 0.35, 0.5, 0.65, 0.85], axis=0)


def style_distances(query: np.ndarray, reference: np.ndarray, query_quantiles: np.ndarray,
                    reference_quantiles: np.ndarray) -> np.ndarray:
    return np.r_[1 - compare_regions(query, reference), np.abs(query_quantiles - reference_quantiles).mean(axis=0)]


def compare_profile(vectors, groups, settings: MatchSettings, script: str) -> float:
    # The fitted comparisons come from Latin handwriting. Other scripts retain
    # the original visual features until there are writer-labeled benchmarks.
    model = settings.style_model if script == "Latin" else ()
    query = np.asarray(vectors)
    quantiles = style_quantiles(query) if model else None

    def similarity(reference):
        if not model:
            return compare_regions(query, reference)
        distance = style_distances(query, reference, quantiles, style_quantiles(reference))
        bias = model[-1]
        return float(expit(distance @ model[:-1] + bias) / expit(bias))

    eligible = [np.asarray(group) for group in groups if len(group) >= settings.min_regions]
    best = max((similarity(group) for group in eligible), default=0.0)
    if len(groups) == 1:
        return best
    # A new text can contain letter shapes split across different reference
    # pages. Equal per-page limits keep longer pages from dominating the pool.
    pooled = np.concatenate([np.asarray(group)[np.linspace(0, len(group) - 1, min(len(group), 40), dtype=int)]
                             for group in groups if group])
    coverage = similarity(pooled)
    return max(best, 0.75 * coverage + 0.25 * best) if eligible else coverage


def compare_character_profiles(query: Style, samples: list[Reference], prefix: str, *,
                               min_characters: int, min_regions: int, per_reference: int) -> tuple[float, int] | None:
    digits = prefix == DIGIT_PREFIX
    characters = {key: np.asarray(vectors) for key, vectors in query.items()
                  if key.startswith(prefix) and len(vectors) >= (1 if digits else 2)}
    if len(characters) < min_characters:
        return None

    def compare(known: Style) -> tuple[float, int] | None:
        scores, counts = [], []
        for key, vectors in characters.items():
            examples = known.get(key, ())
            if len(examples) >= 2:
                scores.append(compare_regions(vectors, np.asarray(examples)))
                counts.append(len(vectors))
        total = sum(counts)
        if len(counts) < min_characters or total < min_regions:
            return None
        return float(np.average(scores, weights=np.sqrt(counts) if digits else None)), total

    pooled = compare({key: [vector for sample in samples for vector in sample.style.get(key, ())[:per_reference]]
                      for key in characters})
    if pooled is None or len(samples) == 1:
        return pooled

    # Compare a style from one reference page as well as the pooled profile.
    # Sparse overlap needs stronger agreement than comparable coverage.
    best = pooled
    for sample in samples:
        variant = compare(sample.style)
        if variant is not None:
            similarity, support = variant
            adjusted = similarity - 0.12 * (1 - support / pooled[1])
            if adjusted > best[0]:
                best = adjusted, support
    return best


def letter_similarity(query: Style, samples: list[Reference]) -> float | None:
    result = compare_character_profiles(query, samples, LETTER_PREFIX, min_characters=3, min_regions=6, per_reference=10)
    return result[0] if result else None


def digit_similarity(query: Style, samples: list[Reference]) -> tuple[float, int] | None:
    return compare_character_profiles(query, samples, DIGIT_PREFIX, min_characters=2, min_regions=8, per_reference=16)


def rank_writers(query: Style, references: list[Reference], settings: MatchSettings) -> list[Candidate]:
    writers: dict[str, list[Reference]] = defaultdict(list)
    for reference in references:
        writers[reference.writer_id].append(reference)

    ranked, numeric = [], []
    for writer_id, samples in writers.items():
        script_scores, region_counts = [], []
        fallback_scores, fallback_counts = [], []
        for script, vectors in query.items():
            if script.startswith(CHARACTER_PREFIXES):
                continue
            same_script = [sample.style[script] for sample in samples if script in sample.style]
            shared = script != UNCLASSIFIED and sum(map(len, same_script)) >= settings.min_regions
            if shared:
                groups = same_script
            elif script == UNCLASSIFIED:
                groups = [[vector for key, regions in sample.style.items() if not key.startswith(CHARACTER_PREFIXES)
                           for vector in regions] for sample in samples]
            else:
                groups = [sample.style[UNCLASSIFIED] for sample in samples if UNCLASSIFIED in sample.style]
            if sum(map(len, groups)) < settings.min_regions or len(vectors) < 2:
                continue
            value = compare_profile(vectors, groups, settings, script)
            if shared and script == "Latin":
                letters = letter_similarity(query, samples)
                if letters is not None:
                    value = 0.90 * value + 0.10 * letters
            scores, counts = (script_scores, region_counts) if shared else (fallback_scores, fallback_counts)
            scores.append(value)
            counts.append(len(vectors))
        shared_script = sum(region_counts) >= settings.min_regions
        scores, counts = (script_scores, region_counts) if shared_script else (fallback_scores, fallback_counts)
        digits = digit_similarity(query, samples)
        if digits is not None:
            numeric.append(Candidate(writer_id, samples[0].name, *digits, True, numeric_only=True))
        if sum(counts) >= settings.min_regions:
            penalty = 0 if shared_script else settings.unscripted_penalty
            score = max(0.0, float(np.average(scores, weights=np.sqrt(counts))) - penalty)
            if digits is not None and settings.min_digit_score < digits[0]:
                support = (digits[0] - settings.min_digit_score) / (1 - settings.min_digit_score)
                score += 0.20 * support * (1 - score)
            ranked.append(Candidate(writer_id, samples[0].name, score, sum(counts), shared_script))
    ranked.sort(key=lambda item: (-item.score, item.writer_id))
    numeric.sort(key=lambda item: (-item.score, item.writer_id))
    if numeric and numeric[0].score >= settings.min_digit_score and (not ranked or ranked[0].score < settings.min_score):
        return numeric
    return ranked or numeric


def decide_writer(ranked: Sequence[Candidate], settings: MatchSettings) -> tuple[Candidate | None, bool]:
    if not ranked:
        return None, False
    best = ranked[0]
    cutoff = settings.min_digit_score if best.numeric_only else max(MIN_WRITER_SIMILARITY, settings.min_score)
    margin = settings.min_digit_margin if best.numeric_only else settings.min_margin
    if best.score < cutoff or (not best.numeric_only and best.score == MIN_WRITER_SIMILARITY):
        return None, False
    if best.comparable_regions < settings.min_regions:
        return None, False
    if len(ranked) > 1 and (best.score == ranked[1].score or best.score - ranked[1].score < margin):
        return None, True
    return best, False


def choose_writer(ranked: Sequence[Candidate], settings: MatchSettings) -> Candidate | None:
    return decide_writer(ranked, settings)[0]


def find_mixed_writers(regions: tuple[StyleRegion, ...], references: list[Reference],
                       settings: MatchSettings) -> tuple[Candidate, ...]:
    minimum = max(4, settings.min_regions)
    if len(regions) < 2 * minimum or len({reference.writer_id for reference in references}) < 2:
        return ()

    # Compare within a script so a change of language does not look like a change of writer.
    by_script: dict[str, list[tuple[int, StyleRegion]]] = defaultdict(list)
    for index, region in enumerate(regions):
        by_script[region.script].append((index, region))
    matches: dict[str, Candidate] = {}
    for same_script in by_script.values():
        count = len(same_script)
        if count < 2 * minimum:
            continue
        size = max(minimum, min(16, count // 3))
        starts = sorted(set(range(0, count - size + 1, max(1, size // 2))) | {count - size})
        blocks: list[tuple[frozenset[int], Candidate]] = []
        visited: set[frozenset[int]] = set()

        def check_block(window: list[tuple[int, StyleRegion]]) -> None:
            ids = frozenset(index for index, _ in window)
            if len(ids) < minimum or ids in visited:
                return
            visited.add(ids)
            style = summarize_style(region for _, region in window)
            match = choose_writer(rank_writers(style, references, settings), settings)
            if match:
                blocks.append((ids, match))

        lines: dict[int, list[tuple[int, StyleRegion]]] = defaultdict(list)
        for item in same_script:
            lines[item[1].line].append(item)
        for line in lines.values():
            check_block(line)
        # Sweep both axes to compare separate sections and side-by-side notes.
        for axis in (1, 0):
            ordered = sorted(same_script, key=lambda item: item[1].box[axis] + item[1].box[axis + 2])
            for start in starts:
                check_block(ordered[start:start + size])
        for index, (first_ids, first) in enumerate(blocks):
            for second_ids, second in blocks[index + 1:]:
                if first.writer_id != second.writer_id and first_ids.isdisjoint(second_ids):
                    matches[first.writer_id] = first
                    matches[second.writer_id] = second
    return tuple(sorted(matches.values(), key=lambda match: (match.name.casefold(), match.writer_id)))
