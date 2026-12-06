"""Recognize handwriting and identify shared-script languages from passages."""

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from threading import Lock

import numpy as np

from .config import MODEL_DIR
from .marathi_ocr import DECODER_MODELS, DECODER_SCRIPTS, Decoder, greedy_read, word_crop, world_scores
from .preprocessing import Box, Page
from .visual_ocr import ENCODER_NAME, SCRIPT_MODEL_NAME, ScriptClassifier, VisualDecoder, VisualEncoder, decoder_path

LANGUAGES = ("English", "Marathi", "Hindi", "Bengali")
SCRIPTS = ("Latin", "Devanagari", "Bengali")
MODEL_FILES = (
    "det.onnx", "rec.onnx", "rec_hw.onnx", "rec_world.onnx", "script.onnx",
    "hw.onnx", "meta.json", "lm.npz", "lm_world.npz", "LICENSE",
)

MARATHI = set("""
आहे आहेस आहेत आहोत आणि आम्ही तुम्ही तुझ्या तुमच्या आमच्या आपल्या माझ्या माझी माझे माझा
मला तुला त्याला तिला त्यांना यांना याचा त्याचा त्याची इथे तिथे कुठे काय कसे कशी कसा
कसं कोणाला जेव्हा तेव्हा म्हणून पण नाही नको बरोबर खूप छान चांगले चांगलं आपण साठी
सर्वांना शाळेत शाळेच्या गेलो गेलेले उद्या लिहितो लिहिले मित्रांसोबत मराठी
त्यामुळे यामुळे घेऊन करून येतो येते असते असतात होतेय व्हायला पाहिजे आवडते मीही
""".split())
HINDI = set("""
है हैं हूँ हूं यह वह नहीं मुझे तुम्हें तुम्हारे हमारा हमारी हमारे मेरा मेरी मेरे इसका इसके इसकी
उसका उसकी उसको उनका उनकी उनको इन्हें जिन्हें जिनका यहाँ यहां वहाँ वहां कहाँ कहां
क्यों कैसे कैसा कैसी कौन क्योंकि लेकिन तथा यदि अथवा जबकि जैसे वैसे इसलिए फिर
उन्होंने हमने मैंने उसने तुम्हारा आपका आपकी उनके लिए किया किये किया था थी होंगे
गया गई गए रही रहे जाएगा पढ़ना लिखना हिन्दी हिंदी अच्छी बहुत कृपया चाहिए
""".split())
SCRIPT_LANGUAGE = {"Latin": "English", "Bengali": "Bengali"}
DEVANAGARI_LANGUAGES = ("Marathi", "Hindi")
DEVANAGARI_TOKENS = re.compile(r"[\u0900-\u0963\u0971-\u097f]+|[।॥.!?]+")
HINDI_PASSAGE_WORDS = frozenset("अपना अपनी अपने जिनके जिनसे जिनकी जिसके जिसकी उससे उनसे तुम्हारी".split())
DEVANAGARI_PHRASES = {
    "Marathi": frozenset({"करत आहे", "झाले आहे", "करावे लागेल", "असे आहे", "येणार आहे", "केले आहे"}),
    "Hindi": frozenset({"के लिए", "के साथ", "के पास", "के रूप", "जिनके द्वारा", "में है", "हो गया", "कर रहा",
                        "रही है"}),
}
ENGLISH_WORDS = frozenset("""
a about after all also an and are as at be been before but by can could did do down each english
first for from get give go good had has have he her here him his how i if in into is it just know
like long look made make many may me more most much must my new no now of on one only or other
our out over people read said see she so some still such take than that the their them then there
these they thing this those through time to too two up us use very want was way we well were what
when where which who will with word work would writing year yes you your
""".split())


class ModelUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Reading:
    line: int
    box: Box
    text: str
    confidence: float
    script_hint: str | None = None


@dataclass(frozen=True)
class ScriptRegion:
    line: int
    box: Box
    script: str


@dataclass(frozen=True)
class LanguageResult:
    languages: tuple[str, ...] = ()
    uncertain_devanagari: bool = False
    regions: tuple[ScriptRegion, ...] = ()
    has_unread_regions: bool = False
    language_percentages: tuple[tuple[str, int], ...] = ()


def installed(model_dir: Path = MODEL_DIR) -> bool:
    return all((model_dir / filename).is_file() for filename in MODEL_FILES)


def script_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for char in text:
        if not char.isalpha():
            continue
        code = ord(char)
        if 0x0980 <= code <= 0x09FF:
            counts["Bengali"] += 1
        elif 0x0900 <= code <= 0x097F:
            counts["Devanagari"] += 1
        elif unicodedata.name(char, "").startswith("LATIN "):
            counts["Latin"] += 1
    return dict(counts)


def devanagari_vote(word: str) -> tuple[str | None, int]:
    word = "".join(char for char in unicodedata.normalize("NFC", word)
                   if 0x0900 <= ord(char) <= 0x097F and not char.isdecimal())
    word = word.strip("।॥")
    if word in MARATHI:
        return "Marathi", 3
    if word in HINDI:
        return "Hindi", 3
    if "ळ" in word or (len(word) >= 4 and word.endswith(("च्या", "मध्ये", "साठी", "तील", "ांना"))):
        return "Marathi", 2
    if len(word) >= 4 and word.endswith(("वाला", "वाली", "वाले", "इयों")):
        return "Hindi", 2
    return None, 0


def devanagari_passages(readings: list[Reading]):
    """Group ordered OCR text at punctuation, script changes and layout gaps."""
    words = []
    previous = None
    words_on_line = 0
    for reading in readings:
        if reading.confidence < 0.43:
            continue
        counts = script_counts(reading.text)
        if counts and set(counts) != {"Devanagari"}:
            if words:
                yield words
                words = []
            previous = None
            words_on_line = 0
            continue
        if "Devanagari" in counts and previous is not None:
            height = max(previous.box[3] - previous.box[1], reading.box[3] - reading.box[1], 1)
            if reading.line == previous.line:
                separate = reading.box[0] - previous.box[2] > height * 1.15
            else:
                separate = (reading.line != previous.line + 1 or words_on_line < 2
                            or reading.box[1] - previous.box[3] > height * 0.8)
                words_on_line = 0
            if separate and words:
                yield words
                words, words_on_line = [], 0
        for token in DEVANAGARI_TOKENS.findall(unicodedata.normalize("NFC", reading.text)):
            if token[0] in "।॥.!?":
                if words:
                    yield words
                    words = []
                previous, words_on_line = None, 0
            elif script_counts(token):
                words.append((token, reading.confidence))
                previous = reading
                words_on_line += 1
    if words:
        yield words


def devanagari_passage_language(words, marathi_words, hindi_words) -> str | None:
    if len(words) < 2:
        return None
    grammar = {language: {} for language in DEVANAGARI_LANGUAGES}
    vocabulary = {language: set() for language in DEVANAGARI_LANGUAGES}
    phrases = {language: set() for language in DEVANAGARI_LANGUAGES}
    for word, confidence in words:
        language, strength = ("Hindi", 3) if word in HINDI_PASSAGE_WORDS else devanagari_vote(word)
        if language is None and len(word) >= 5 and word.endswith(("ाची", "ाचे", "ांची", "ांचे", "ाचं")):
            language, strength = "Marathi", 2
        if language and confidence >= 0.62:
            grammar[language][word] = max(grammar[language].get(word, 0.0), strength * confidence)
        elif confidence >= 0.65 and script_counts(word)["Devanagari"] >= 3:
            if word in marathi_words and word not in hindi_words:
                vocabulary["Marathi"].add(word)
            elif word in hindi_words and word not in marathi_words:
                vocabulary["Hindi"].add(word)
    for (left, left_confidence), (right, right_confidence) in zip(words, words[1:]):
        if min(left_confidence, right_confidence) >= 0.62:
            pair = f"{left} {right}"
            for language, known in DEVANAGARI_PHRASES.items():
                if pair in known:
                    phrases[language].add(pair)
    scores = {
        language: sum(grammar[language].values()) + min(len(vocabulary[language]), 5) * 0.45
        + len(phrases[language]) * 3
        for language in DEVANAGARI_LANGUAGES
    }
    first, second = sorted(scores, key=scores.get, reverse=True)
    if scores[first] - scores[second] < 1.15:
        return None
    # Vocabulary from word crops serves as context only. A second language
    # needs two markers in a passage, or a grammatical phrase of its own.
    if phrases[first] or len(grammar[first]) >= 2:
        return first
    if not grammar[second] and len(vocabulary[first]) >= 3:
        return first
    return None


def has_english_passage(readings: list[Reading]) -> bool:
    """Check for a run of English words on a page dominated by another script."""
    for _, row in groupby(readings, key=lambda reading: reading.line):
        words = set()
        for reading in row:
            if set(script_counts(reading.text)) == {"Latin"} and reading.confidence >= 0.52:
                words.update(re.findall(r"[a-z]+", reading.text.lower()))
                if len(words) >= 3 and len(words & ENGLISH_WORDS) >= 2 and sum(map(len, words)) >= 9:
                    return True
            else:
                words.clear()
    return False


def detect_languages(readings: list[Reading], marathi_words: frozenset[str] = frozenset(),
                     hindi_words: frozenset[str] = frozenset()) -> LanguageResult:
    evidence: dict[str, float] = defaultdict(float)
    scripts: list[ScriptRegion] = []
    passage_readings = []
    script_letters: dict[str, int] = defaultdict(int)
    english_words: dict[str, float] = {}
    hint_counts: dict[str, int] = defaultdict(int)
    hint_runs: dict[str, int] = defaultdict(int)
    strong_text_runs: dict[str, int] = defaultdict(int)
    bengali_words: dict[str, float] = {}
    previous_hint = None
    previous_text_script = None
    run = 0
    text_run = 0
    unread = 0
    for reading in sorted(readings, key=lambda item: (item.line, item.box[0])):
        counts = script_counts(reading.text)
        hint = getattr(reading, "script_hint", None)
        if hint:
            hint_counts[hint] += 1
            key = (reading.line, hint)
            run = run + 1 if key == previous_hint else 1
            previous_hint = key
            hint_runs[hint] = max(hint_runs[hint], run)
            if hint not in counts or reading.confidence < 0.43:
                english = reading.text.strip(".,()!?;:\"'“”‘’").lower()
                if english in ENGLISH_WORDS and reading.confidence >= 0.52:
                    english_words[english] = max(english_words.get(english, 0.0), reading.confidence)
                script_letters[hint] += 2
                scripts.append(ScriptRegion(reading.line, reading.box, hint))
                counts = {}
        else:
            previous_hint = None
        if len(counts) == 1 and reading.confidence >= 0.90:
            name, count = next(iter(counts.items()))
            if count >= 2:
                key = (reading.line, name)
                text_run = text_run + 1 if key == previous_text_script else 1
                previous_text_script = key
                strong_text_runs[name] = max(strong_text_runs[name], text_run)
            else:
                previous_text_script = None
        else:
            previous_text_script = None
        if counts or (hint is None and DEVANAGARI_TOKENS.fullmatch(reading.text.strip())):
            passage_readings.append(reading)
        if not counts or reading.confidence < 0.43:
            unread += 1
            continue
        for script, letters in counts.items():
            if letters >= 2 or (script == "Devanagari" and reading.confidence >= 0.65):
                scripts.append(ScriptRegion(reading.line, reading.box, script))
            evidence[script] += min(letters, 5) * reading.confidence
            script_letters[script] += letters
        if set(counts) == {"Latin"} and reading.confidence >= 0.52:
            english = reading.text.strip(".,()!?;:\"'“”‘’").lower()
            if english in ENGLISH_WORDS:
                english_words[english] = max(english_words.get(english, 0.0), reading.confidence)
        if counts.get("Bengali", 0) >= 2 and len(counts) == 1:
            word = unicodedata.normalize("NFC", reading.text).strip("।॥.,()!?;:\"'“”‘’")
            if word:
                bengali_words[word] = max(bengali_words.get(word, 0.0), reading.confidence)

    confident_bengali_words = [word for word, confidence in bengali_words.items() if confidence >= 0.60]
    bengali_text_support = len(confident_bengali_words) >= 2 or any(
        script_counts(word).get("Bengali", 0) >= 5 and bengali_words[word] >= 0.95
        for word in bengali_words
    )
    languages = {language for script, language in SCRIPT_LANGUAGE.items()
                 if evidence[script] >= 2.1}
    # Handwritten initials, camera labels, and script confusions can contribute
    # a few Latin glyphs on otherwise non-English pages. Look for actual words.
    strong_english = any(len(word) >= 5 and confidence >= 0.85 for word, confidence in english_words.items())
    english_support = len(english_words) >= 2 and sum(english_words.values()) >= 1.25
    if evidence["Devanagari"] + evidence["Bengali"] >= 8 and not (english_support or strong_english):
        languages.discard("English")
    if not bengali_text_support and evidence["Devanagari"] >= 12 and evidence["Bengali"] < max(3.5, 0.07 * evidence["Devanagari"]):
        languages.discard("Bengali")
    devanagari_dominant = script_letters["Devanagari"] >= max(12, 4 * script_letters["Latin"])
    english_in_context = not devanagari_dominant or has_english_passage(passage_readings)
    if not english_in_context:
        # Treat scattered Latin OCR artifacts as unreadable gaps when grouping the Marathi/Hindi sentences.
        passage_readings = [word for word in passage_readings if set(script_counts(word.text)) != {"Latin"}]
    passage_letters: dict[str, int] = defaultdict(int)
    for words in devanagari_passages(passage_readings):
        language = devanagari_passage_language(words, marathi_words, hindi_words)
        if language:
            passage_letters[language] += sum(script_counts(word)["Devanagari"] for word, _ in words)
    languages.update(passage_letters)
    # Single initials and isolated script confusions are weak page evidence. A
    # short consecutive run can still establish a passage within a mixed page.
    supported = set(SCRIPTS)
    if sum(hint_counts.values()) >= 8:
        leading = max(hint_counts.values())
        supported = {script for script, count in hint_counts.items()
                     if count >= max(3, leading * 0.40) or hint_runs[script] >= 3}
        supported.update(script for script, longest in strong_text_runs.items() if longest >= 2)
        for script, language in SCRIPT_LANGUAGE.items():
            if script in supported and hint_counts[script] >= 5:
                languages.add(language)
            elif script not in supported:
                languages.discard(language)
        if "Devanagari" not in supported:
            languages.difference_update(DEVANAGARI_LANGUAGES)
    if strong_english or english_support:
        languages.add("English")
    if not english_in_context:
        languages.discard("English")
    # Weak Bengali OCR is unreliable when visual hints strongly favor Devanagari.
    if (
        not bengali_text_support
        and evidence["Bengali"] < 4.5
        and hint_counts["Devanagari"] >= max(5, 2 * hint_counts["Bengali"])
    ):
        languages.discard("Bengali")
    if not bengali_text_support:
        languages.discard("Bengali")
    has_deva = "Devanagari" in supported and (
        evidence["Devanagari"] >= 1.25 or any(s.script == "Devanagari" for s in scripts)
    )
    language_letters: dict[str, float] = defaultdict(float)
    if "English" in languages:
        language_letters["English"] += script_letters["Latin"]
    if "Bengali" in languages:
        language_letters["Bengali"] += script_letters["Bengali"]
    devanagari_languages = languages.intersection(DEVANAGARI_LANGUAGES)
    for language in devanagari_languages:
        language_letters[language] += passage_letters[language]
    total_letters = sum(language_letters.values())
    percentages: tuple[tuple[str, int], ...] = ()
    if total_letters:
        exact = {language: language_letters[language] * 100 / total_letters for language in languages}
        rounded = {language: int(value) for language, value in exact.items()}
        remaining = 100 - sum(rounded.values())
        for language in sorted(exact, key=lambda item: exact[item] - rounded[item], reverse=True)[:remaining]:
            rounded[language] += 1
        percentages = tuple((language, rounded[language]) for language in LANGUAGES if rounded.get(language, 0))
    return LanguageResult(
        tuple(language for language in LANGUAGES if language in languages),
        has_deva and not devanagari_languages,
        tuple(region for region in scripts if region.script in supported),
        unread >= max(2, len(readings) // 2),
        percentages,
    )


class IndraRecognizer:
    def __init__(self, folder: Path = MODEL_DIR, *, use_marathi_decoder: bool = True, use_visual_decoders: bool = True):
        if not installed(folder):
            raise ModelUnavailable("Language recognition needs the local OCR models. Run the model setup in README.md.")
        from indra_ocr import OrtOCR

        self.engine = OrtOCR(folder, threads=2, math=False)
        self.lock = Lock()
        self.decoders = {}
        self.decoder_columns = {}
        self.visual_encoder = None
        self.visual_lm = None
        self.script_classifier = None
        self.visual_decoders = {}
        self.visual_columns = {}
        if "world" in self.engine.groups:
            self.world_alphabet = ("", *self.engine.groups["world"][1].chars)
            token_ids = {char: index for index, char in enumerate(self.world_alphabet)}
            for language, filename in DECODER_MODELS.items():
                path = folder / filename
                if path.is_file() and (use_marathi_decoder or language != "Marathi"):
                    decoder = Decoder.load(path)
                    if any(char not in token_ids for char in decoder.alphabet):
                        raise ValueError(f"OCR decoder {filename} contains tokens missing from Indra.")
                    self.decoders[language] = decoder
                    self.decoder_columns[language] = [token_ids[char] for char in decoder.alphabet]
        self.decoder = self.decoders.get("Marathi")
        if use_visual_decoders and "world" in self.engine.groups:
            self._load_visual(folder, use_marathi_decoder)

    def _load_visual(self, folder, use_marathi_decoder):
        encoder_path = folder / ENCODER_NAME
        if not encoder_path.is_file():
            return
        token_ids = {char: index for index, char in enumerate(self.world_alphabet)}
        for language in DECODER_MODELS:
            path = decoder_path(folder, language)
            if path.is_file() and (use_marathi_decoder or language != "Marathi"):
                decoder = VisualDecoder.load(path)
                if any(char not in token_ids for char in decoder.alphabet):
                    raise ValueError(f"OCR decoder {path.name} contains tokens missing from Indra.")
                self.visual_decoders[language] = decoder
                self.visual_columns[language] = np.array([token_ids[char] for char in decoder.alphabet])
        if self.visual_decoders:
            self.visual_encoder = VisualEncoder(encoder_path)
            self.visual_lm = self.engine.lms.get(id(self.engine.groups["world"][0]), (None,))[0]
            path = folder / SCRIPT_MODEL_NAME
            if path.is_file():
                self.script_classifier = ScriptClassifier.load(path)

    @property
    def marathi_words(self) -> frozenset[str]:
        decoder = self.visual_decoders.get("Marathi", self.decoder)
        return decoder.words if decoder else frozenset()

    @property
    def hindi_words(self) -> frozenset[str]:
        decoder = self.visual_decoders.get("Hindi")
        return decoder.words if decoder else frozenset()

    def _visual_words(self, gray, regions, readings):
        if self.visual_encoder is None:
            return {}, {}
        crops = [word_crop(gray, region.box, self.engine.height) for region in regions]
        replacements = {}
        hints = {}
        for index, full, features in self.visual_encoder.encode(crops):
            original, original_confidence, _ = readings[index]
            counts = script_counts(original)
            if len(counts) > 1 or not len(full):
                continue
            script = next(iter(counts), None)
            if self.script_classifier:
                predicted, probability = self.script_classifier.predict(features)
                if probability >= self.script_classifier.threshold:
                    script = predicted
                    hints[index] = predicted
            if script == "Devanagari":
                vote, _ = devanagari_vote(original)
                options = (vote,) if vote and original_confidence >= 0.66 else ("Marathi", "Hindi")
            else:
                options = (SCRIPT_LANGUAGE.get(script),)
            best = None
            for language in options:
                decoder = self.visual_decoders.get(language)
                if decoder is None:
                    continue
                columns = self.visual_columns[language]
                text, confidence = decoder.read(full, features, columns, self.world_alphabet, self.visual_lm)
                corrected_vote, _ = devanagari_vote(text)
                if confidence < 0.52 or (script_counts(text).get(script, 0) < 2 and not corrected_vote):
                    continue
                if len(options) == 1 and script == "Devanagari" and corrected_vote != options[0]:
                    continue
                if set(counts) == {script} and confidence < original_confidence - 0.12 and text not in decoder.words:
                    continue
                support = confidence + (0.12 if text in decoder.words else 0) + (0.08 if corrected_vote == language else 0)
                if best is None or support > best[0]:
                    best = support, text, confidence
            if best:
                _, text, confidence = best
                replacements[index] = Reading(regions[index].line, regions[index].box, text, confidence)
        return replacements, hints

    def _correct_words(self, gray, regions, readings):
        if not self.decoders or self.engine.script is None:
            return {}
        scripts = {DECODER_SCRIPTS[language] for language in self.decoders}
        crops = [word_crop(gray, region.box, self.engine.height) for region in regions]
        groups, sure = self.engine.line_groups(crops, batch=16)
        original_scripts = [script_counts(reading[0]) for reading in readings]
        selected = [index for index, (group, certain, counts) in enumerate(zip(groups, sure, original_scripts))
                    if (group == "world" and certain) or scripts.intersection(counts)]
        line_votes: dict[int, set[str]] = defaultdict(set)
        if "Hindi" in self.decoders:
            for region, (text, confidence, _), counts in zip(regions, readings, original_scripts):
                if confidence >= 0.66 and set(counts) == {"Devanagari"}:
                    vote, _ = devanagari_vote(text)
                    if vote:
                        line_votes[region.line].add(vote)
        replacements = {}
        for position, full in world_scores(self.engine, [crops[i] for i in selected]):
            index = selected[position]
            original, original_confidence, _ = readings[index]
            counts = original_scripts[index]
            world_text, world_confidence = greedy_read(full, self.world_alphabet)
            world_counts = script_counts(world_text)
            if not world_counts:
                continue
            script = max(world_counts, key=world_counts.get)
            original_vote, _ = devanagari_vote(original)
            if script == "Devanagari":
                if "Bengali" in counts or ("Latin" in counts and original_confidence >= 0.78):
                    continue
                vote = original_vote if original_confidence >= 0.58 else None
                if vote is None and world_confidence >= 0.62:
                    vote, _ = devanagari_vote(world_text)
                if vote is None and line_votes.get(regions[index].line) == {"Hindi"}:
                    vote = "Hindi"
                language = "Hindi" if vote == "Hindi" and "Hindi" in self.decoders else "Marathi"
            else:
                if set(counts) != {script} or set(world_counts) != {script}:
                    continue
                language = SCRIPT_LANGUAGE.get(script)
            decoder = self.decoders.get(language)
            if decoder is None:
                continue
            logits = full[:, self.decoder_columns[language]]
            text, confidence = greedy_read(decoder.correct(logits), decoder.alphabet)
            if script_counts(text).get(script, 0) < 2 or confidence < 0.55:
                continue
            corrected_vote, _ = devanagari_vote(text)
            if language == "Hindi" and corrected_vote == "Marathi":
                continue
            if original_vote and original_confidence >= 0.66 and corrected_vote != original_vote:
                continue
            if confidence >= original_confidence - 0.06 or text in decoder.words:
                replacements[index] = Reading(regions[index].line, regions[index].box, text, confidence)
        return replacements

    def find_lines(self, gray: np.ndarray) -> tuple[Box, ...]:
        with self.lock:
            boxes = self.engine.detect(gray)
        lines = []
        for x0, y0, x1, y1, confidence in boxes:
            left, top, right, bottom = map(round, (x0, y0, x1, y1))
            height = bottom - top
            if confidence >= 0.57 and 9 <= height <= gray.shape[0] * 0.13 and right - left >= 1.25 * height:
                lines.append((left, top, right, bottom))
        return tuple(sorted(lines, key=lambda box: (box[1], box[0])))

    def handwritten_words(self, page: Page, readings: list[Reading]) -> list[Reading]:
        ordered = sorted(readings, key=lambda word: (word.line, word.box[0]))
        runs = []
        for _, words in groupby(ordered, key=lambda word: word.line):
            run = []
            for word in words:
                if word.confidence < 0.50 or sum(script_counts(word.text).values()) < 2:
                    continue
                if run and word.box[0] - run[-1].box[2] > 2.5 * (word.box[3] - word.box[1]):
                    if len(run) >= 3:
                        runs.append(run)
                    run = []
                run.append(word)
            if len(run) >= 3:
                runs.append(run)
        boxes = []
        for run in runs:
            xs, ys, rights, bottoms = zip(*(word.box for word in run))
            boxes.append((min(xs), min(ys), max(rights), max(bottoms)))
        accepted = [(run, score) for run, score in zip(runs, self.handwriting_scores(page.gray, boxes)) if score >= 0.60]
        # A single short label is weak evidence even when its lettering looks handwritten.
        if len({run[0].line for run, _ in accepted}) < 2:
            accepted = [(run, score) for run, score in accepted if len(run) >= 4 and score >= 0.88]
        return [word for run, _ in accepted for word in run]

    def handwriting_scores(self, gray: np.ndarray, boxes: list[Box]) -> list[float]:
        from indra_ocr.rec_preproc import crop_line, pad_batch, width_batches

        scores = [0.0] * len(boxes)
        if self.engine.hw_cls is None:
            return scores
        crops = [crop_line(gray, box, height=self.engine.height, max_width=2048) for box in boxes]
        with self.lock:
            for batch in width_batches([crop.shape[1] for crop in crops], max_batch=16):
                image, widths = pad_batch([crops[index] for index in batch])
                probabilities = self.engine.hw_cls.run(None, {"x": image, "widths": widths})[0]
                for index, probability in zip(batch, probabilities):
                    scores[index] = float(probability)
        return scores

    def handwritten_passages(self, page: Page) -> list[Reading]:
        if not page.regions:
            return []
        regions = page.regions[:96]
        boxes = [region.box for region in regions]
        with self.lock:
            predictions = self.engine.recognize(page.gray, np.asarray(boxes, dtype=np.float32), batch=16)
            words = [self.engine.line_words(box, prediction) for box, prediction in zip(boxes, predictions)]
        lines = []
        height, width = page.gray.shape
        for region, prediction, items in zip(regions, predictions, words):
            text, confidence, _ = prediction
            # Look for sustained text and avoid treating scattered diagram labels as a sentence.
            if confidence >= 0.61 and sum(script_counts(text).values()) >= 14:
                readings = []
                for item in items:
                    left, top, right, bottom = map(round, item.box)
                    box = (max(0, left), max(0, top), min(width, right), min(height, bottom))
                    if box[0] < box[2] and box[1] < box[3] and sum(script_counts(item.text).values()) >= 2:
                        readings.append(Reading(region.line, box, item.text, confidence))
                if len(readings) >= 4:
                    lines.append((region.box, readings))
        scores = self.handwriting_scores(page.gray, [box for box, _ in lines])
        confirmed = []
        for index, ((left, top, right, bottom), readings) in enumerate(lines):
            height = bottom - top
            supported = scores[index] >= 0.12 and any(
                other != index and score >= 0.12 and abs(box[1] - top) <= 3 * height
                and min(right, box[2]) - max(left, box[0]) >= height
                for other, ((box, _), score) in enumerate(zip(lines, scores))
            )
            if scores[index] >= 0.60 or supported:
                confirmed.extend(readings)
        return confirmed

    def read(self, page: Page) -> list[Reading]:
        # Broad line reads provide context. Independent word crops route a
        # short segment even when most of its line uses a different script.
        regions = page.regions
        if len(regions) > 240:
            indices = np.linspace(0, len(regions) - 1, 240, dtype=int)
            regions = tuple(regions[index] for index in indices)
        lines = {}
        for line, group in groupby(regions, key=lambda region: region.line):
            xs, ys, rights, bottoms = zip(*(region.box for region in group))
            lines[line] = (min(xs), min(ys), max(rights), max(bottoms))
        context = list(lines.items())[:72]
        crops = [region.box for region in regions]
        boxes = np.array([*crops, *(box for _, box in context)], dtype=np.float32)
        with self.lock:
            recognized = self.engine.recognize(page.gray, boxes, batch=16)
            corrected = self._correct_words(page.gray, regions, recognized[:len(crops)])
            visual, hints = self._visual_words(page.gray, regions, recognized[:len(crops)])
            corrected.update(visual)
            contextual_words = {
                line: (self.engine.line_words(box, result), result[1])
                for (line, box), result in zip(context, recognized[len(crops):])
            }
            local_words = [
                self.engine.line_words(box, result)
                for box, result in zip(crops, recognized[:len(crops)])
            ]
        readings = []
        for index, (region, (text, confidence, _), words) in enumerate(zip(regions, recognized, local_words)):
            left, _, right, _ = region.box
            full_words, full_conf = contextual_words.get(region.line, ((), 0.0))
            contained = [word for word in full_words if left <= (word.box[0] + word.box[2]) / 2 < right]
            local_scripts = set(script_counts(text))
            full_scripts = set(script_counts(" ".join(word.text for word in contained)))
            if contained and full_scripts and (
                (full_scripts == local_scripts and full_conf >= confidence - 0.06)
                or (confidence < 0.61 and full_conf >= confidence + 0.10)
            ):
                words, confidence = contained, full_conf
            if index in corrected and len(words) <= 1:
                readings.append(replace(corrected[index], script_hint=hints.get(index)))
                continue
            hint = hints.get(index)
            if not words:
                readings.append(Reading(region.line, region.box, "", 0.0, hint))
            for word in words:
                x0, y0, x1, y1 = (round(value) for value in word.box)
                # Keep original ink bounds when a single word covers the crop.
                box = region.box if len(words) == 1 else (max(left, x0), y0, min(right, x1), y1)
                if box[2] > box[0] and box[3] > box[1]:
                    readings.append(Reading(region.line, box, word.text, confidence, hint))
                    hint = None
        return readings
