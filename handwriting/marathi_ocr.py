"""Script-specific OCR decoders on top of Indra's frozen world recognizer."""

from dataclasses import dataclass
from pathlib import Path
from string import ascii_letters, digits

import numpy as np
from indra_ocr.rec_preproc import crop_line, pad_batch, widen, width_batches
from scipy.special import softmax

MODEL_NAME = "marathi-decoder.npz"
DECODER_MODELS = {
    "English": "english-decoder.npz",
    "Marathi": MODEL_NAME,
    "Hindi": "hindi-decoder.npz",
    "Bengali": "bengali-decoder.npz",
}
DECODER_SCRIPTS = {"English": "Latin", "Marathi": "Devanagari", "Hindi": "Devanagari", "Bengali": "Bengali"}
WORD_PUNCTUATION = frozenset(" '-’‘.,!?\":;()।॥")


@dataclass(frozen=True)
class Decoder:
    alphabet: tuple[str, ...]
    kernel: np.ndarray
    bias: np.ndarray
    words: frozenset[str]

    @classmethod
    def load(cls, path: Path) -> "Decoder":
        with np.load(path, allow_pickle=False) as model:
            alphabet = tuple(model["alphabet"].tolist())
            kernel, bias = model["kernel"], model["bias"]
            words = frozenset(model["words"].tolist())
        size = len(alphabet)
        if not alphabet or alphabet[0] != "" or kernel.shape != (3, size, size) or bias.shape != (size,):
            raise ValueError(f"Invalid OCR decoder weights in {path.name}.")
        if len(set(alphabet)) != size or not np.isfinite(kernel).all() or not np.isfinite(bias).all():
            raise ValueError(f"Invalid OCR decoder alphabet or weights in {path.name}.")
        return cls(alphabet, kernel, bias, words)

    def correct(self, logits: np.ndarray) -> np.ndarray:
        features = decoder_features(logits)
        padded = np.pad(features, ((1, 1), (0, 0)))
        corrected = logits + self.bias
        for offset, weights in enumerate(self.kernel):
            corrected += padded[offset:offset + len(features)] @ weights
        return corrected


def decoder_features(logits: np.ndarray) -> np.ndarray:
    return np.clip(logits - logits.max(axis=-1, keepdims=True), -15.0, 0.0) / 15.0


def devanagari_alphabet(vocab) -> tuple[str, ...]:
    return ("", *(s for s in vocab.chars if len(s) == 1 and 0x0900 <= ord(s) <= 0x097F))


def ocr_alphabet(vocab, language: str) -> tuple[str, ...]:
    if language in {"Hindi", "Marathi"}:
        return devanagari_alphabet(vocab)
    letters = ascii_letters if language == "English" else map(chr, range(0x0980, 0x0A00))
    allowed = WORD_PUNCTUATION.union(letters, digits)
    return ("", *(char for char in vocab.chars if char in allowed))


def world_scores(engine, crops: list[np.ndarray]):
    session, _ = engine.groups["world"]
    crops = widen(crops, engine.xscale.get(id(session), 1.0))
    for indices in width_batches([crop.shape[1] for crop in crops], max_batch=16):
        images, widths = pad_batch([crops[index] for index in indices])
        lengths, logits = session.run(["lengths", "logits"], {"x": images, "widths": widths})
        for index, length, scores in zip(indices, lengths, logits):
            yield index, scores[:int(length)]


def world_logits(engine, crops: list[np.ndarray], alphabet: tuple[str, ...]):
    _, vocab = engine.groups["world"]
    token_ids = {char: index for index, char in enumerate(vocab.chars, 1)}
    columns = [0, *(token_ids[char] for char in alphabet[1:])]
    for index, scores in world_scores(engine, crops):
        yield index, scores[:, columns], scores


def greedy_read(logits: np.ndarray, alphabet: tuple[str, ...]) -> tuple[str, float]:
    if not len(logits):
        return "", 0.0
    tokens = logits.argmax(axis=-1)
    keep = (tokens != 0) & np.r_[True, tokens[1:] != tokens[:-1]]
    if not keep.any():
        return "", 0.0
    probabilities = softmax(logits[keep], axis=-1)
    confidence = float(probabilities.max(axis=-1).mean())
    return "".join(alphabet[token] for token in tokens[keep]), confidence


def word_crop(gray: np.ndarray, box, height: int) -> np.ndarray:
    return crop_line(gray, box, height=height, max_width=512)
