"""Read word crops with small adapters trained on Indra's visual features."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from indra_ocr.rec_preproc import pad_batch, widen, width_batches
from scipy.special import logsumexp, softmax

from .marathi_ocr import decoder_features, greedy_read

ENCODER_NAME = "visual-encoder.onnx"
SCRIPT_MODEL_NAME = "visual-scripts.npz"
VISUAL_OUTPUT = "visual_features"
VISUAL_CHANNELS = 128
WIDTH_SCALE = 1.35


class VisualEncoder:
    def __init__(self, model: Path | bytes):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        source = model if isinstance(model, bytes) else str(model)
        self.session = ort.InferenceSession(source, options, providers=["CPUExecutionProvider"])

    def encode(self, crops):
        crops = widen(crops, WIDTH_SCALE)
        for indices in width_batches([crop.shape[1] for crop in crops], max_batch=16):
            images, widths = pad_batch([crops[index] for index in indices])
            lengths, logits, channels = self.session.run(
                ["lengths", "logits", VISUAL_OUTPUT], {"x": images, "widths": widths},
            )
            for index, length, scores, features in zip(indices, lengths, logits, channels, strict=True):
                length = int(length)
                yield index, scores[:length], features[:, :length].T


def visual_input(logits, features):
    scale = np.sqrt(np.mean(np.square(features), axis=1, keepdims=True) + 1e-4)
    return np.concatenate((features / scale, decoder_features(logits)), axis=1)


def script_embedding(features):
    scale = np.sqrt(np.mean(np.square(features), axis=1, keepdims=True) + 1e-4)
    normalized = features / scale
    return np.concatenate((normalized.mean(axis=0), normalized.std(axis=0), normalized.max(axis=0)))


@dataclass(frozen=True)
class ScriptClassifier:
    scripts: tuple[str, ...]
    weights: np.ndarray
    bias: np.ndarray
    threshold: float

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as model:
            names = tuple(model["scripts"].tolist())
            weights, bias = model["weights"], model["bias"]
            threshold = float(model["threshold"])
        if (set(names) != {"Latin", "Devanagari", "Bengali"} or len(names) != 3
                or weights.shape != (VISUAL_CHANNELS * 3, len(names)) or bias.shape != (len(names),)
                or not np.isfinite(weights).all() or not np.isfinite(bias).all() or not 0 < threshold <= 1):
            raise ValueError(f"Invalid script classifier in {path.name}.")
        return cls(names, weights, bias, threshold)

    def predict(self, features):
        scores = softmax(script_embedding(features) @ self.weights + self.bias)
        top = int(scores.argmax())
        return self.scripts[top], float(scores[top])


@dataclass(frozen=True)
class VisualDecoder:
    alphabet: tuple[str, ...]
    layers: tuple[tuple[np.ndarray, np.ndarray], ...]
    words: frozenset[str]
    beam_alpha: float | None = None

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as model:
            alphabet = tuple(model["alphabet"].tolist())
            layers = tuple((model[f"weight_{i}"], model[f"bias_{i}"]) for i in range(3))
            words = frozenset(model["words"].tolist())
            alpha = float(model["beam_alpha"]) if "beam_alpha" in model else None
        channels = VISUAL_CHANNELS + len(alphabet)
        for size, (weight, bias) in zip((3, 3, 1), layers, strict=True):
            if weight.ndim != 3 or weight.shape[:2] != (size, channels) or weight.shape[2:] != bias.shape:
                raise ValueError(f"Invalid OCR decoder weights in {path.name}.")
            if not np.isfinite(weight).all() or not np.isfinite(bias).all():
                raise ValueError(f"Invalid OCR decoder weights in {path.name}.")
            channels = len(bias)
        if channels != len(alphabet) or not alphabet or alphabet[0] != "" or len(set(alphabet)) != len(alphabet):
            raise ValueError(f"Invalid OCR decoder alphabet in {path.name}.")
        if alpha is not None and not 0 <= alpha <= 1:
            raise ValueError(f"Invalid OCR decoder language weight in {path.name}.")
        return cls(alphabet, layers, words, alpha)

    def correct(self, logits, features):
        state = visual_input(logits, features)
        for weight, bias in self.layers[:-1]:
            padded = np.pad(state, ((1, 1), (0, 0)))
            state = np.maximum(bias + sum(padded[i:i + len(state)] @ matrix for i, matrix in enumerate(weight)), 0)
        weight, bias = self.layers[-1]
        return logits * 0.5 + state @ weight[0] + bias

    def read(self, logits, features, columns, world_alphabet, lm):
        scores = self.correct(logits[:, columns], features)
        return read_visual(scores, self.alphabet, columns, world_alphabet, lm, self.beam_alpha)


def read_visual(scores, alphabet, columns, world_alphabet, lm=None, alpha=None):
    if alpha is None or lm is None or not len(scores):
        return greedy_read(scores, alphabet)
    from indra_ocr.ctc import lm_inputs
    from indra_ocr.lm import beam_search

    blank, top_scores, top_ids = lm_inputs(scores, floor=0.003)
    tokens, times = beam_search(blank, top_scores, columns[top_ids], lm, alpha=alpha, beta=0, cand_floor=0.003)
    if not tokens:
        return "", 0.0
    local = np.searchsorted(columns, tokens)
    confidence = float(np.exp(scores[times, local] - logsumexp(scores[times], axis=1)).mean())
    return "".join(world_alphabet[token] for token in tokens), confidence


def decoder_path(folder: Path, language: str) -> Path:
    return folder / f"{language.lower()}-visual.npz"
