"""Train an English, Marathi, Hindi, or Bengali OCR decoder from labeled Parquet splits."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import unicodedata

import cv2
import numpy as np

from .config import MODEL_DIR
from .language_detection import IndraRecognizer
from .marathi_ocr import (
    DECODER_MODELS, DECODER_SCRIPTS, Decoder, decoder_features, greedy_read, ocr_alphabet, word_crop, world_logits,
)
from .preprocessing import normalize_lighting


@dataclass(frozen=True)
class WordSample:
    crop: np.ndarray
    text: str
    is_word: bool
    source: str


def training_crop(gray: np.ndarray, height: int) -> np.ndarray | None:
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if ink.mean() > 127:
        gray, ink = 255 - gray, 255 - ink
    # Some dataset images retain the printed boundaries of the source cell.
    # Ignore near-edge rules so the decoder sees the handwriting at its true scale.
    gray = gray.copy()
    for image, mask in ((gray, ink), (gray.T, ink.T)):
        border = max(1, round(len(image) * 0.12))
        edges = np.r_[0:border, len(image) - border:len(image)]
        rules = edges[(mask[edges] != 0).mean(axis=1) >= 0.78]
        image[rules] = 255
        mask[rules] = 0
    if not ink.any():
        return None
    x, y, width, height_px = cv2.boundingRect(ink)
    return word_crop(gray, (x, y, x + width, y + height_px), height)


def read_split(path, alphabet, height, exclude=(), *, normalize_photos=False):
    import pyarrow.parquet as pq

    known = set(alphabet[1:])
    seen = set(exclude)
    rows = []
    parquet = pq.ParquetFile(path)
    columns = ["image", "label", "type"]
    columns.extend(name for name in ("page_id", "filename") if name in parquet.schema_arrow.names)
    for batch in parquet.iter_batches(columns=columns):
        for record in batch.to_pylist():
            text = unicodedata.normalize("NFC", record["label"].strip())
            data = record["image"]["bytes"]
            digest = sha256(data).digest()
            if digest in seen or not text or not set(text) <= known:
                continue
            gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError(f"An image in {path} could not be decoded.")
            if normalize_photos:
                gray = normalize_lighting(gray)
            crop = training_crop(gray, height)
            if crop is None:
                continue
            source = record.get("page_id") or record.get("filename") or digest.hex()
            rows.append(WordSample(crop, text, record["type"] == "Word", source))
            seen.add(digest)
    return rows, seen


def encode(engine, rows, alphabet):
    inputs = [sample.crop for sample in rows]
    features = [None] * len(rows)
    baseline = [""] * len(rows)
    full_alphabet = ("", *engine.groups["world"][1].chars)
    for index, restricted, full in world_logits(engine, inputs, alphabet):
        features[index] = restricted
        baseline[index] = greedy_read(full, full_alphabet)[0]
    return features, baseline


def edit_distance(first: str, second: str) -> int:
    previous = list(range(len(second) + 1))
    for index, char in enumerate(first, 1):
        row = [index]
        for column, other in enumerate(second, 1):
            row.append(min(previous[column] + 1, row[-1] + 1, previous[column - 1] + (char != other)))
        previous = row
    return previous[-1]


def score(truth, predicted):
    errors = sum(edit_distance(label, reading) for label, reading in zip(truth, predicted, strict=True))
    exact = sum(label == reading for label, reading in zip(truth, predicted, strict=True))
    return errors / sum(map(len, truth)), exact


def fit(logits, rows, alphabet, epochs):
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(47)
    rng = np.random.default_rng(47)
    indices = rng.permutation(len(rows))
    dev_count = max(1, len(indices) * 15 // 100)
    training, development = indices[dev_count:], indices[:dev_count]
    mapping = {char: index for index, char in enumerate(alphabet)}
    encoded = [torch.tensor([mapping[char] for char in sample.text], dtype=torch.long) for sample in rows]
    features = [torch.from_numpy(decoder_features(matrix)) for matrix in logits]
    model = torch.nn.Conv1d(len(alphabet), len(alphabet), 3, padding=1)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.05)
    dev_labels = [rows[index].text for index in development]
    words = frozenset(rows[index].text for index in training if rows[index].is_word)

    def snapshot():
        return Decoder(alphabet, model.weight.detach().numpy().transpose(2, 1, 0).copy(),
                       model.bias.detach().numpy().copy(), words)

    def dev_score(decoder):
        return score(dev_labels, [greedy_read(decoder.correct(logits[i]), alphabet)[0] for i in development])

    best = snapshot()
    best_error, best_exact = dev_score(best)
    print(f"Train {len(training)} crops, internal development {len(development)} crops. Initial CER {best_error:.2%}.", flush=True)
    for epoch in range(epochs):
        sampled = rng.permutation(training)
        for offset in range(0, len(sampled), 32):
            batch = sampled[offset:offset + 32]
            inputs = torch.nn.utils.rnn.pad_sequence([features[i] for i in batch], batch_first=True)
            base = torch.nn.utils.rnn.pad_sequence([torch.from_numpy(logits[i]) for i in batch], batch_first=True)
            corrected = base + model(inputs.transpose(1, 2)).transpose(1, 2)
            loss = torch.nn.functional.ctc_loss(
                corrected.log_softmax(-1).transpose(0, 1), torch.cat([encoded[i] for i in batch]),
                [len(logits[i]) for i in batch], [len(encoded[i]) for i in batch], zero_infinity=True,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        candidate = snapshot()
        error, exact = dev_score(candidate)
        if (error, -exact) < (best_error, -best_exact):
            best, best_error, best_exact = candidate, error, exact
        print(f"Epoch {epoch + 1:2d} | development CER {error:.2%} | exact {exact}/{len(development)}", flush=True)
    return best


def main(default_language=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("validation", type=Path)
    if default_language is None:
        parser.add_argument("--language", choices=DECODER_MODELS, required=True)
    else:
        parser.set_defaults(language=default_language)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=36)
    args = parser.parse_args()
    if args.epochs < 1 or args.train.resolve() == args.validation.resolve():
        parser.error("Provide distinct training and validation files and at least one epoch.")
    output = args.output if args.output is not None else MODEL_DIR / DECODER_MODELS[args.language]

    engine = IndraRecognizer().engine
    alphabet = ocr_alphabet(engine.groups["world"][1], args.language)
    normalize_photos = args.language != "Marathi"
    validation, hashes = read_split(args.validation, alphabet, engine.height, normalize_photos=normalize_photos)
    training, _ = read_split(args.train, alphabet, engine.height, hashes, normalize_photos=normalize_photos)
    if len(training) < 10 or not validation:
        parser.error(f"The dataset must contain readable {args.language} training and validation images.")
    train_logits, _ = encode(engine, training, alphabet)
    decoder = fit(train_logits, training, alphabet, args.epochs)
    valid_logits, baseline = encode(engine, validation, alphabet)
    labels = [sample.text for sample in validation]
    fixed = [greedy_read(logits, alphabet)[0] for logits in valid_logits]
    adapted = [greedy_read(decoder.correct(logits), alphabet)[0] for logits in valid_logits]
    script_baseline = f"{DECODER_SCRIPTS[args.language]}-only greedy"
    for name, predictions in (("Indra world greedy", baseline), (script_baseline, fixed), ("Trained decoder", adapted)):
        error, exact = score(labels, predictions)
        print(f"Validation | {name} | CER {error:.2%} | exact {exact}/{len(labels)}", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as handle:
        staged = Path(handle.name)
        try:
            np.savez_compressed(handle, alphabet=decoder.alphabet, kernel=decoder.kernel,
                                bias=decoder.bias, words=sorted(decoder.words))
        except BaseException:
            handle.close()
            staged.unlink(missing_ok=True)
            raise
    try:
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
