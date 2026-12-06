"""Train an ONNX model on labeled, isolated English letters and digits."""

import argparse
import copy
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import nn

from .characters import CHARACTER_MODEL, CHARACTERS, CharacterRecognizer, prepare_character
from .config import DATASET_DIR
from .train_digits import SEED, batches, build_model, evaluate, export_model
from .train_local_digits import augment

VALIDATION_PRECISION = 0.97


def read_samples(manifest: Path) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    root = manifest.parent.resolve()
    seen: dict[bytes, tuple[np.ndarray, str]] = {}
    ambiguous: set[bytes] = set()
    counts: Counter[str] = Counter()
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"image", "label"}.issubset(reader.fieldnames or []):
            raise ValueError("The character manifest requires image and label columns.")
        for row in reader:
            counts["input"] += 1
            name, label = row["image"], row["label"]
            if not name or not label or len(label) != 1 or label not in CHARACTERS:
                raise ValueError(f"Expected one ASCII letter or digit on CSV line {reader.line_num}.")
            path = (root / name).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Invalid image path on CSV line {reader.line_num}.")
            with Image.open(path) as image:
                try:
                    glyph = prepare_character(image)
                except ValueError:
                    counts["unreadable"] += 1
                    continue
            fingerprint = hashlib.sha256(glyph.tobytes()).digest()
            if fingerprint in seen:
                counts["duplicates"] += 1
                if seen[fingerprint][1] != label:
                    ambiguous.add(fingerprint)
            else:
                seen[fingerprint] = glyph, label
    kept = [example for fingerprint, example in seen.items() if fingerprint not in ambiguous]
    if set(label for _, label in kept) != set(CHARACTERS):
        raise ValueError("The dataset needs samples for all 62 labels.")
    images, letters = zip(*kept)
    counts["ambiguous"] = len(ambiguous)
    counts["usable"] = len(kept)
    return np.stack(images), np.array([CHARACTERS.index(letter) for letter in letters]), dict(counts)


def choose_cutoff(correct: np.ndarray, confidence: np.ndarray) -> float:
    for cutoff in np.linspace(0.80, 0.995, 40):
        selected = confidence >= cutoff
        if selected.sum() >= 20 and correct[selected].mean() >= VALIDATION_PRECISION:
            return float(cutoff)
    raise ValueError("The candidate did not reach the required precision on validation characters.")


def train(manifest: Path, target: Path, epochs: int) -> dict:
    images, labels, counts = read_samples(manifest)
    training, reserved = train_test_split(np.arange(len(images)), test_size=0.30, stratify=labels, random_state=SEED)
    validation, test = train_test_split(reserved, test_size=0.50, stratify=labels[reserved], random_state=SEED)
    dev_batches = batches(images[validation], labels[validation])
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = build_model(len(CHARACTERS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0002)
    loss = nn.CrossEntropyLoss()
    best = None
    for epoch in range(1, epochs + 1):
        model.train()
        augmented = augment(images[training], rng)
        for batch, classes in batches(np.concatenate((images[training], augmented)), np.tile(labels[training], 2), shuffle=True):
            optimizer.zero_grad()
            loss(model(batch.float() / 255), classes).backward()
            optimizer.step()
        scheduler.step()
        correct, confidence = evaluate(model, dev_batches)
        try:
            cutoff = choose_cutoff(correct, confidence)
        except ValueError:
            cutoff = None
        key = (cutoff is not None, int(correct.sum()), int((confidence >= cutoff).sum()) if cutoff is not None else 0)
        if best is None or key > best[0]:
            best = key, epoch, cutoff, copy.deepcopy(model.state_dict())
        print(f"Epoch {epoch}/{epochs}  validation {correct.sum()}/{len(correct)}", flush=True)

    _, best_epoch, cutoff, state = best
    if cutoff is None:
        raise ValueError("No checkpoint passed the validation precision check.")
    model.load_state_dict(state)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        candidate = Path(folder) / target.name
        export_model(model, candidate, cutoff, metadata={"characters": CHARACTERS})
        runtime = CharacterRecognizer(candidate)
        predicted, scores = runtime.predict(images[test])
        correct = predicted == np.array(list(CHARACTERS))[labels[test]]
        selected = scores >= cutoff
        stats = {"test": len(test), "test_correct": int(correct.sum()), "test_accepted": int(selected.sum()),
                 "test_accepted_correct": int((selected & correct).sum())}
        del runtime
        candidate.replace(target)
    return {"dataset": str(manifest), "samples": counts, "label_count": len(CHARACTERS),
            "train": len(training), "validation": len(validation), "best_epoch": best_epoch,
            "validation_correct": best[0][1], "cutoff": cutoff, "validation_accepted": best[0][2], **stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATASET_DIR / "english-characters" / "english.csv")
    parser.add_argument("--output", type=Path, default=CHARACTER_MODEL)
    parser.add_argument("--epochs", type=int, default=32)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(4)
    report = train(args.manifest, args.output, args.epochs)
    path = args.output.with_name(f"{args.output.stem}-evaluation.json")
    summary = json.dumps(report, indent=2) + "\n"
    path.write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
