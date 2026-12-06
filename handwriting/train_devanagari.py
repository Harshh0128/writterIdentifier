"""Train an isolated letter and numeral verifier on the DEVA-C-SET CSV splits."""

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import nn

from .characters import (
    DEVANAGARI_CHARACTERS, DEVANAGARI_LETTERS, DEVANAGARI_MODEL, CharacterRecognizer, prepare_character,
)
from .config import DATASET_DIR
from .digits import DEVANAGARI_DIGITS
from .train_characters import VALIDATION_PRECISION
from .train_digits import SEED, batches, evaluate, export_model
from .train_local_digits import augment

DEVANAGARI_DATASET = DATASET_DIR / "marathi" / "archive" / "DEVA-C-SET-CSV"
DEVANAGARI_ARCHIVE = DATASET_DIR / "marathi" / "archive.zip"
SOURCE_SIDE = 65


def read_samples(root: Path):
    if root.is_file():
        with ZipFile(root) as archive:
            return read_csv_samples(lambda name: archive.open(f"DEVA-C-SET-CSV/{name}"))
    return read_csv_samples(lambda name: (root / name).open("rb"))


def read_csv_samples(open_csv):
    samples = {"training": {}, "test": {}}
    counts = {split: Counter() for split in samples}
    conflicts = set()
    for subgroup, alphabet, first_id in (("DIGITS", DEVANAGARI_DIGITS, 0), ("CHAR", DEVANAGARI_LETTERS, 1)):
        for class_id, label in enumerate(alphabet, first_id):
            train_ids = set()
            for split, folder in (("training", "TRAIN_FILES"), ("test", "TEST_FILES")):
                path = f"{subgroup}/{folder}/{class_id}.csv"
                with open_csv(path) as source:
                    rows = np.loadtxt(source, delimiter=",", dtype=np.int32, skiprows=1, ndmin=2)
                if rows.shape[1] != SOURCE_SIDE ** 2 + 1 or ((rows[:, 1:] < 0) | (rows[:, 1:] > 255)).any():
                    raise ValueError(f"Expected an index and {SOURCE_SIDE ** 2} grayscale pixels in {path}.")
                ids = set(rows[:, 0])
                if len(ids) != len(rows) or train_ids.intersection(ids):
                    raise ValueError(f"Repeated source index in the published splits for {subgroup} class {class_id}.")
                if split == "training":
                    train_ids = ids
                counts[split]["input"] += len(rows)
                for pixels in rows[:, 1:].astype(np.uint8):
                    raw = pixels.reshape(SOURCE_SIDE, SOURCE_SIDE)
                    try:
                        # The outer canvas frame is visible in some exported JPEGs.
                        glyph = prepare_character(Image.fromarray(raw[2:-2, 3:-2]))
                    except ValueError:
                        counts[split]["blank"] += 1
                        continue
                    key = hashlib.sha256(glyph.tobytes()).digest()
                    previous = samples[split].get(key)
                    if previous:
                        counts[split]["duplicate"] += 1
                        if label != previous[1]:
                            conflicts.add(key)
                    else:
                        samples[split][key] = glyph, label

    training, test = samples["training"], samples["test"]
    overlap = training.keys() & test.keys()
    conflicts.update(key for key in overlap if training[key][1] != test[key][1])
    # The published splits repeat glyphs across files, leaving too few unique
    # examples of some classes on one side. Regroup before drawing new splits.
    unique = training | test
    images, labels = zip(*(pair for key, pair in unique.items() if key not in conflicts), strict=True)
    distribution = Counter(labels)
    if any(distribution[label] < 12 for label in DEVANAGARI_CHARACTERS):
        raise ValueError("A class has too few distinct glyphs for training, validation, and test splits.")
    counts = {**{f"published_{split}": dict(count) for split, count in counts.items()},
              "cross_split_duplicates": len(overlap), "conflicting_glyphs": len(conflicts),
              "usable_unique": len(labels), "samples_by_label": dict(distribution)}
    return np.stack(images), np.array([DEVANAGARI_CHARACTERS.index(label) for label in labels]), counts


def choose_cutoff(labels, correct, confidence):
    digit = labels < len(DEVANAGARI_DIGITS)
    for cutoff in np.linspace(0.75, 0.995, 50):
        accepted = confidence >= cutoff
        groups = (accepted & digit, accepted & ~digit)
        if all(group.sum() >= 20 and correct[group].mean() >= VALIDATION_PRECISION for group in groups):
            return float(cutoff)
    return None


def metrics(labels, predictions, confidence, cutoff):
    correct = predictions == labels
    accepted = confidence >= cutoff
    return {"samples": len(labels), "correct": int(correct.sum()), "accepted": int(accepted.sum()),
            "accepted_correct": int((accepted & correct).sum())}


def split_samples(labels):
    fit, holdout = train_test_split(np.arange(len(labels)), test_size=0.30, random_state=SEED, stratify=labels)
    development, test_ids = train_test_split(holdout, test_size=0.50, random_state=SEED, stratify=labels[holdout])
    return fit, development, test_ids


def build_model():
    return nn.Sequential(
        nn.Conv2d(1, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(48, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.Flatten(),
        nn.Linear(64 * 7 * 7, 96), nn.ReLU(), nn.Dropout(0.30), nn.Linear(96, len(DEVANAGARI_CHARACTERS)),
    )


def train(root: Path, target: Path, epochs: int):
    images, labels, counts = read_samples(root)
    fit, development, test_ids = split_samples(labels)
    test_images, test_labels = images[test_ids], labels[test_ids]
    print(f"Removed {counts['cross_split_duplicates']:,} glyphs repeated across the published splits.", flush=True)
    print(f"Prepared {len(fit):,} training, {len(development):,} validation, and {len(test_labels):,} test glyphs.", flush=True)
    dev_batches = batches(images[development], labels[development])
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = build_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0002)
    loss = nn.CrossEntropyLoss()
    best = None
    for epoch in range(1, epochs + 1):
        epoch_images = images[fit]
        change = rng.choice(len(epoch_images), size=len(epoch_images) // 3, replace=False)
        epoch_images[change] = augment(epoch_images[change], rng)
        model.train()
        for batch, classes in batches(epoch_images, labels[fit], shuffle=True):
            optimizer.zero_grad()
            loss(model(batch.float() / 255), classes).backward()
            optimizer.step()
        scheduler.step()
        correct, confidence = evaluate(model, dev_batches)
        cutoff = choose_cutoff(labels[development], correct, confidence)
        key = (cutoff is not None, int(correct.sum()), int((confidence >= cutoff).sum()) if cutoff is not None else 0)
        if best is None or key > best[0]:
            best = key, epoch, cutoff, copy.deepcopy(model.state_dict())
        print(f"Epoch {epoch}/{epochs} validation {correct.mean():.2%} | cutoff {cutoff}", flush=True)

    _, best_epoch, cutoff, state = best
    if cutoff is None:
        raise ValueError("The candidate did not reach the validation precision target for both letters and digits.")
    model.load_state_dict(state)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        candidate = Path(folder) / target.name
        export_model(model, candidate, cutoff, metadata={"characters": DEVANAGARI_CHARACTERS})
        runtime = CharacterRecognizer(candidate, DEVANAGARI_CHARACTERS)
        # Bound runtime memory for the large held-out split.
        outputs = [runtime.predict(batch) for batch in np.array_split(test_images, max(1, len(test_images) // 256))]
        predicted, confidence = (np.concatenate(items) for items in zip(*outputs, strict=True))
        expected = np.array(list(DEVANAGARI_CHARACTERS))[test_labels]
        digits = test_labels < len(DEVANAGARI_DIGITS)
        test = {name: metrics(expected[mask], predicted[mask], confidence[mask], cutoff)
                for name, mask in (("all", slice(None)), ("letters", ~digits), ("digits", digits))}
        per_class = {label: metrics(expected[expected == label], predicted[expected == label],
                                   confidence[expected == label], cutoff) for label in DEVANAGARI_CHARACTERS}
        del runtime
        candidate.replace(target)

    return {"dataset": str(root), "samples": counts, "label_count": len(DEVANAGARI_CHARACTERS),
            "fit": len(fit), "validation": len(development), "best_epoch": best_epoch, "cutoff": cutoff,
            "validation_correct": best[0][1], "validation_accepted": best[0][2], "test": test, "per_class": per_class}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_dataset = DEVANAGARI_ARCHIVE if DEVANAGARI_ARCHIVE.is_file() else DEVANAGARI_DATASET
    parser.add_argument("--dataset", type=Path, default=default_dataset)
    parser.add_argument("--output", type=Path, default=DEVANAGARI_MODEL)
    parser.add_argument("--epochs", type=int, default=28)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(4)
    report = train(args.dataset, args.output, args.epochs)
    path = args.output.with_name(f"{args.output.stem}-evaluation.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["test"], indent=2), flush=True)
    print(f"Saved {args.output} and {path}", flush=True)


if __name__ == "__main__":
    main()
