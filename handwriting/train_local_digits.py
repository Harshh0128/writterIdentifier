"""Fine-tune the MNIST digit model using verified crops grouped by source page."""

import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import onnx
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import nn

from .config import DATASET_DIR
from .digits import DIGIT_DATASET, DIGIT_MODEL, LOCAL_DIGIT_MODEL, DigitRecognizer, normalize_digit, segment_digits
from .train_digits import MNIST_SHA256, SEED, batches, build_model, evaluate, export_model

LOCAL_DATASET = DATASET_DIR / "local-digits"
SPLITS = ("train", "validation", "test")
PDF_CORRECTION_CUTOFF = 0.95
MNIST_REGRESSION_LIMIT = 0.005


def load_samples(manifest: Path):
    dataset = manifest.parent.resolve()
    entries = json.loads(manifest.read_text(encoding="utf-8"))["samples"]
    images, labels = defaultdict(list), defaultdict(list)
    sources, unique = {}, set()
    for row in entries:
        label, split, page = row["label"], row["split"], row["page"]
        if type(label) is not int or not 0 <= label <= 9 or split not in SPLITS or type(page) is not int or page < 1:
            raise ValueError("Each sample needs a digit label, positive PDF page, and valid split.")
        source = (row.get("document", "original"), page)
        if sources.setdefault(source, split) != split:
            raise ValueError(f"Crops from the same PDF page must stay together: {source}.")
        path = (dataset / row["path"]).resolve()
        if not path.is_relative_to(dataset):
            raise ValueError("Crop paths must stay inside the dataset folder.")
        with Image.open(path) as image:
            gray = np.asarray(image.convert("L"))
        digest = hashlib.sha256(gray.tobytes()).hexdigest()
        if digest in unique:
            raise ValueError(f"Duplicate crop in the dataset: {row['path']}.")
        unique.add(digest)
        glyphs = segment_digits(gray, ignore_small_marks=True)
        if len(glyphs) != 1:
            raise ValueError(f"Expected one separated digit in {row['path']}.")
        images[split].append(glyphs[0])
        labels[split].append(label)
    if any(not labels[split] for split in SPLITS) or len(set(labels["train"])) < 2:
        raise ValueError("Provide all three splits and at least two different digits for training.")
    return {split: (np.stack(images[split]), np.array(labels[split])) for split in SPLITS}


def restore_weights(path):
    model = build_model()
    initializers = {item.name: item for item in onnx.load(path).graph.initializer}
    weights = {}
    for name, parameter in model.state_dict().items():
        item = initializers.get(f"0.{name}")
        if item is None or tuple(item.dims) != tuple(parameter.shape):
            raise ValueError("The baseline ONNX file does not use the expected digit CNN architecture.")
        weights[name] = torch.from_numpy(onnx.numpy_helper.to_array(item).copy())
    model.load_state_dict(weights)
    return model


def augment(crops, rng):
    transformed = []
    for crop in crops:
        affine = cv2.getRotationMatrix2D((13.5, 13.5), rng.uniform(-10, 10), rng.uniform(0.88, 1.08))
        affine[:, 2] += rng.uniform(-1.5, 1.5, size=2)
        transformed.append(cv2.warpAffine(crop, affine, (28, 28)))
    return np.stack(transformed)


def score(correct, confidence):
    confident = confidence >= PDF_CORRECTION_CUTOFF
    return {"samples": len(correct), "correct": int(correct.sum()), "accuracy": float(correct.mean()),
            "high_confidence_correct": int((confident & correct).sum()),
            "high_confidence_errors": int((confident & ~correct).sum())}


def compare(runtime, data):
    images, labels = data
    predicted, scores = runtime.predict(images)
    return score(predicted == labels, scores)


def fine_tune(manifest: Path, baseline: Path, mnist: Path, target: Path, epochs: int, learning_rate: float = 0.00030):
    if baseline.resolve() == target.resolve() or target.resolve() == DIGIT_MODEL.resolve():
        raise ValueError("Use a separate output path for the candidate model.")
    local = load_samples(manifest)
    if hashlib.sha256(mnist.read_bytes()).hexdigest() != MNIST_SHA256:
        raise ValueError("The MNIST dataset checksum differs from the published Keras checksum.")
    with np.load(mnist, allow_pickle=False) as dataset:
        original_train, original_labels = dataset["x_train"], dataset["y_train"]
    indices, validation_ids = train_test_split(np.arange(len(original_labels)), test_size=5000,
                                                random_state=SEED, stratify=original_labels)
    rng = np.random.default_rng(SEED)
    replay_ids = rng.choice(indices, 8192, replace=False)
    replay = np.stack([normalize_digit(image) for image in original_train[replay_ids]])
    mnist_validation = np.stack([normalize_digit(image) for image in original_train[validation_ids]])
    validation_labels = original_labels[validation_ids]
    validation = batches(mnist_validation, validation_labels)
    baseline_runtime = DigitRecognizer(baseline)
    old_validation = compare(baseline_runtime, local["validation"])
    old_mnist_validation = compare(baseline_runtime, (mnist_validation, validation_labels))

    model = restore_weights(baseline)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss = nn.CrossEntropyLoss()
    x_local, y_local = local["train"]
    counts = np.bincount(y_local, minlength=10)
    weights = counts[y_local].astype(float) ** -0.25
    weights /= weights.sum()
    best_key = None
    best_epoch, best_state = 0, None
    local_validation = batches(*local["validation"])
    for epoch in range(1, epochs + 1):
        model.train()
        picked = rng.choice(len(x_local), len(x_local) * 12, p=weights)
        public = rng.choice(len(replay), 4096, replace=False)
        inputs = np.concatenate((replay[public], x_local, augment(x_local[picked], rng)))
        labels = np.concatenate((original_labels[replay_ids[public]], y_local, y_local[picked]))
        for images, classes in batches(inputs, labels, shuffle=True):
            optimizer.zero_grad()
            loss(model(images.float() / 255.0), classes).backward()
            optimizer.step()
        local_result = score(*evaluate(model, local_validation))
        mnist_result = score(*evaluate(model, validation))
        key = (mnist_result["accuracy"] >= old_mnist_validation["accuracy"] - MNIST_REGRESSION_LIMIT,
               local_result["correct"], -local_result["high_confidence_errors"],
               local_result["high_confidence_correct"], mnist_result["accuracy"])
        print(f"Epoch {epoch}/{epochs} local validation {local_result['correct']}/{local_result['samples']} "
              f"and MNIST validation {mnist_result['accuracy']:.2%}", flush=True)
        if best_key is None or key > best_key:
            best_key, best_epoch, best_state = key, epoch, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    with np.load(mnist, allow_pickle=False) as dataset:
        mnist_test = np.stack([normalize_digit(image) for image in dataset["x_test"]]), dataset["y_test"]
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / target.name
        export_model(model, staged, baseline_runtime.cutoff)
        candidate = DigitRecognizer(staged)
        test_images, test_labels = local["test"]
        binary = test_labels <= 1
        splits = {"local_validation": local["validation"], "local_test": local["test"], "mnist_test": mnist_test}
        if binary.any():
            splits["local_binary_test"] = test_images[binary], test_labels[binary]
        metrics = {split: {"baseline": compare(baseline_runtime, data), "fine_tuned": compare(candidate, data)}
                   for split, data in splits.items()}
        del candidate
        staged.replace(target)
    return {
        "baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(),
        "candidate_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "local_split_counts": {split: len(labels) for split, (_, labels) in local.items()},
        "local_counts_by_digit": {split: dict(sorted(Counter(map(int, labels)).items()))
                                 for split, (_, labels) in local.items()},
        "epochs": epochs,
        "learning_rate": learning_rate,
        "best_epoch": best_epoch, "baseline_validation": old_validation,
        "high_confidence_cutoff": PDF_CORRECTION_CUTOFF, "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=LOCAL_DATASET / "manifest.json")
    parser.add_argument("--baseline", type=Path, default=DIGIT_MODEL)
    parser.add_argument("--mnist", type=Path, default=DIGIT_DATASET)
    parser.add_argument("--output", type=Path, default=LOCAL_DIGIT_MODEL)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.00030)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not 0 < args.learning_rate < float("inf"):
        parser.error("--learning-rate must be positive and finite")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    report = fine_tune(args.manifest, args.baseline, args.mnist, args.output, args.epochs, args.learning_rate)
    text = json.dumps(report, indent=2) + "\n"
    args.manifest.with_name("evaluation.json").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
