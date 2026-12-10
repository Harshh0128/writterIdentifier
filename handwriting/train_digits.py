"""Train an MNIST CNN, calibrate it on validation digits, and export ONNX."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .digits import DIGIT_DATASET, DIGIT_MODEL, DigitRecognizer, normalize_digit, segment_digits

SEED = 2036
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def build_model(classes: int = 10):
    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(), nn.Dropout(0.20), nn.Linear(64, classes))


def export_model(model, path, cutoff, *, metadata: dict[str, str] | None = None):
    model.eval()
    torch.onnx.export(nn.Sequential(model, nn.Softmax(dim=1)), torch.zeros(1, 1, 28, 28), path,
                      input_names=["images"], output_names=["probabilities"], opset_version=17, dynamo=False,
                      dynamic_axes={"images": {0: "batch"}, "probabilities": {0: "batch"}})
    graph = onnx.load(path)
    for key, value in {"digit_cutoff": str(cutoff), **(metadata or {})}.items():
        entry = graph.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.checker.check_model(graph)
    onnx.save(graph, path)


def batches(images, labels, *, shuffle=False):
    data = TensorDataset(torch.from_numpy(images[:, None]), torch.from_numpy(labels.astype(np.int64)))
    return DataLoader(data, batch_size=256, shuffle=shuffle, generator=torch.Generator().manual_seed(SEED))


def evaluate(model, data):
    correct, confidence = [], []
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        for images, labels in data:
            scores, prediction = model(images.to(device, dtype=torch.float32) / 255).softmax(dim=1).max(dim=1)
            correct.extend((prediction.cpu() == labels).numpy())
            confidence.extend(scores.cpu().numpy())
    return np.asarray(correct), np.asarray(confidence)


def validation_cutoff(correct, confidence):
    for threshold in np.linspace(0.70, 0.99, 30):
        accepted = confidence >= threshold
        if accepted.any() and correct[accepted].mean() >= 0.99:
            return round(float(threshold), 2)
    raise ValueError("The model did not reach 99% accuracy on accepted validation digits.")


def sequence_test(model, images, labels):
    results = {"samples": 200, "exact_matches": 0, "uncertain": 0}
    for start in range(0, 1000, 5):
        strip = np.full((42, 166), 255, dtype=np.uint8)
        for index, image in enumerate(images[start:start + 5]):
            left = 5 + 32 * index
            strip[7:35, left:left + 28] = 255 - image
        try:
            number = model.read(strip)
        except ValueError:
            number = "?"
        expected = "".join(map(str, labels[start:start + 5]))
        results["exact_matches"] += number == expected
        results["uncertain"] += "?" in number
    return results


def upload_test(model, images, labels):
    crops, indices = [], []
    for index, image in enumerate(images):
        try:
            digits = segment_digits(255 - image)
        except ValueError:
            continue
        if len(digits) == 1:
            crops.append(digits[0])
            indices.append(index)
    if not crops:
        raise ValueError("No test images passed upload segmentation.")
    prediction, scores = model.predict(np.stack(crops))
    accepted = scores >= model.cutoff
    return {"samples": len(labels), "segmented": len(crops), "accepted": int(accepted.sum()),
            "correct": int((accepted & (prediction == labels[indices])).sum())}


def train(dataset: Path, target: Path, epochs: int, *, device: str = "cpu"):
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    if digest != MNIST_SHA256:
        raise ValueError("The dataset checksum differs from the published Keras MNIST checksum.")
    with np.load(dataset, allow_pickle=False) as data:
        training = np.stack([normalize_digit(image) for image in data["x_train"]])
        train_labels = data["y_train"]
        original_test, test_labels = data["x_test"], data["y_test"]
    train_ids, validation_ids = train_test_split(np.arange(len(train_labels)), test_size=5000,
                                                random_state=SEED, stratify=train_labels)
    training_batches = batches(training[train_ids], train_labels[train_ids], shuffle=True)
    validation = batches(training[validation_ids], train_labels[validation_ids])
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss = nn.CrossEntropyLoss()
    best_accuracy, best_epoch, best_weights = -1.0, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for images, labels in training_batches:
            optimizer.zero_grad()
            loss(model(images.to(device, dtype=torch.float32) / 255), labels.to(device)).backward()
            optimizer.step()
        accuracy = float(evaluate(model, validation)[0].mean())
        print(f"Epoch {epoch}/{epochs} validation accuracy {accuracy:.2%}", flush=True)
        if accuracy > best_accuracy:
            best_accuracy, best_epoch, best_weights = accuracy, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
    validation_correct, validation_scores = evaluate(model, validation)
    cutoff = validation_cutoff(validation_correct, validation_scores)
    target.parent.mkdir(parents=True, exist_ok=True)
    test_images = np.stack([normalize_digit(image) for image in original_test])
    with TemporaryDirectory(dir=target.parent) as directory:
        path = Path(directory) / target.name
        export_model(model.cpu(), path, cutoff)
        exported = DigitRecognizer(path)
        predictions, scores = exported.predict(test_images)
        correct = predictions == test_labels
        accepted = scores >= cutoff
        if not accepted.any() or correct.mean() < 0.95:
            raise ValueError("The exported model did not pass the held-out accuracy gate.")
        metrics = {
            "dataset_sha256": digest, "training_samples": len(train_ids), "validation_samples": len(validation_ids),
            "test_samples": len(test_labels), "best_epoch": best_epoch, "validation_accuracy": best_accuracy,
            "validation_selected_cutoff": cutoff, "test_correct": int(correct.sum()), "test_accuracy": float(correct.mean()),
            "accepted_test_samples": int(accepted.sum()), "accepted_test_correct": int(correct[accepted].sum()),
            "test_accuracy_by_digit": {str(digit): float(correct[test_labels == digit].mean()) for digit in range(10)},
            "single_digit_uploads": upload_test(exported, original_test, test_labels),
            "five_digit_test_strips": sequence_test(exported, original_test, test_labels),
        }
        del exported
        path.replace(target)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DIGIT_DATASET)
    parser.add_argument("--output", type=Path, default=DIGIT_MODEL)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Connect to a GPU runtime or select CPU.")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    hardware = torch.cuda.get_device_name() if args.device == "cuda" else "CPU"
    print(f"Training handwritten digits on {hardware}.", flush=True)
    metrics = train(args.dataset, args.output, args.epochs, device=args.device)
    report = json.dumps(metrics, indent=2) + "\n"
    (args.dataset.parent / "evaluation.json").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
