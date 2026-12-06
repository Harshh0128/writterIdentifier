"""Train and calibrate a script classifier on the local handwritten word datasets."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from .config import DATASET_DIR, MODEL_DIR
from .language_detection import IndraRecognizer
from .marathi_ocr import DECODER_SCRIPTS, ocr_alphabet
from .train_ocr import read_split
from .train_visual import build_encoder
from .visual_ocr import ENCODER_NAME, SCRIPT_MODEL_NAME, VisualEncoder, script_embedding


def dataset(folder, recognizer, encoder):
    blocks = {"training": [], "validation": []}
    for language, script in DECODER_SCRIPTS.items():
        print(f"Extracting script features for {language}.", flush=True)
        alphabet = ocr_alphabet(recognizer.engine.groups["world"][1], language)
        options = {"normalize_photos": language != "Marathi"}
        valid_name = "Marathi.parquet" if language == "Marathi" else f"{language}-validation.parquet"
        language_folder = folder / language.lower()
        split_folder = language_folder if language_folder.is_dir() else folder
        validation, hashes = read_split(split_folder / valid_name, alphabet, recognizer.engine.height, **options)
        training, _ = read_split(split_folder / f"{language}-train.parquet", alphabet, recognizer.engine.height,
                                 hashes, **options)
        if {row.source for row in training}.intersection(row.source for row in validation):
            raise ValueError(f"Training and validation share {language} source pages.")
        for split, samples in (("training", training), ("validation", validation)):
            for index, _, channels in encoder.encode([sample.crop for sample in samples]):
                blocks[split].append((script_embedding(channels), script, samples[index].source))
    return blocks


def metrics(model, transform, samples):
    vectors, labels, _ = zip(*samples, strict=True)
    probability = model.predict_proba(transform.transform(vectors))
    correct = model.classes_[probability.argmax(axis=1)] == np.array(labels)
    return correct, probability.max(axis=1)


def archive_features(folder, encoder, height):
    from sklearn.model_selection import train_test_split

    from .characters import CHARACTERS, DEVANAGARI_CHARACTERS
    from .train_characters import read_samples as read_english
    from .train_devanagari import read_samples as read_marathi, split_samples
    from .train_digits import SEED
    from .train_ocr import training_crop

    images, labels, _ = read_english(folder / "english-characters" / "english.csv")
    latin, _ = train_test_split(np.arange(len(labels)), test_size=0.30, stratify=labels, random_state=SEED)
    marathi_images, marathi_labels, _ = read_marathi(folder / "marathi" / "archive.zip")
    devanagari, _, _ = split_samples(marathi_labels)
    features = []
    for script, available, indices, targets, alphabet in (
        ("Latin", images, latin, labels, CHARACTERS),
        ("Devanagari", marathi_images, devanagari, marathi_labels, DEVANAGARI_CHARACTERS),
    ):
        # Numerals can have similar shapes across scripts. Use letters for script supervision.
        selected = [i for label, char in enumerate(alphabet) if char.isalpha()
                    for i in indices[targets[indices] == label][:12]]
        crops = [training_crop(255 - available[i], height) for i in selected]
        vectors = [script_embedding(channels) for _, _, channels in encoder.encode([crop for crop in crops if crop is not None])]
        features.extend((vector, script) for vector in vectors)
        print(f"Added {len(vectors):,} {script} letter crops from the archive training split.", flush=True)
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--archive-glyphs", action="store_true", help="Include the English and Marathi letter archives.")
    args = parser.parse_args()

    graph = build_encoder(MODEL_DIR / "rec_world.onnx")
    recognizer = IndraRecognizer()
    encoder = VisualEncoder(graph)
    blocks = dataset(args.source_dir, recognizer, encoder)
    samples = blocks["training"]
    groups = [source for _, _, source in samples]
    split = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=47)
    train, development = next(split.split(samples, groups=groups))
    features = [(samples[i][0], samples[i][1]) for i in train]
    archive = archive_features(args.source_dir, encoder, recognizer.engine.height) if args.archive_glyphs else []
    vectors, labels = zip(*features, *archive, strict=True)
    scaler = StandardScaler().fit(vectors)
    classifier = LogisticRegression(C=0.02, class_weight="balanced", max_iter=200).fit(scaler.transform(vectors), labels)

    correct, confidence = metrics(classifier, scaler, [samples[i] for i in development])
    threshold = None
    for candidate in np.linspace(0.90, 0.99, 10):
        accepted = confidence >= candidate
        if accepted.mean() >= 0.10 and correct[accepted].mean() >= 0.99:
            threshold = float(candidate)
            break
    if threshold is None:
        raise ValueError("No script threshold reached 99% precision on the development crops.")

    correct, confidence = metrics(classifier, scaler, blocks["validation"])
    accepted = confidence >= threshold
    print(f"Held-out script accuracy {correct.mean():.2%} on {len(correct):,} crops. "
          f"At {threshold:.2f}, {int(accepted.sum()):,} accepted with "
          f"{correct[accepted].mean():.2%} accuracy.", flush=True)

    weights = (classifier.coef_ / scaler.scale_).T
    bias = classifier.intercept_ - scaler.mean_ @ weights
    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        staging = Path(temp)
        np.savez_compressed(staging / SCRIPT_MODEL_NAME, scripts=classifier.classes_, weights=weights,
                            bias=bias, threshold=threshold)
        if not (folder / ENCODER_NAME).is_file():
            (staging / ENCODER_NAME).write_bytes(graph)
            (staging / ENCODER_NAME).replace(folder / ENCODER_NAME)
        (staging / SCRIPT_MODEL_NAME).replace(folder / SCRIPT_MODEL_NAME)
    if args.archive_glyphs:
        report = {"word_training_crops": len(features), "archive_training_letters": len(archive),
                  "test_crops": len(correct), "test_correct": int(correct.sum()), "threshold": threshold,
                  "test_accepted": int(accepted.sum()), "test_accepted_correct": int(correct[accepted].sum())}
        (folder / "visual-scripts-evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {folder / SCRIPT_MODEL_NAME}", flush=True)


if __name__ == "__main__":
    main()
