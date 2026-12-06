"""Calibrate on held-out pages and measure the untouched test split."""

import argparse
from collections import Counter
import json
from dataclasses import asdict, dataclass, replace
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .config import MAX_UPLOAD_BYTES, MIN_WRITER_SIMILARITY, MODEL_VERSION, MatchSettings, load_match_settings
from .language_detection import LANGUAGES, IndraRecognizer
from .pipeline import Analysis, analyze
from .preprocessing import decode_upload
from .writer_matching import Candidate, Reference, choose_writer, rank_writers, style_distances, style_quantiles

SPLITS = ("train", "reference", "calibration", "test")


@dataclass(frozen=True)
class Label:
    id: str
    source_id: str
    writer: str
    split: str
    path: Path
    languages: frozenset[str]
    readable: bool
    page_number: int | None = None
    dataset: str = ""


@dataclass(frozen=True)
class Example:
    label: Label
    analysis: Analysis
    ranking: list[Candidate]


def load_labels(manifest: Path) -> list[Label]:
    rows = json.loads(manifest.read_text(encoding="utf-8"))["pages"]
    labels = []
    seen_ids = set()
    sources: dict[str, tuple[str, str]] = {}
    datasets_by_writer: dict[str, str] = {}
    for row in rows:
        page_id, source, writer, split = (row[key] for key in ("id", "source_id", "writer", "split"))
        if not all(isinstance(value, str) and value.strip() for value in (page_id, source, writer)):
            raise ValueError("Every page needs a nonempty ID, source ID, and writer alias.")
        if split not in SPLITS or page_id in seen_ids:
            raise ValueError(f"Invalid split or duplicate page ID for {page_id!r}.")
        if sources.setdefault(source, (split, writer)) != (split, writer):
            raise ValueError(f"Variations of {source!r} must stay with one writer in one split.")
        seen_ids.add(page_id)
        regions = row.get("regions", [])
        annotated = set()
        for region in regions:
            x0, y0, x1, y1 = region["box"]
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError(f"Invalid normalized region box for {page_id!r}.")
            annotated.add(region["language"])
        languages = frozenset(row.get("languages", annotated))
        if not languages.issubset(LANGUAGES) or annotated and annotated != languages:
            raise ValueError(f"Invalid or inconsistent language labels for {page_id!r}.")
        readable = row.get("readable", True)
        if not isinstance(readable, bool):
            raise ValueError(f"Readable must be true or false for {page_id!r}.")
        page_number = row.get("page")
        if page_number is not None and (type(page_number) is not int or page_number < 1):
            raise ValueError(f"Page number must be a positive integer for {page_id!r}.")
        dataset = row.get("dataset", "")
        if not isinstance(dataset, str) or datasets_by_writer.setdefault(writer, dataset) != dataset:
            raise ValueError(f"Use one dataset name per writer ID at {page_id!r}.")
        labels.append(Label(page_id, source, writer, split, manifest.parent / row["path"],
                            languages, readable, page_number, dataset))

    training = {label.writer for label in labels if label.split == "train"}
    if training.intersection(label.writer for label in labels if label.split != "train"):
        raise ValueError("Writers used to fit the style model must stay out of the reference and evaluation splits.")

    enrolled = {label.writer for label in labels if label.split == "reference"}
    if not enrolled:
        raise ValueError("Add at least one reference writer to the manifest.")
    unknown_by_split = []
    for split in ("calibration", "test"):
        writers = {label.writer for label in labels if label.split == split and label.readable}
        if not writers.intersection(enrolled) or not writers.difference(enrolled):
            raise ValueError(f"The {split} split needs readable pages from known and unknown writers.")
        unknown_by_split.append(writers - enrolled)
    if unknown_by_split[0] & unknown_by_split[1]:
        raise ValueError("Use different unknown writers for calibration and final testing.")
    return labels


def analyze_split(labels, split, recognizer, seen, references, settings):
    examples = []
    for label in labels:
        if label.split != split:
            continue
        with label.path.open("rb") as handle:
            upload = decode_upload(label.path.name, handle.read(MAX_UPLOAD_BYTES + 1), label.page_number)
        if seen.setdefault(upload.file_hash, label.source_id) != label.source_id:
            raise ValueError(f"The same page reappears under a different source ID at {label.id!r}.")
        result = analyze(upload, recognizer)
        if split in {"train", "reference"}:
            if result.retry or sum(map(len, result.style.values())) < 3:
                if split == "reference":
                    raise ValueError(f"Reference {label.id!r} needs enough clear handwriting to enroll.")
                continue
            references.append(Reference(label.writer, label.writer, result.style))
        else:
            ranking = [] if result.retry else rank_writers(result.style, references, settings)
            examples.append(Example(label, result, ranking))
    return examples


def fit_style_model(pages: list[Reference], datasets: dict[str, str]) -> tuple[float, ...]:
    styles = [(page.writer_id, np.asarray(page.style["Latin"])) for page in pages
              if len(page.style.get("Latin", [])) >= 3]
    features = [(writer, regions, style_quantiles(regions)) for writer, regions in styles]
    pairs, labels, sources = [], [], []
    for (first, query, quantiles), (second, reference, ref_quantiles) in combinations(features, 2):
        source = datasets[first]
        if source == datasets[second]:
            pairs.append(style_distances(query, reference, quantiles, ref_quantiles))
            labels.append(first == second)
            sources.append(source)
    if not any(labels) or all(labels):
        raise ValueError("Style training needs separate Latin-script pages per writer and different writers in a dataset.")
    values, same = np.asarray(pairs), np.asarray(labels, dtype=float)
    scales = np.maximum(values.std(axis=0), 0.025)
    values /= scales
    # Balance positive and negative pairs within each dataset so scanner and
    # prompt differences between corpora do not become writer evidence.
    groups = [(source, same_writer) for source, same_writer in zip(sources, labels, strict=True)]
    counts = Counter(groups)
    weights = np.array([1 / (len(counts) * counts[group]) for group in groups])
    penalty = 0.003

    def objective(parameters):
        coefficients, bias = parameters[:-1], parameters[-1]
        predictions = values @ coefficients + bias
        loss = weights @ (np.logaddexp(0, predictions) - same * predictions)
        residuals = weights * (expit(predictions) - same)
        return loss + penalty * (coefficients @ coefficients) / 2, np.r_[
            values.T @ residuals + penalty * coefficients, residuals.sum(),
        ]

    # Increased visual distance may never raise the fitted similarity.
    fit = minimize(objective, np.zeros(values.shape[1] + 1), jac=True, method="L-BFGS-B",
                   bounds=[(None, 0)] * values.shape[1] + [(-100, 100)])
    if not fit.success:
        raise ValueError(f"Writer style fitting did not converge: {fit.message}")
    return tuple(np.r_[fit.x[:-1] / scales, fit.x[-1]].round(6).tolist())


def outcomes(examples, enrolled, settings):
    for example in examples:
        prediction = choose_writer(example.ranking, settings)
        predicted = prediction.writer_id if prediction else None
        yield example, example.label.writer in enrolled, predicted


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def calibrate(examples, enrolled, initial: MatchSettings, target: float) -> MatchSettings:
    best = None
    for score, margin in product(range(round(MIN_WRITER_SIMILARITY * 100), 101), range(2, 31, 2)):
        settings = replace(initial, min_score=score / 100, min_margin=margin / 100)
        correct = wrong = false_accepts = unknown = 0
        for example, known, predicted in outcomes(examples, enrolled, settings):
            if not example.label.readable:
                continue
            if known:
                correct += predicted == example.label.writer
                wrong += predicted is not None and predicted != example.label.writer
            else:
                unknown += 1
                false_accepts += predicted is not None
        if not unknown or false_accepts / unknown > target:
            continue
        # Prefer known matches, then fewer errors, then the stricter cutoff.
        key = (correct, -wrong, -false_accepts, score, margin)
        if best is None or key > best[0]:
            best = (key, settings)
    if best is None:
        raise ValueError("No threshold met the requested unknown-writer false-match target.")
    return best[1]


def report(examples, enrolled, settings):
    language_counts = {language: [0, 0, 0] for language in LANGUAGES}
    known = unknown = correct = wrong_known = known_no_match = false_accepts = retakes = 0
    failures = []
    for example, is_known, predicted in outcomes(examples, enrolled, settings):
        label, result = example.label, example.analysis
        actual_languages, detected = label.languages, set(result.languages.languages)
        for language, counts in language_counts.items():
            counts[0] += language in actual_languages and language in detected
            counts[1] += language in detected
            counts[2] += language in actual_languages
        issues = []
        if detected != actual_languages:
            issues.append("language_detection")
        if label.readable and result.retry:
            retakes += 1
            issues.append("retake_on_readable")
        if label.readable and is_known:
            known += 1
            if predicted == label.writer:
                correct += 1
            elif predicted is None:
                known_no_match += 1
                issues.append("known_writer_no_match")
            else:
                wrong_known += 1
                issues.append("wrong_known_writer")
        if label.readable and not is_known:
            unknown += 1
            if predicted is not None:
                false_accepts += 1
                issues.append("unknown_writer_false_match")
        if issues:
            failures.append({
                "page": label.id,
                "issues": issues,
                "expected_languages": sorted(actual_languages),
                "detected_languages": sorted(detected),
                "expected_writer": label.writer if is_known else None,
                "detected_writer": predicted,
                "retry": result.retry,
            })
    return {
        "pages": len(examples),
        "unique_sources": len({example.label.source_id for example in examples}),
        "unique_writers": len({example.label.writer for example in examples}),
        "readable_pages_given_retake": retakes,
        "languages": {
            language: {
                "precision": ratio(tp, predicted), "recall": ratio(tp, actual),
                "true_positive": tp, "predicted_pages": predicted, "labeled_pages": actual,
            }
            for language, (tp, predicted, actual) in language_counts.items()
        },
        "readable_known_writer_pages": known,
        "correct_known_writer_matches": correct,
        "known_writer_match_accuracy": ratio(correct, known),
        "readable_known_writer_pages_no_match": known_no_match,
        "wrong_known_writer_matches": wrong_known,
        "readable_unknown_writer_pages": unknown,
        "unknown_writer_pages_falsely_matched": false_accepts,
        "unknown_writer_false_match_rate": ratio(false_accepts, unknown),
        "failure_pages": len(failures),
        "representative_failures": failures[:12],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, help="Write the report as JSON.")
    parser.add_argument("--write-settings", type=Path, help="Save calibrated thresholds separately.")
    parser.add_argument("--unknown-target", type=float, default=0.05)
    args = parser.parse_args()
    if not 0 <= args.unknown_target <= 1:
        parser.error("--unknown-target must be between 0 and 1.")
    try:
        labels = load_labels(args.manifest)
        settings = load_match_settings()
        recognizer = IndraRecognizer()
        seen, references = {}, []
        style_training = {label.writer: label.dataset for label in labels if label.split == "train"}
        if style_training:
            fitted = []
            analyze_split(labels, "train", recognizer, seen, fitted, settings)
            settings = replace(settings, style_model=fit_style_model(fitted, style_training))
        analyze_split(labels, "reference", recognizer, seen, references, settings)
        enrolled = {reference.writer_id for reference in references}
        calibration = analyze_split(labels, "calibration", recognizer, seen, references, settings)
        settings = calibrate(calibration, enrolled, settings, args.unknown_target)
        test = analyze_split(labels, "test", recognizer, seen, references, settings)
        results = {
            "model_version": MODEL_VERSION,
            "match_settings": asdict(settings),
            "unknown_target": args.unknown_target,
            "reference_pages": len(references),
            "enrolled_writers": len(enrolled),
            "style_training_writers": len(style_training),
            "calibration": report(calibration, enrolled, settings),
            "test": report(test, enrolled, settings),
        }
        text = json.dumps(results, indent=2, ensure_ascii=True) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text, end="")
        if args.write_settings:
            args.write_settings.write_text(json.dumps(asdict(settings), indent=2) + "\n", encoding="utf-8")
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
