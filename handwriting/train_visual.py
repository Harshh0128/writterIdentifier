"""Train and evaluate a handwriting decoder using frozen Indra visual features."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from .config import MODEL_DIR
from .language_detection import IndraRecognizer
from .marathi_ocr import DECODER_MODELS, greedy_read, ocr_alphabet
from .train_ocr import WordSample, encode, read_split, score, training_crop
from .visual_ocr import (
    ENCODER_NAME, VISUAL_CHANNELS, VISUAL_OUTPUT, VisualDecoder, VisualEncoder, decoder_path, read_visual, visual_input,
)


def build_encoder(path: Path) -> bytes:
    import onnx

    model = onnx.load(path)
    head, = (node for node in model.graph.node if "rec.head.weight" in node.input and node.op_type == "Conv")
    model.graph.node.append(onnx.helper.make_node("Identity", [head.input[0]], [VISUAL_OUTPUT]))
    model.graph.output.append(onnx.helper.make_tensor_value_info(
        VISUAL_OUTPUT, onnx.TensorProto.FLOAT, ["B", VISUAL_CHANNELS, "T"],
    ))
    onnx.checker.check_model(model)
    return model.SerializeToString()


def extract(encoder, rows, columns):
    samples = [None] * len(rows)
    for index, logits, channels in encoder.encode([sample.crop for sample in rows]):
        samples[index] = (logits[:, columns], channels)
    return samples


def development_split(rows):
    split = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=47)
    return next(split.split(rows, groups=[row.source for row in rows]))


def archive_samples(path, alphabet, height):
    from .characters import DEVANAGARI_CHARACTERS
    from .train_devanagari import read_samples, split_samples

    images, labels, _ = read_samples(path)
    training, _, _ = split_samples(labels)
    rows = []
    for class_id, text in enumerate(DEVANAGARI_CHARACTERS):
        if text in alphabet:
            for index in training[labels[training] == class_id][:16]:
                crop = training_crop(255 - images[index], height)
                if crop is not None:
                    rows.append(WordSample(crop, text, False, f"deva-c-set:{index}"))
    return rows


def split_scores(rows, predicted):
    scores = {}
    for name, keep in (("all", lambda row: True), ("words", lambda row: row.is_word),
                       ("other_crops", lambda row: not row.is_word)):
        subset = [(row.text, text) for row, text in zip(rows, predicted, strict=True) if keep(row)]
        if subset:
            labels, readings = zip(*subset, strict=True)
            cer, exact = score(labels, readings)
            scores[name] = {"samples": len(labels), "exact": exact, "cer": cer}
    return scores


def fit(samples, rows, alphabet, epochs, training, development, initial=None, *, device="cpu"):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.nn.utils.rnn import pad_sequence

    torch.set_num_threads(3)
    torch.manual_seed(47)
    rng = np.random.default_rng(47)
    words = frozenset(rows[i].text for i in training if rows[i].is_word)
    inputs = [torch.from_numpy(visual_input(logits, channels)) for logits, channels in samples]
    base_scores = [torch.from_numpy(logits) for logits, _ in samples]
    input_lengths = [len(item) for item in inputs]
    mapping = {char: index for index, char in enumerate(alphabet)}
    labels = [torch.tensor([mapping[char] for char in row.text], dtype=torch.long) for row in rows]
    dev_labels = [rows[i].text for i in development]

    layers = nn.ModuleList([
        nn.Conv1d(inputs[0].shape[1], 112, 3, padding=1),
        nn.Conv1d(112, 112, 3, padding=1),
        nn.Conv1d(112, len(alphabet), 1),
    ])
    nn.init.zeros_(layers[-1].weight)
    nn.init.zeros_(layers[-1].bias)
    if initial is not None:
        with torch.no_grad():
            for layer, (weight, bias) in zip(layers, initial.layers, strict=True):
                layer.weight.copy_(torch.from_numpy(weight.transpose(2, 1, 0)))
                layer.bias.copy_(torch.from_numpy(bias))
    layers.to(device)
    optimizer = torch.optim.AdamW(layers.parameters(), lr=0.0005 if initial else 0.002, weight_decay=0.03)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00025)

    def predictions(indices, training_mode=False):
        batch = pad_sequence([inputs[i] for i in indices], batch_first=True).transpose(1, 2).to(device)
        lengths = torch.tensor([input_lengths[i] for i in indices], device=device)
        mask = (torch.arange(batch.shape[-1], device=device)[None, :] < lengths[:, None])[:, None, :]
        for layer in layers[:-1]:
            batch = F.dropout(layer(batch).relu(), p=0.17, training=training_mode) * mask
        baseline = pad_sequence([base_scores[i] for i in indices], batch_first=True).to(device)
        return layers[-1](batch).transpose(1, 2) + baseline * 0.5

    def snapshot():
        saved = tuple((layer.weight.detach().cpu().numpy().transpose(2, 1, 0).copy(),
                       layer.bias.detach().cpu().numpy().copy()) for layer in layers)
        return VisualDecoder(alphabet, saved, words)

    def development_score():
        results = []
        with torch.no_grad():
            for offset in range(0, len(development), 48):
                batch = development[offset:offset + 48]
                for index, scores in zip(batch, predictions(batch).cpu().numpy(), strict=True):
                    results.append(greedy_read(scores[:input_lengths[index]], alphabet)[0])
        return score(dev_labels, results)

    best = snapshot()
    best_error, best_exact = development_score()
    print(f"Train {len(training):,} crops, develop on {len(development):,} separate crops. Initial CER {best_error:.2%}.", flush=True)
    for epoch in range(epochs):
        sampled = rng.permutation(training)
        for offset in range(0, len(sampled), 32):
            batch = sampled[offset:offset + 32]
            logits = predictions(batch, training_mode=True)
            targets = [labels[i] for i in batch]
            loss = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1), torch.cat(targets).to(device),
                              [input_lengths[i] for i in batch], [len(target) for target in targets], zero_infinity=True)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(layers.parameters(), 5.0)
            optimizer.step()
        scheduler.step()
        error, exact = development_score()
        if (error, -exact) < (best_error, -best_exact):
            best, best_error, best_exact = snapshot(), error, exact
        if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            print(f"Epoch {epoch + 1:2d} | development CER {error:.2%} | best {best_error:.2%}", flush=True)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=DECODER_MODELS)
    parser.add_argument("train", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--reuse-weights", action="store_true", help="Calibrate decoding using an existing visual decoder.")
    parser.add_argument("--devanagari-archive", type=Path, help="Supplement Marathi training with isolated DEVA-C-SET glyphs.")
    parser.add_argument("--fine-tune", action="store_true", help="Start from the installed visual decoder.")
    args = parser.parse_args()
    if args.epochs < 1 or args.train.resolve() == args.validation.resolve():
        parser.error("Provide distinct training and validation files and at least one epoch.")
    if (args.devanagari_archive and args.language != "Marathi"
            or args.reuse_weights and (args.fine_tune or args.devanagari_archive)):
        parser.error("Archive samples support Marathi training. Reuse-weights only recalibrates decoding.")
    hardware = "CPU"
    if args.device == "cuda" and not args.reuse_weights:
        import torch

        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Connect to a GPU runtime or select CPU.")
        hardware = torch.cuda.get_device_name()

    recognizer = IndraRecognizer(use_visual_decoders=False)
    engine = recognizer.engine
    alphabet = ocr_alphabet(engine.groups["world"][1], args.language)
    normalize_photos = args.language != "Marathi"
    validation, hashes = read_split(args.validation, alphabet, engine.height, normalize_photos=normalize_photos)
    training, _ = read_split(args.train, alphabet, engine.height, hashes, normalize_photos=normalize_photos)
    if len(training) < 10 or not validation:
        parser.error("The two splits must contain readable labeled crops.")
    if {row.source for row in training}.intersection(row.source for row in validation):
        parser.error("Training and validation contain crops from the same source page.")

    graph = build_encoder(MODEL_DIR / "rec_world.onnx")
    encoder = VisualEncoder(graph)
    token_ids = {char: index for index, char in enumerate(recognizer.world_alphabet)}
    columns = np.array([token_ids[char] for char in alphabet])
    fit_indices, development = development_split(training)
    path = decoder_path(args.output_dir, args.language)
    incumbent_path = decoder_path(MODEL_DIR, args.language)
    incumbent = VisualDecoder.load(incumbent_path) if incumbent_path.is_file() else None
    if args.fine_tune and (incumbent is None or incumbent.alphabet != alphabet):
        parser.error("Fine-tuning requires the installed decoder with a matching alphabet.")
    auxiliary_count = 0
    if args.reuse_weights:
        decoder = VisualDecoder.load(path)
        if decoder.alphabet != alphabet:
            parser.error("The existing visual decoder uses a different alphabet.")
        dev_rows = [training[i] for i in development]
        dev_samples = extract(encoder, dev_rows, columns)
    else:
        if args.devanagari_archive:
            auxiliary = archive_samples(args.devanagari_archive, alphabet, engine.height)
            auxiliary_count = len(auxiliary)
            fit_indices = np.r_[fit_indices, np.arange(len(training), len(training) + auxiliary_count)]
            training.extend(auxiliary)
            print(f"Added {auxiliary_count:,} deduplicated archive glyphs from the training split.", flush=True)
        print(f"Extracting visual features for {args.language}.", flush=True)
        samples = extract(encoder, training, columns)
        print(f"Training the {args.language} OCR decoder on {hardware}.", flush=True)
        decoder = fit(samples, training, alphabet, args.epochs, fit_indices, development,
                      initial=incumbent if args.fine_tune else None, device=args.device)
        dev_rows = [training[i] for i in development]
        dev_samples = [samples[i] for i in development]

    lm = engine.lms.get(id(engine.groups["world"][0]), (None,))[0]
    if lm:
        dev_labels = [row.text for row in dev_rows]
        dev_scores = [decoder.correct(logits, channels) for logits, channels in dev_samples]
        best = (float("inf"), 0)
        for alpha in (None, 0.0, 0.15, 0.35, 0.60):
            prediction = [read_visual(scores, alphabet, columns, recognizer.world_alphabet, lm, alpha)[0]
                          for scores in dev_scores]
            error, exact = score(dev_labels, prediction)
            if (error, -exact) < best:
                best = error, -exact
                decoder = replace(decoder, beam_alpha=alpha)
        print(f"Selected decoding weight {decoder.beam_alpha} on the internal development split.", flush=True)
    labels = [row.text for row in validation]
    holdout = extract(encoder, validation, columns)

    def read_holdout(model):
        return [read_visual(model.correct(logits, features), alphabet, columns, recognizer.world_alphabet,
                            lm, model.beam_alpha)[0] for logits, features in holdout]

    adapted = read_holdout(decoder)
    new_error, new_exact = score(labels, adapted)
    report = {"language": args.language, "training_crops": len(fit_indices) - auxiliary_count,
              "archive_glyphs": auxiliary_count, "development_crops": len(development),
              "test": split_scores(validation, adapted)}
    if incumbent and incumbent.alphabet == alphabet:
        report["installed_model_test"] = split_scores(validation, read_holdout(incumbent))
        baseline = report["installed_model_test"]["all"]
        print(f"Held-out installed visual decoder | CER {baseline['cer']:.2%} | "
              f"exact {baseline['exact']}/{baseline['samples']}", flush=True)

    previous = recognizer.decoders.get(args.language)
    if previous:
        old_logits, _ = encode(engine, validation, previous.alphabet)
        readings = [greedy_read(previous.correct(logits), previous.alphabet)[0] for logits in old_logits]
        old_error, old_exact = score(labels, readings)
        print(f"Held-out previous decoder | CER {old_error:.2%} | exact {old_exact}/{len(labels)}", flush=True)
    print(f"Held-out visual decoder | CER {new_error:.2%} | exact {new_exact}/{len(labels)}", flush=True)
    if previous and (new_error, -new_exact) >= (old_error, -old_exact):
        print("Kept the previous decoder because it scored at least as well.", flush=True)
        return
    if args.output_dir.resolve() == MODEL_DIR.resolve() and "installed_model_test" in report:
        if (new_error, -new_exact) >= (baseline["cer"], -baseline["exact"]):
            print("Kept the installed visual decoder because it scored at least as well.", flush=True)
            return

    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        staging = Path(temp)
        variables = {"alphabet": decoder.alphabet, "words": sorted(decoder.words)}
        if decoder.beam_alpha is not None:
            variables["beam_alpha"] = decoder.beam_alpha
        for index, (weight, bias) in enumerate(decoder.layers):
            variables[f"weight_{index}"], variables[f"bias_{index}"] = weight, bias
        np.savez_compressed(staging / path.name, **variables)
        if not (folder / ENCODER_NAME).is_file():
            (staging / ENCODER_NAME).write_bytes(graph)
            (staging / ENCODER_NAME).replace(folder / ENCODER_NAME)
        (staging / path.name).replace(path)
        report_path = path.with_name(f"{path.stem}-evaluation.json")
        staged_report = staging / report_path.name
        staged_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged_report.replace(report_path)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
