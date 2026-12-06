"""Convert a public IIIT Hyderabad IHWWR-1.0 training ZIP to local OCR splits."""

import argparse
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import unicodedata
from zipfile import ZipFile

from .config import DATASET_DIR
from .language_detection import IndraRecognizer, script_counts
from .marathi_ocr import DECODER_SCRIPTS, ocr_alphabet

LANGUAGES = ("English", "Hindi", "Bengali")


def prepare(archive, language, alphabet, folder, train_count=2016, validation_count=504):
    import pyarrow as pa
    import pyarrow.parquet as pq

    labels_file, = (path for path in archive.namelist() if PurePosixPath(path).name == "train.txt")
    root = PurePosixPath(labels_file).parent
    labels = {}
    for line in archive.read(labels_file).decode("utf-8-sig").splitlines():
        image, separator, text = line.partition("\t")
        if separator:
            labels[str(root / image)] = unicodedata.normalize("NFC", text.strip())

    known = set(alphabet[1:])
    script = DECODER_SCRIPTS[language]
    splits = {"train": [], "validation": []}
    targets = {"train": train_count, "validation": validation_count}
    seen = set()
    for member in archive.infolist():
        text = labels.get(member.filename)
        if not text or not set(text) <= known or set(script_counts(text)) != {script}:
            continue
        page_id, _, _ = PurePosixPath(member.filename).stem.rpartition("_")
        if not page_id:
            raise ValueError(f"Missing page identifier in {member.filename}")
        # Keep all crops from a source page on one side of the split.
        bucket = int.from_bytes(sha256(page_id.encode()).digest()[:4], "big") % 5
        split = "validation" if bucket == 0 else "train"
        rows = splits[split]
        if len(rows) >= targets[split]:
            continue
        data = archive.read(member)
        digest = sha256(data).digest()
        if digest in seen:
            continue
        seen.add(digest)
        rows.append({"image": {"bytes": data, "path": None}, "label": text, "type": "Word",
                     "source_id": member.filename, "page_id": page_id})
        if all(len(splits[name]) == count for name, count in targets.items()):
            break

    if any(len(splits[name]) < count for name, count in targets.items()):
        raise ValueError(f"Too few labeled {language} images in the recognition archive.")

    schema = pa.schema([
        ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        ("label", pa.string()), ("type", pa.string()), ("source_id", pa.string()), ("page_id", pa.string()),
    ])
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as staging:
        for split, rows in splits.items():
            path = Path(staging) / f"{language}-{split}.parquet"
            pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
        for split, rows in splits.items():
            name = f"{language}-{split}.parquet"
            path = (Path(staging) / name).replace(folder / name)
            print(f"Saved {len(rows):,} {language} words to {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=LANGUAGES)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    engine = IndraRecognizer().engine
    alphabet = ocr_alphabet(engine.groups["world"][1], args.language)
    with ZipFile(args.archive) as archive:
        prepare(archive, args.language, alphabet, args.output_dir or DATASET_DIR / args.language.lower())


if __name__ == "__main__":
    main()
