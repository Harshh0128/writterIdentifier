"""Compare exact language matches on labeled handwriting pages."""

import argparse
import json
from pathlib import Path

from .language_detection import IndraRecognizer
from .pipeline import analyze
from .preprocessing import decode_upload


def check(manifest, previous, trained, details=False):
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    correct_before = correct_after = 0
    for entry in entries:
        if "file" in entry:
            path = manifest.parent / entry["file"]
        else:
            path, = (manifest.parent / "pages").glob(f"{entry['sample']}.*")
        upload = decode_upload(path.name, path.read_bytes())
        expected = set(entry["languages"])
        before = set(analyze(upload, previous).languages.languages)
        after = set(analyze(upload, trained).languages.languages)
        correct_before += before == expected
        correct_after += after == expected
        if details and (before != expected or after != expected):
            print(f"{path.name} | expected {sorted(expected)} | previous {sorted(before)} | trained {sorted(after)}",
                  flush=True)
    print(f"{manifest.parent.name} | exact page language matches | previous {correct_before}/{len(entries)} | "
          f"trained {correct_after}/{len(entries)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="+", type=Path)
    parser.add_argument("--candidate-dir", type=Path, help="Verify staged weights before installing them.")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()

    previous = IndraRecognizer(use_visual_decoders=False)
    trained = IndraRecognizer(use_visual_decoders=args.candidate_dir is None)
    if args.candidate_dir is not None:
        trained._load_visual(args.candidate_dir, True)
    if not trained.visual_decoders:
        parser.error("No trained visual decoders were loaded.")
    for manifest in args.manifest:
        check(manifest, previous, trained, args.details)


if __name__ == "__main__":
    main()
