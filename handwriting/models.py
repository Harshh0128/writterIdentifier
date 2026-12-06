"""Download and verify the pinned OCR models once, before running offline."""

from huggingface_hub import snapshot_download

from .config import MODEL_DIR
from .language_detection import MODEL_FILES, IndraRecognizer


def main():
    snapshot_download(
        "datalab-to/indra-ocr",
        revision="v1.2.0",
        allow_patterns=list(MODEL_FILES),
        local_dir=MODEL_DIR,
        max_workers=4,
    )
    IndraRecognizer(MODEL_DIR)
    print(f"Local OCR models are ready in {MODEL_DIR}")


if __name__ == "__main__":
    main()
