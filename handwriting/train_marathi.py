"""Train the Marathi OCR decoder from the Marathi Handwritten Parquet splits."""

from .train_ocr import main as train


def main():
    train(default_language="Marathi")


if __name__ == "__main__":
    main()
