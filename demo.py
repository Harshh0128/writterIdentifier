"""Interactive demo of the trained handwriting models on labeled dataset samples."""

import json
import unicodedata

import cv2
import numpy as np
import streamlit as st

from app import STYLESHEET, language_labels, recognizer, show_header
from handwriting.characters import load_devanagari_model, prepare_character
from handwriting.config import DATA_DIR, DATASET_DIR
from handwriting.digits import DIGIT_DATASET, load_model as load_digit_model
from handwriting.language_detection import ModelUnavailable
from handwriting.pipeline import analyze
from handwriting.preprocessing import UploadError, decode_upload, normalize_lighting
from handwriting.train_ocr import training_crop
from handwriting.visual_ocr import VisualDecoder


DEMO_DIR = DATASET_DIR / "demo"
DEVANAGARI_MODE = "Devanagari letters and numerals"
MARATHI_WORD_MODE = "Marathi word transcription"
MARATHI_WORD_MODEL = DATA_DIR / "models" / "marathi-words.npz"


@st.cache_resource(max_entries=2)
def load_marathi_word_decoder(path, modified_ns):
    return VisualDecoder.load(path)


def predict_word(model, data, language):
    decoder = model.visual_decoders.get(language)
    if decoder is None or model.visual_encoder is None:
        raise ModelUnavailable(f"The trained {language} decoder is missing from the local model folder.")
    if language == "Marathi" and MARATHI_WORD_MODEL.is_file():
        word_decoder = load_marathi_word_decoder(MARATHI_WORD_MODEL, MARATHI_WORD_MODEL.stat().st_mtime_ns)
        if word_decoder.alphabet != decoder.alphabet:
            raise ValueError("The Marathi word decoder uses a different alphabet from the local OCR model.")
        decoder = word_decoder
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("The word image could not be read.")
    if language != "Marathi":
        gray = normalize_lighting(gray)
    crop = training_crop(gray, model.engine.height)
    if crop is None:
        return ""
    with model.lock:
        _, scores, features = next(model.visual_encoder.encode([crop]))
        columns = model.visual_columns[language]
        text, _ = decoder.read(scores, features, columns, model.world_alphabet, model.visual_lm)
    return unicodedata.normalize("NFC", text)


def show_comparison(matches):
    if matches:
        st.success("Matched the dataset label.")
    else:
        st.warning("The prediction differs from the dataset label.")


def show_page(model, sample, filename, data):
    upload = decode_upload(filename, data)
    preview, results = st.columns((1.05, 1), gap="large")
    with preview:
        st.image(upload.image, width="stretch")
        st.caption(sample["source_name"])
    with results, st.container(border=True):
        with st.spinner("Checking the handwriting…"):
            result = analyze(upload, model)
        detected = result.languages.languages
        expected = tuple(sample["languages"])
        st.subheader("Model prediction", anchor=False)
        if detected:
            language_labels(detected, "Model prediction")
        else:
            st.write("No confident language prediction")
        if result.languages.uncertain_devanagari:
            st.caption("Devanagari detected. There isn’t enough sentence context to identify the language.")
        if result.retry:
            st.caption(result.retry)
        st.subheader("Dataset label", anchor=False)
        language_labels(expected, "Dataset label")
        show_comparison(set(detected) == set(expected))


def show_word(model, language, data, sample=None):
    preview, results = st.columns((1.05, 1), gap="large")
    with preview:
        st.image(data, width="stretch")
        if sample:
            st.caption(f"{language} validation split · {sample['source']}")
    with results, st.container(border=True):
        with st.spinner("Reading the handwriting…"):
            prediction = predict_word(model, data, language)
        st.subheader("Model transcription", anchor=False)
        st.text(prediction or "No text recognized")
        if sample:
            st.subheader("Dataset transcription", anchor=False)
            st.text(sample["label"])
            show_comparison(prediction == sample["label"])


def show_marathi_word_demo(manifest):
    file = st.file_uploader("Upload a crop of one Marathi word", type=("png", "jpg", "jpeg"))
    try:
        model = recognizer()
        if file is not None:
            data = file.getvalue()
            decode_upload(file.name, data)
            show_word(model, "Marathi", data)
        elif manifest.is_file():
            entries = json.loads(manifest.read_text(encoding="utf-8"))["words"]
            examples = {entry["title"]: entry for entry in entries if entry["language"] == "Marathi"}
            if examples:
                sample = examples[st.selectbox("Marathi word example", tuple(examples))]
                show_word(model, "Marathi", (DEMO_DIR / sample["file"]).read_bytes(), sample)
    except (OSError, ModelUnavailable, ValueError) as error:
        st.error(str(error))


@st.cache_data
def load_digit_examples():
    with np.load(DIGIT_DATASET, allow_pickle=False) as data:
        return data["x_test"], data["y_test"]


def show_digit_demo():
    try:
        images, labels = load_digit_examples()
        model = load_digit_model()
        index = st.number_input("MNIST test example", 1, len(labels), 1) - 1
        image = 255 - images[index]
        prediction = model.read(image)
    except (OSError, ValueError) as error:
        st.error(str(error))
        return
    preview, results = st.columns((1.05, 1), gap="large")
    with preview:
        st.image(cv2.resize(image, (224, 224), interpolation=cv2.INTER_NEAREST), width=224)
    with results, st.container(border=True):
        st.subheader("Model prediction", anchor=False)
        st.text(prediction)
        st.subheader("Dataset label", anchor=False)
        st.text(str(labels[index]))
        show_comparison(prediction == str(labels[index]))


def show_devanagari_demo(manifest):
    file = st.file_uploader("Upload a crop of one Devanagari letter or numeral", type=("png", "jpg", "jpeg"))
    sample = None
    try:
        if file is None:
            glyphs = json.loads(manifest.read_text(encoding="utf-8")).get("glyphs", ()) if manifest.is_file() else ()
            if not glyphs:
                return
            examples = {entry["title"]: entry for entry in glyphs}
            sample = examples[st.selectbox("Dataset example", tuple(examples), key="devanagari_example")]
            path = DEMO_DIR / sample["file"]
            upload = decode_upload(path.name, path.read_bytes())
        else:
            upload = decode_upload(file.name, file.getvalue())
        model = load_devanagari_model()
        if model is None:
            st.error("The trained Devanagari model is missing from the local model folder.")
            return
        labels, confidence = model.predict(prepare_character(upload.image)[None])
    except (OSError, ValueError) as error:
        st.error(str(error))
        return
    preview, results = st.columns((1.05, 1), gap="large")
    with preview:
        st.image(upload.image, width=224)
        if sample:
            st.caption(sample["source"])
    with results, st.container(border=True):
        st.subheader("Model prediction", anchor=False)
        prediction = None
        if confidence[0] >= model.cutoff:
            prediction = str(labels[0])
            st.text(prediction)
        else:
            st.info("No confident prediction. Try a clearer crop of one letter or numeral.")
        if sample:
            st.subheader("Dataset label", anchor=False)
            st.text(sample["label"])
            if prediction is not None:
                show_comparison(prediction == sample["label"])


def main():
    st.set_page_config(page_title="Trained Handwriting Demo", page_icon=":material/history_edu:", layout="wide")
    st.html(STYLESHEET)
    show_header("Trained handwriting demo", "Compare live model predictions with labels from the project datasets.")

    mode = st.radio("Demo mode", (DEVANAGARI_MODE, MARATHI_WORD_MODE, "Page language detection",
                                  "Single-word transcription", "Handwritten digits"), horizontal=True)
    if mode == "Handwritten digits":
        show_digit_demo()
        return
    manifest = DEMO_DIR / "manifest.json"
    if mode == DEVANAGARI_MODE:
        show_devanagari_demo(manifest)
        return
    if mode == MARATHI_WORD_MODE:
        show_marathi_word_demo(manifest)
        return
    if not manifest.is_file():
        st.error("The demo dataset is missing. Restore the datasets/demo folder from the project workspace.")
        return
    samples = json.loads(manifest.read_text(encoding="utf-8"))
    entries = samples["pages" if mode == "Page language detection" else "words"]
    examples = {entry["title"]: entry for entry in entries}
    selected = st.selectbox("Dataset example", tuple(examples), key=mode)
    sample = examples[selected]
    path = DEMO_DIR / sample["file"]
    try:
        data = path.read_bytes()
        model = recognizer()
        if mode == "Page language detection":
            if not model.visual_decoders:
                raise ModelUnavailable("The trained visual decoders are missing from the local model folder.")
            show_page(model, sample, path.name, data)
        else:
            show_word(model, sample["language"], data, sample)
    except (OSError, ModelUnavailable, UploadError, ValueError) as error:
        st.error(str(error))


if __name__ == "__main__":
    main()
