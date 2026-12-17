"""Streamlit entry point for the local handwriting checker."""

import logging
import os
import sqlite3
from dataclasses import dataclass, replace
from html import escape
from importlib.util import find_spec
from pathlib import Path

import streamlit as st

if __name__ == "__main__" and find_spec("indra_ocr") is None:
    st.error(
        "Indra OCR is missing from the Python environment running this app. "
        "Run the following command from the Windows project folder to use the project's `.venv`."
    )
    st.code(r".\.venv\Scripts\python.exe -m streamlit run app.py", language="bat")
    st.caption("If you are setting up a new environment, install the packages in `requirements.txt` first.")
    st.stop()

from handwriting.config import (
    DATA_DIR, MAX_UPLOAD_MB, MODEL_VERSION, UPLOAD_COMPRESSION_BYTES, UPLOAD_COMPRESSION_MB,
    MatchSettings, load_match_settings,
)
from handwriting.language_detection import LANGUAGES, SCRIPTS, IndraRecognizer, ModelUnavailable
from handwriting.mongo_storage import MongoSampleStore, StorageError
from handwriting.pipeline import Analysis, analyze
from handwriting.preprocessing import FORMATS, PdfUpload, Upload, UploadError, load_upload, page_fingerprint, pdf_page_hash
from handwriting.storage import ConfirmWriter, DuplicatePage, MatchEvidence, SampleStore, UploadFile, UploadMatch, Writer
from handwriting.writer_matching import (
    Candidate, Reference, choose_writer, combine_page_styles, decide_writer, find_mixed_writers, find_saved_page,
    rank_writers, summarize_style,
)

LOGGER = logging.getLogger(__name__)
Storage = SampleStore | MongoSampleStore
STYLESHEET = Path(__file__).with_name("styles.css")
UPLOAD_TYPES = [extension.removeprefix(".") for extension in FORMATS]
PAGE_PICKER_LIMIT = 24
PRINT_OUTPUT_LABEL = "Output"
NUMERIC_PAGE_LABEL = "This page contains handwritten numbers."
MIN_CLOSEST_WRITER_SCORE = 0.70
PAGE_CHECK_VERSION = (MODEL_VERSION, 6)


@dataclass(frozen=True)
class Check:
    analysis: Analysis
    language_notice: str | None
    file_hash: str
    fingerprint: bytes | None


@dataclass(frozen=True)
class PageMatch:
    writer: Writer | None = None
    evidence: MatchEvidence = MatchEvidence.PAGE
    mixed_writers: tuple[Writer, ...] = ()
    ranking: tuple[Candidate, ...] = ()
    uncertain: bool = False
    confirmed_pdf: bool = False

    @property
    def writers(self) -> tuple[Writer, ...]:
        return self.mixed_writers or ((self.writer,) if self.writer else ())

    @property
    def suggested_writer(self) -> Writer | None:
        if self.mixed_writers:
            return None
        if self.evidence == MatchEvidence.CONFIRMED or not self.ranking:
            return self.writer
        first = self.ranking[0]
        if first.score <= MIN_CLOSEST_WRITER_SCORE or (len(self.ranking) > 1 and first.score == self.ranking[1].score):
            return None
        return self.writer or Writer(first.writer_id, first.name)


def current_sample_store(store: Storage) -> bool:
    # Streamlit can reload the storage module while retaining cached resources.
    from handwriting.storage import SampleStore as LoadedSampleStore
    from handwriting.mongo_storage import MongoSampleStore as LoadedMongoSampleStore

    backend = os.environ.get("HANDWRITING_STORAGE_BACKEND", "mongodb").lower()
    if backend == "sqlite":
        return type(store) is LoadedSampleStore
    return backend == "mongodb" and type(store) is LoadedMongoSampleStore


@st.cache_resource(validate=current_sample_store)
def sample_store(data_dir: Path) -> Storage:
    backend = os.environ.get("HANDWRITING_STORAGE_BACKEND", "mongodb").lower()
    if backend == "sqlite":
        store = SampleStore(data_dir)
    elif backend == "mongodb":
        store = MongoSampleStore(
            os.environ.get("MONGODB_URI", ""),
            os.environ.get("MONGODB_DATABASE", "writer_identifier"),
        )
    else:
        raise StorageError("HANDWRITING_STORAGE_BACKEND must be either 'mongodb' or 'sqlite'.")
    try:
        model = recognizer()
    except ModelUnavailable:
        return store
    store.refresh_references(lambda upload: analyze(upload, model))
    return store


@st.cache_resource
def recognizer() -> IndraRecognizer:
    return IndraRecognizer()


def check_page(upload: Upload) -> Check:
    notice = None
    try:
        model = recognizer()
    except ModelUnavailable as error:
        model, notice = None, str(error)
    result = analyze(upload, model)
    return Check(result, notice, upload.file_hash, page_fingerprint(upload.image))


def clear_writer_form():
    for key in (
        "confirm_writer", "save_error", "writer_name", "reference_writer", "create_reference_writer",
        "verify_existing_sample", "verify_new_sample", "writer_prompt_dismissed",
        "output_examples_status", "output_examples_error",
        "profile_save_status", "profile_save_error",
    ):
        st.session_state.pop(key, None)


def change_upload():
    clear_writer_form()
    for key in (
        "document_id", "document", "upload_error", "checking", "check_scope", "pdf_page", "pdf_page_picker",
        "preview_page", "preview", "preview_error", "checked_pages", "saved_pages", "single_pdf_writer",
        "output_examples_status", "output_examples_error",
    ):
        st.session_state.pop(key, None)


def start_check(scope: str = "selected"):
    if not st.session_state.get("checking"):
        clear_writer_form()
        st.session_state.checking = scope


def select_pdf_page():
    selection = st.session_state.get("pdf_page_picker")
    if selection is not None:
        st.session_state.pdf_page = selection
    clear_writer_form()


def is_print_output(check: Check, output_hashes: set[str] | frozenset[str] = frozenset()) -> bool:
    return check.file_hash in output_hashes or check.analysis.printed_output


def apply_handwriting_label(check: Check, handwritten_hashes: set[str]) -> Check:
    if check.file_hash in handwritten_hashes and check.analysis.printed_output:
        return replace(check, analysis=replace(check.analysis, printed_output=False))
    return check


def clear_existing_sample_verification():
    st.session_state.pop("verify_existing_sample", None)


def normalize_pdf_page(value: object, page_count: int) -> int:
    try:
        page = int(value)
    except (TypeError, ValueError, OverflowError):
        page = 1
    return min(max(page, 1), page_count)


def preview_page(document: Upload | PdfUpload, page_number: int) -> Upload | None:
    if isinstance(document, Upload):
        return document
    if st.session_state.get("preview_page") != page_number:
        st.session_state.preview_page = page_number
        st.session_state.pop("preview_error", None)
        st.session_state.pop("preview", None)
        try:
            st.session_state.preview = document.page(page_number)
        except UploadError as error:
            st.session_state.preview_error = str(error)
    return st.session_state.get("preview")


def load_panel_upload(name: str, contents: bytes) -> Upload | PdfUpload:
    if len(contents) > UPLOAD_COMPRESSION_BYTES:
        with st.spinner("Compressing your upload…", show_time=True):
            return load_upload(name, contents)
    return load_upload(name, contents)


def show_upload_compression(name: str, original_size: int, compressed: bytes | None):
    if original_size <= UPLOAD_COMPRESSION_BYTES:
        return
    original_mb = original_size / (1024 * 1024)
    if compressed is None:
        st.caption(f"Ready to check at the original size of {original_mb:.1f} MB.")
        return

    compressed_mb = len(compressed) / (1024 * 1024)
    st.success(f"Compressed from {original_mb:.1f} MB to {compressed_mb:.2f} MB.")
    filename = Path(name)
    st.download_button(
        "Download compressed file",
        data=compressed,
        file_name=f"{filename.stem}-compressed{filename.suffix}",
        key="download_compressed_upload",
        on_click="ignore",
    )


def run_checks(
    document: Upload | PdfUpload,
    page_number: int,
    preview: Upload | None,
    all_pages: bool,
):
    count = document.page_count if isinstance(document, PdfUpload) else 1
    pages = range(1, count + 1) if all_pages else (page_number,)
    checked = st.session_state.setdefault("checked_pages", {})
    progress = st.progress(0, text=f"Checking {len(pages)} page(s)…") if all_pages else None
    for index, number in enumerate(pages, 1):
        try:
            if number == page_number and preview is not None:
                upload = preview
            elif isinstance(document, PdfUpload):
                upload = document.page(number)
            else:
                upload = document
            checked[number] = check_page(upload)
        except UploadError as error:
            checked[number] = str(error)
        except Exception:
            LOGGER.exception("Unable to check handwriting on page %s", number)
            checked[number] = "The page check could not finish. Try again or use a clearer scan."
        if progress is not None:
            progress.progress(index / len(pages), text=f"Checked {index} of {len(pages)} requested pages")


def eligible_reference(check: Check | str | None, output_hashes: set[str] | frozenset[str]) -> bool:
    return bool(check and not isinstance(check, str) and not check.analysis.retry
                and not check.analysis.writer_skip and not is_print_output(check, output_hashes)
                and sum(map(len, check.analysis.style.values())) >= 3)


def confirmed_handwriting(analysis: Analysis) -> Analysis:
    regions = analysis.reference_review_regions
    if not regions:
        return analysis
    return replace(analysis, style=summarize_style(regions), style_regions=regions, writer_skip=None)


def checked_page_languages(checks: dict[int, Check | str]) -> dict[int, tuple[str, ...]]:
    return {page: check.analysis.languages.languages for page, check in checks.items()
            if not isinstance(check, str)}


def pdf_profile_warning(file: UploadFile, checks: dict[int, Check | str], writer_conflict: bool) -> str | None:
    if not file.filename.lower().endswith(".pdf"):
        return None
    if writer_conflict:
        return "This PDF may contain multiple writers. Save verified pages to their separate profiles; do not save the whole PDF as one writer."
    if any(page not in checks or isinstance(checks[page], str) for page in range(1, file.page_count + 1)):
        return "Check all pages successfully before saving this PDF to a writer profile."
    return None


def require_pdf_profile_saving(file: UploadFile, store: Storage, *, single_writer: bool = True):
    if not file.filename.lower().endswith(".pdf"):
        return
    document = st.session_state.get("document")
    if document is None or document.file_hash != file.file_hash:
        raise ValueError("The upload changed. Check it again before saving.")
    handwritten = store.handwritten_page_hashes()
    checks = {number: apply_handwriting_label(check, handwritten) if not isinstance(check, str) else check
              for number, check in st.session_state.get("checked_pages", {}).items()}
    outputs = store.output_reference_hashes()
    warning = pdf_profile_warning(file, checks, False)
    if warning:
        raise ValueError(warning)
    if not single_writer:
        return
    references = store.references()
    settings = load_match_settings()
    _, conflict = pdf_match(checks, references, settings, outputs)
    if not conflict and st.session_state.get("single_pdf_writer"):
        _, conflict = pdf_match(checks, references, settings, outputs, same_writer_confirmed=True)
    page_hashes = {check.file_hash for check in checks.values()
                   if not isinstance(check, str) and not is_print_output(check, outputs)}
    confirmed_writers = {reference.writer_id for reference in references if reference.file_hash in page_hashes}
    warning = pdf_profile_warning(file, checks, conflict or len(confirmed_writers) > 1)
    if warning:
        raise ValueError(warning)


def save_approved_upload(file: UploadFile, writer: Writer, pages: tuple[int, ...], approval_key: str):
    st.session_state.pop("profile_save_status", None)
    st.session_state.pop("profile_save_error", None)
    if not st.session_state.get(approval_key):
        return
    document = st.session_state.get("document")
    checks = st.session_state.get("checked_pages", {})
    if document is None or document.file_hash != file.file_hash:
        st.session_state.profile_save_error = "The upload changed. Check it again before adding it to a profile."
        return
    try:
        store = sample_store(DATA_DIR)
        require_pdf_profile_saving(file, store)
        output_hashes = store.output_reference_hashes()
        handwritten_hashes = store.handwritten_page_hashes()
        checks = {number: apply_handwriting_label(checked, handwritten_hashes) if not isinstance(checked, str) else checked
                  for number, checked in checks.items()}
        if st.session_state.get("single_pdf_writer"):
            checks = {number: replace(check, analysis=confirmed_handwriting(check.analysis)) if not isinstance(check, str) else check
                      for number, check in checks.items()}
        if not pages or any(not eligible_reference(checks.get(number), output_hashes) for number in pages):
            raise ValueError("The checked handwriting changed. Review the pages again before adding them.")
        samples = (
            (number, document.page(number) if isinstance(document, PdfUpload) else document,
             checks[number].analysis.languages, checks[number].analysis.style)
            for number in pages
        )
        saved = store.save_confirmed_pages(
            samples,
            writer,
            file,
            single_writer=file.filename.lower().endswith(".pdf"),
            original_pdf=(
                document.contents
                if isinstance(document, PdfUpload)
                and (document.page_count == 1 or st.session_state.get("single_pdf_writer"))
                else None
            ),
        )
    except ValueError as error:
        st.session_state.profile_save_error = str(error)
    except StorageError as error:
        LOGGER.exception("Unable to add the approved upload to a writer profile")
        st.session_state.profile_save_error = str(error)
    except (OSError, sqlite3.Error):
        LOGGER.exception("Unable to add the approved upload to a writer profile")
        st.session_state.profile_save_error = "The upload could not be saved. Check the database connection and retry."
    else:
        st.session_state.setdefault("saved_pages", {}).update(saved)
        if file.page_count > 1:
            st.session_state.profile_save_status = f"Saved pages {format_pages(pages)} to {writer.name}'s profile."


def save_writer(upload: Upload, analysis: Analysis, page_number: int, file: UploadFile, same_writer: Writer | None = None):
    st.session_state.pop("save_error", None)
    if same_writer and not (
        st.session_state.get("verify_existing_sample") or st.session_state.get("verify_new_sample")
    ):
        st.session_state.save_error = "Verify the writer label before adding this sample."
        return
    if same_writer is None and not st.session_state.get("verify_new_sample"):
        st.session_state.save_error = "Verify the writer label before saving this sample."
        return
    name = same_writer.name if same_writer else st.session_state.get("writer_name", "")
    try:
        store = sample_store(DATA_DIR)
        single_writer_pdf = bool(file.filename.lower().endswith(".pdf")
                                 and st.session_state.get("single_pdf_writer"))
        require_pdf_profile_saving(file, store, single_writer=single_writer_pdf)
        if find_mixed_writers(getattr(analysis, "style_regions", ()), store.references(), load_match_settings()):
            raise ValueError("This page has more than one likely writer. Save a page written by one person as a reference.")
        samples = [(page_number, upload, analysis.languages, analysis.style)]
        document = st.session_state.get("document")
        if isinstance(document, PdfUpload) and file.page_count > 1 and single_writer_pdf:
            outputs = store.output_reference_hashes()
            handwritten = store.handwritten_page_hashes()
            for number, check in sorted(st.session_state.get("checked_pages", {}).items()):
                if number == page_number or isinstance(check, str):
                    continue
                check = apply_handwriting_label(check, handwritten)
                check = replace(check, analysis=confirmed_handwriting(check.analysis))
                if eligible_reference(check, outputs):
                    samples.append((number, document.page(number), check.analysis.languages, check.analysis.style))
        saved = store.save_pages(sorted(samples, key=lambda sample: sample[0]), name,
                                 same_writer.id if same_writer else None, file,
                                 single_writer=single_writer_pdf,
                                 original_pdf=(
                                     document.contents
                                     if isinstance(document, PdfUpload)
                                     and (document.page_count == 1 or single_writer_pdf)
                                     else None
                                 ))
    except ConfirmWriter as error:
        st.session_state.confirm_writer = error.writer
    except (DuplicatePage, ValueError) as error:
        st.session_state.save_error = str(error)
    except StorageError as error:
        LOGGER.exception("Unable to save handwriting sample")
        st.session_state.save_error = str(error)
    except (OSError, sqlite3.Error):
        LOGGER.exception("Unable to save handwriting sample")
        st.session_state.save_error = "The page could not be saved. Check the database connection and retry."
    else:
        st.session_state.setdefault("saved_pages", {}).update(saved)
        st.session_state.pop("confirm_writer", None)


def mark_current_page_handwritten(file: UploadFile, page_number: int):
    st.session_state.pop("output_examples_error", None)
    st.session_state.pop("output_examples_status", None)
    try:
        sample_store(DATA_DIR).mark_handwritten(file, (page_number,))
    except StorageError as error:
        LOGGER.exception("Unable to save the handwriting label")
        st.session_state.output_examples_error = str(error)
    except (OSError, ValueError, sqlite3.Error):
        LOGGER.exception("Unable to save the handwriting label")
        st.session_state.output_examples_error = "The page label could not be saved. Check the database connection and retry."
    else:
        st.session_state.output_examples_status = "Marked this page as handwriting."


def writer_form(upload: Upload, analysis: Analysis, page_number: int, file: UploadFile, writers: list[Writer], *,
                identified: bool, manual_review: bool = False):
    if analysis.retry or sum(map(len, analysis.style.values())) < 3:
        st.info("Add more clear handwriting before saving a sample.")
        return
    whole_pdf = file.page_count > 1 and st.session_state.get("single_pdf_writer")
    st.caption("Saving adds the checked handwriting in this PDF to one profile." if whole_pdf
               else "Saving adds this page as a reference sample for future checks.")
    if writers and not identified:
        st.info("No profile matched confidently. If you know the writer, choose their profile and verify this page before adding it.")
    if writers:
        profiles = {writer.name: writer for writer in writers}
        selected = st.selectbox(
            "Existing writer profile", tuple(profiles), index=None, key="reference_writer",
            placeholder="Choose a writer to add this sample", on_change=clear_existing_sample_verification,
        )
        if selected is not None:
            verified = st.checkbox(
                "I verified that this person wrote the handwriting in this PDF." if whole_pdf
                else "I verified that this page is handwritten by this person." if manual_review
                else "I verified that this page was written by this person.",
                key="verify_existing_sample",
            )
            st.button("Add sample", type="primary", on_click=save_writer,
                      args=(upload, analysis, page_number, file, profiles[selected]),
                      disabled=not verified)
            if st.session_state.get("save_error"):
                st.error(st.session_state.save_error)
            return
    if identified and not st.checkbox("Create a new writer profile", key="create_reference_writer"):
        return
    existing = st.session_state.get("confirm_writer")
    if existing:
        st.warning("This name already exists. Confirm it is the same writer or choose another name.")
        st.text(existing.name)
        st.button("Confirm and add sample", type="primary", on_click=save_writer,
                  args=(upload, analysis, page_number, file, existing))
        st.button("Choose another name", on_click=clear_writer_form)
    else:
        with st.form("save_writer"):
            st.text_input("Writer name", max_chars=80, key="writer_name", placeholder="Name or alias")
            st.checkbox(
                "I verified that this person wrote the handwriting in this PDF." if whole_pdf
                else "I verified that this page is handwritten and the writer name is correct." if manual_review
                else "I verified the writer label for this sample.",
                key="verify_new_sample",
            )
            submitted = st.form_submit_button("Save writer", type="primary")
        if submitted:
            save_writer(upload, analysis, page_number, file)
            st.rerun()
    if st.session_state.get("save_error"):
        st.error(st.session_state.save_error)


def dismiss_writer_prompt():
    st.session_state.writer_prompt_dismissed = True


def open_writer_prompt():
    st.session_state.pop("writer_prompt_dismissed", None)


@st.dialog("Who wrote this page?", on_dismiss=dismiss_writer_prompt)
def writer_name_dialog(upload: Upload, analysis: Analysis, page_number: int, file: UploadFile,
                       writers: list[Writer]):
    st.write("Enter the writer's name, or choose an existing profile, to save this handwriting as a reference.")
    writer_form(upload, analysis, page_number, file, writers, identified=False)
    if st.button("Not now", key="dismiss_writer_prompt"):
        dismiss_writer_prompt()
        st.rerun()


def language_labels(languages: tuple[str, ...], label: str):
    items = "".join(f"<li>{escape(language)}</li>" for language in languages)
    st.html(f'<ul class="language-labels" aria-label="{escape(label)}">{items}</ul>')


def language_share_bar(percentages: tuple[tuple[str, int], ...]):
    if not percentages:
        return
    segments = "".join(
        f'<span class="language-share-segment share-{escape(language.lower())}" '
        f'style="width:{percentage}%" aria-hidden="true"></span>'
        for language, percentage in percentages
    )
    labels = "".join(
        f'<li><span class="language-share-dot share-{escape(language.lower())}" aria-hidden="true"></span>'
        f'{escape(language)} <strong>{percentage}%</strong></li>'
        for language, percentage in percentages
    )
    st.html(
        '<div class="language-share">'
        f'<div class="language-share-bar" role="img" aria-label="Estimated language share: '
        f'{escape(", ".join(f"{language} {percentage}%" for language, percentage in percentages))}">'
        f'{segments}</div><ul class="language-share-labels">{labels}</ul></div>'
    )
    st.caption("Percentages estimate the share of recognized script letters, not word counts or confidence.")


def show_header(title: str, description: str, *, supported_languages: bool = False):
    with st.container(key="page_header"):
        st.title(title, anchor=False)
        st.write(description)
        if supported_languages:
            language_labels(LANGUAGES, "Supported languages")


def match_page(check: Check, references: list[Reference], settings: MatchSettings,
               upload: Upload | None = None, output_hashes: set[str] | frozenset[str] = frozenset()) -> PageMatch:
    if is_print_output(check, output_hashes):
        return PageMatch()
    file_hash = upload.file_hash if upload is not None else check.file_hash
    exact = find_saved_page(file_hash, None, references)
    if exact:
        return PageMatch(Writer(exact.writer_id, exact.name), MatchEvidence.CONFIRMED)
    if check.analysis.writer_skip:
        review_style = summarize_style(check.analysis.reference_review_regions)
        ranking = tuple(candidate for candidate in rank_writers(review_style, references, settings)
                        if candidate.shared_script) if review_style else ()
        # These regions require handwriting confirmation before anything can be saved.
        return PageMatch(ranking=ranking)
    ranking = tuple(rank_writers(check.analysis.style, references, settings)) if not check.analysis.retry else ()
    if not check.analysis.retry:
        mixed = find_mixed_writers(getattr(check.analysis, "style_regions", ()), references, settings)
        if mixed:
            return PageMatch(evidence=MatchEvidence.MIXED_PAGE,
                             mixed_writers=tuple(Writer(match.writer_id, match.name) for match in mixed), ranking=ranking)
    fingerprint = getattr(check, "fingerprint", None)
    if upload is not None:
        fingerprint = fingerprint or page_fingerprint(upload.image)
    enrolled = find_saved_page(None, fingerprint, references)
    if enrolled:
        style_match = choose_writer(ranking, settings)
        if style_match and style_match.writer_id == enrolled.writer_id:
            return PageMatch(Writer(enrolled.writer_id, enrolled.name), MatchEvidence.CONFIRMED, ranking=ranking)
    if check.analysis.retry:
        return PageMatch()
    match, uncertain = decide_writer(ranking, settings)
    return PageMatch(Writer(match.writer_id, match.name) if match else None, ranking=ranking, uncertain=uncertain)


def page_writer_assignments(checks: dict[int, Check | str], references: list[Reference],
                            settings: MatchSettings,
                            output_hashes: set[str] | frozenset[str] = frozenset(),
                            fallback_writer: Writer | None = None, *,
                            confirmed_pdf: bool = False) -> list[tuple[int, tuple[str, ...]]]:
    assignments = []
    for page_number, check in sorted(checks.items()):
        if isinstance(check, str):
            continue
        if is_print_output(check, output_hashes):
            assignments.append((page_number, (PRINT_OUTPUT_LABEL,)))
            continue
        match = match_page(check, references, settings, output_hashes=output_hashes)
        if not (match.writer or check.analysis.style or check.analysis.has_handwritten_numbers
                or check.analysis.reference_review_regions):
            continue
        if confirmed_pdf and fallback_writer:
            assignments.append((page_number, (fallback_writer.name,)))
            continue
        if match.mixed_writers:
            names = tuple(writer.name for writer in match.mixed_writers)
        elif match.writer:
            names = (match.writer.name,)
        elif fallback_writer:
            names = (fallback_writer.name,)
        else:
            names = ()
        assignments.append((page_number, names))
    return assignments


def upload_page_writer_assignments(file: UploadFile, checks: dict[int, Check | str],
                                   references: list[Reference], settings: MatchSettings,
                                   output_hashes: set[str] | frozenset[str],
                                   fallback_writer: Writer | None = None, *,
                                   confirmed_pdf: bool = False) -> list[tuple[int, tuple[str, ...]]]:
    assignments = {}
    saved_by_hash = {reference.file_hash: reference for reference in references if reference.file_hash}
    for page_number in range(1, file.page_count + 1):
        file_hash = pdf_page_hash(file.file_hash, file.page_count, page_number)
        if file_hash in output_hashes:
            assignments[page_number] = (PRINT_OUTPUT_LABEL,)
        elif file_hash in saved_by_hash:
            assignments[page_number] = (saved_by_hash[file_hash].name,)
    for page_number, names in page_writer_assignments(
        checks, references, settings, output_hashes, fallback_writer, confirmed_pdf=confirmed_pdf,
    ):
        if names or page_number not in assignments:
            assignments[page_number] = names
    return sorted(assignments.items())


def pdf_match(checks: dict[int, Check | str], references: list[Reference], settings: MatchSettings,
              output_hashes: set[str] | frozenset[str] = frozenset(), *,
              same_writer_confirmed: bool = False) -> tuple[PageMatch, bool]:
    if not references:
        return PageMatch(), False
    if same_writer_confirmed:
        page_hashes = {check.file_hash for check in checks.values()
                       if not isinstance(check, str) and not is_print_output(check, output_hashes)}
        saved_writers = {reference.writer_id: Writer(reference.writer_id, reference.name) for reference in references
                         if reference.file_hash in page_hashes}
        if len(saved_writers) > 1:
            return PageMatch(), True
        if saved_writers:
            writer = next(iter(saved_writers.values()))
            writer_references = [reference for reference in references if reference.writer_id == writer.id]
            saved_scripts = {script for reference in writer_references for script in reference.style if script in SCRIPTS}
            confirmed_hashes = {reference.file_hash for reference in writer_references}
            for check in checks.values():
                if isinstance(check, str) or check.file_hash not in page_hashes or check.file_hash in confirmed_hashes:
                    continue
                result = check.analysis
                scripts = set(result.style).intersection(SCRIPTS)
                scripts.update(region.script for region in result.reference_review_regions if region.script in SCRIPTS)
                if scripts and saved_scripts.isdisjoint(scripts):
                    candidate = match_page(check, references, settings, output_hashes=output_hashes).suggested_writer
                    if candidate and candidate.id != writer.id:
                        return PageMatch(), True
            return PageMatch(writer, MatchEvidence.PDF, confirmed_pdf=True), False
    named = {}
    seen = set()
    styles = []
    page_matches = []
    for page in sorted(checks):
        check = checks[page]
        if isinstance(check, str) or is_print_output(check, output_hashes):
            continue
        result = check.analysis
        if not (result.style or result.reference_review_regions or result.has_handwritten_numbers):
            continue
        fingerprint = getattr(check, "fingerprint", None)
        file_hash = getattr(check, "file_hash", None)
        key = fingerprint or file_hash
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        match = match_page(check, references, settings, output_hashes=output_hashes)
        if result.style:
            styles.append(result.style)
        page_matches.append(match)
        if match.mixed_writers:
            return PageMatch(), True
        if match.writer:
            named[match.writer.id] = match.writer
        if len(named) > 1:
            return PageMatch(), True
    # Pages written in different styles can independently match the same profile.
    if len(page_matches) >= 2 and all(match.writer is not None for match in page_matches):
        return PageMatch(next(iter(named.values())), MatchEvidence.PDF), False
    # A readable page awaiting writer review cannot inherit an unrelated page's match.
    if len(styles) != len(page_matches):
        return PageMatch(), False
    if len(page_matches) == 1:
        return page_matches[0], False
    if len(styles) < 2:
        return PageMatch(), False
    # Different scripts can be written by the same person. Pool them only when
    # page-level matches agree or the uploader has confirmed a single writer.
    script_sets = [set(style).intersection(SCRIPTS) for style in styles]
    comparable = [scripts for scripts in script_sets if scripts]
    if not same_writer_confirmed and comparable and not set.intersection(*comparable):
        return PageMatch(), False
    ranking = tuple(rank_writers(combine_page_styles(styles), references, settings))
    combined, uncertain = decide_writer(ranking, settings)
    if not combined:
        suggestions = rank_pdf_suggestions(page_matches)
        return PageMatch(ranking=suggestions or ranking, uncertain=uncertain), False
    if named and combined.writer_id not in named:
        return PageMatch(ranking=ranking), True
    return PageMatch(Writer(combined.writer_id, combined.name), MatchEvidence.PDF, ranking=ranking), False


def rank_pdf_suggestions(matches: list[PageMatch]) -> tuple[Candidate, ...]:
    """Average actual similarity scores across comparable pages for user review."""
    rankings = [match.ranking for match in matches if match.ranking]
    candidates = {}
    totals, support = {}, {}
    for ranking in rankings:
        for candidate in ranking:
            writer_id = candidate.writer_id
            candidates[writer_id] = candidate
            totals[writer_id] = totals.get(writer_id, 0) + candidate.score
            support[writer_id] = support.get(writer_id, 0) + candidate.comparable_regions
    return tuple(sorted((replace(candidate, score=totals[writer_id] / len(rankings), comparable_regions=support[writer_id])
                         for writer_id, candidate in candidates.items()), key=lambda item: (-item.score, item.writer_id)))


def pdf_writer(checks: dict[int, Check | str], references: list[Reference], settings: MatchSettings,
               output_hashes: set[str] | frozenset[str] = frozenset()) -> tuple[Writer | None, bool]:
    match, conflict = pdf_match(checks, references, settings, output_hashes)
    return match.writer, conflict


def document_upload_matches(checks: dict[int, Check | str], writer: Writer,
                            output_hashes: set[str] | frozenset[str] = frozenset()) -> list[UploadMatch]:
    return [UploadMatch(page, writer.id, MatchEvidence.PDF) for page, check in checks.items()
            if not isinstance(check, str) and (check.analysis.style or check.analysis.has_handwritten_numbers)
            and not is_print_output(check, output_hashes)]


def format_pages(pages: tuple[int, ...]) -> str:
    ranges = []
    start = end = pages[0]
    for page in pages[1:]:
        if page == end + 1:
            end = page
            continue
        ranges.append(str(start) if start == end else f"{start}–{end}")
        start = end = page
    ranges.append(str(start) if start == end else f"{start}–{end}")
    return ", ".join(ranges)


def show_uploaded_files(store: Storage, writer: Writer):
    with st.expander("Saved uploads"):
        try:
            uploads = store.uploads_for_writer(writer.id, confirmed_only=True)
        except (OSError, ValueError, sqlite3.Error, StorageError):
            LOGGER.exception("Unable to load the writer's uploaded files")
            st.warning("The uploaded files list could not be loaded. Try checking the page again.")
            return
        for upload in uploads:
            st.text(upload.filename)
            if upload.page_count > 1:
                st.caption(f"Saved pages {format_pages(upload.pages)} of {upload.page_count}")
            if upload.file_hash:
                try:
                    original_pdf = store.original_pdf(upload.file_hash)
                except (OSError, sqlite3.Error, StorageError):
                    LOGGER.exception("Unable to load a saved original PDF")
                    st.warning("A saved original PDF could not be loaded.")
                else:
                    if original_pdf:
                        st.download_button(
                            "Download original PDF",
                            data=original_pdf,
                            file_name=upload.filename,
                            mime="application/pdf",
                            key=f"download_pdf_{writer.id}_{upload.file_hash}",
                        )


def show_writer_name(name: str, index: int = 0):
    with st.container(key=f"writer_profile_{index}"):
        st.text(name)


def show_profile_languages(writer: Writer, store: Storage):
    try:
        languages = store.languages_for_writer(writer.id)
    except (OSError, ValueError, sqlite3.Error, StorageError):
        LOGGER.exception("Unable to load the writer profile's saved languages")
        st.warning("The saved profile languages could not be loaded.")
    else:
        if languages:
            st.caption(f"Languages in profile: {', '.join(languages)}")


def show_writer_result(page_number: int, match: PageMatch, store: Storage):
    if match.mixed_writers:
        st.markdown("### Handwriting is different within this page")
        st.warning("More than one writer may be present. Possible writers:")
        for index, writer in enumerate(match.mixed_writers):
            show_writer_name(writer.name, index)
        return
    saved = st.session_state.get("saved_pages", {}).get(page_number)
    if saved:
        st.markdown("### Saved writer")
        st.success("Writer saved")
        if saved.already_saved:
            st.caption("This page was already saved as a sample.")
        show_writer_name(saved.writer.name)
        show_profile_languages(saved.writer, store)
        return
    if match.writer and match.evidence == MatchEvidence.CONFIRMED:
        st.markdown("### Saved writer")
        show_writer_name(match.writer.name)
        st.caption("This page is already saved as a reference.")
        show_profile_languages(match.writer, store)
        return
    suggested = match.suggested_writer
    if suggested:
        st.markdown("### Confirmed writer" if match.confirmed_pdf else "### Closest writer")
        show_writer_name(suggested.name)
        show_profile_languages(suggested, store)
        if match.confirmed_pdf:
            st.caption("Based on a saved page and your same-writer confirmation.")
        elif match.evidence == MatchEvidence.PDF:
            st.caption("Compared handwriting across the PDF.")
    elif match.uncertain:
        st.warning("Uncertain match")
    else:
        st.info("Choose a writer to save this handwriting as a reference.")


def show_profile_approval(file: UploadFile, writer: Writer, pages: tuple[int, ...], *, entire_pdf: bool):
    scope = "PDF" if entire_pdf or (file.page_count == 1 and file.filename.lower().endswith(".pdf")) else (
        "image" if file.page_count == 1 else "page"
    )
    key = f"profile_approval_{file.file_hash}_{writer.id}_{pages}"
    if entire_pdf:
        st.caption(f"Handwriting to add from this PDF: pages {format_pages(pages)}.")
    approved = st.checkbox(f"I confirm this handwriting was written by {writer.name}.", key=key)
    st.button(f"Add {scope} to profile", type="primary", disabled=not approved,
              key=f"add_{key}", on_click=save_approved_upload, args=(file, writer, pages, key))


def show_page_writer_assignments(assignments: list[tuple[int, tuple[str, ...]]], number_pages: set[int], *,
                                 single_writer: bool):
    writer_names = tuple(dict.fromkeys(name for _, names in assignments for name in names if name != PRINT_OUTPUT_LABEL))
    first_page_by_name = {}
    different_pages = False
    for page_number, page_names in assignments:
        for name in page_names:
            if name == PRINT_OUTPUT_LABEL:
                continue
            if any(other != name and first_page != page_number
                   for other, first_page in first_page_by_name.items()):
                different_pages = True
            first_page_by_name.setdefault(name, page_number)
    if different_pages:
        st.warning(f"Different pages appear to be written by different people. Writers: {', '.join(writer_names)}.")
    for page_number, page_names in assignments:
        if len(page_names) > 1:
            st.warning(f"Page {page_number} may contain more than one writer: {', '.join(page_names)}.")
    if single_writer:
        assignments = [(page, names) for page, names in assignments if names == (PRINT_OUTPUT_LABEL,) or page in number_pages]
    if assignments:
        with st.container(border=True):
            st.markdown("### Page labels" if single_writer else "### Writers by page")
            for page_number, page_names in assignments:
                label = ", ".join(page_names) if not single_writer or page_names == (PRINT_OUTPUT_LABEL,) else ""
                if page_number in number_pages:
                    label = f"{label} · {NUMERIC_PAGE_LABEL}" if label else NUMERIC_PAGE_LABEL
                st.text(f"Page {page_number}: {label or 'Name needed'}")


def show_result(upload: Upload, file: UploadFile, check: Check, page_number: int, multiple: bool,
                document_checks: dict[int, Check | str] | None = None, *, show_pdf_summary: bool = False,
                same_writer_confirmed: bool = False):
    document_pending = same_writer_confirmed and document_checks is None
    with st.container(border=True, key="results"):
        st.subheader(f"Results for page {page_number}" if multiple else "Results", anchor=False)
        matching_failed = False
        storage_error = None
        document_writer = None
        document_conflict = False
        document_match = PageMatch()
        match = PageMatch()
        references = []
        writers = []
        output_hashes = frozenset()
        checked_pages = document_checks or st.session_state.get("checked_pages", {})
        try:
            store = sample_store(DATA_DIR)
            references = store.references()
            output_hashes = store.output_reference_hashes()
            handwritten_hashes = store.handwritten_page_hashes()
            check = apply_handwriting_label(check, handwritten_hashes)
            checked_pages = {number: apply_handwriting_label(checked, handwritten_hashes) if not isinstance(checked, str) else checked
                             for number, checked in checked_pages.items()}
            writers = store.registered_writers()
            settings = load_match_settings()
            match = match_page(check, references, settings, upload, output_hashes)
            if document_checks:
                document_checks = checked_pages
                document_match, document_conflict = pdf_match(
                    document_checks, references, settings, output_hashes, same_writer_confirmed=same_writer_confirmed,
                )
                document_writer = document_match.writer
        except StorageError as error:
            LOGGER.exception("Unable to load or compare saved handwriting samples")
            storage_error = str(error)
            matching_failed = True
        except (OSError, ValueError, sqlite3.Error):
            LOGGER.exception("Unable to load or compare saved handwriting samples")
            matching_failed = True
        result = check.analysis
        output_page = is_print_output(check, output_hashes)
        number_page = result.predominantly_numeric and not output_page
        if number_page:
            st.info(NUMERIC_PAGE_LABEL)
        page_languages = checked_page_languages(checked_pages)
        pdf_warning = pdf_profile_warning(file, checked_pages, document_conflict or bool(match.mixed_writers))
        if document_match.confirmed_pdf and not pdf_warning:
            _, independent_conflict = pdf_match(checked_pages, references, settings, output_hashes)
            pdf_warning = pdf_profile_warning(file, checked_pages, independent_conflict)
        all_read = len(page_languages) == file.page_count
        uniform_languages = (all_read and len({labels for labels in page_languages.values() if labels}) == 1
                             and not any(checked_pages[page].analysis.languages.uncertain_devanagari for page in page_languages))
        known_languages = next((labels for labels in page_languages.values() if labels), ())
        languages, writer = st.columns(2, gap="medium")
        show_languages = multiple or not (output_page or match.suggested_writer or document_match.suggested_writer)
        with languages, st.expander("Detected languages", expanded=show_languages), st.container(key="language_result"):
            if multiple and uniform_languages:
                if all(page_languages.values()):
                    st.caption("All pages")
                else:
                    st.caption("Pages with a detected language")
                language_labels(known_languages, "Detected languages")
            elif multiple and len(checked_pages) > 1:
                items = []
                for page, checked in sorted(checked_pages.items()):
                    if isinstance(checked, str):
                        label = "Could not check this page"
                    else:
                        labels = page_languages[page]
                        if checked.analysis.languages.uncertain_devanagari:
                            labels = (*labels, "Devanagari (language uncertain)")
                        label = ", ".join(labels) or "Language not identified"
                    items.append(f"<li>Page {page}: {escape(label)}</li>")
                st.html(f'<ul class="language-labels" aria-label="Languages by page">{"".join(items)}</ul>')
            elif result.languages.languages:
                language_labels(result.languages.languages, "Detected languages")
                language_share_bar(result.languages.language_percentages)
            if check.language_notice:
                st.info(check.language_notice)
            if result.languages.uncertain_devanagari:
                st.info("Devanagari detected. There isn’t enough sentence context to identify the language.")
            if not result.languages.languages and not result.languages.uncertain_devanagari and not check.language_notice:
                st.info("No language could be identified confidently from this page.")
            elif result.languages.has_unread_regions and result.languages.languages:
                st.caption("Some regions could not be read confidently.")
        with writer, st.container(key="writer_result"):
            if st.session_state.get("output_examples_status"):
                st.success(st.session_state.output_examples_status)
            if st.session_state.get("output_examples_error"):
                st.error(st.session_state.output_examples_error)
            if st.session_state.get("profile_save_status"):
                st.success(st.session_state.profile_save_status)
            if st.session_state.get("profile_save_error"):
                st.error(st.session_state.profile_save_error)
            if output_page:
                st.info(PRINT_OUTPUT_LABEL)
            elif result.writer_skip and not match.writer and not pdf_warning:
                if result.reference_review_regions:
                    st.info("Verify the handwriting and writer before saving this page.")
                else:
                    st.info(result.writer_skip)
            if matching_failed:
                st.error(storage_error or "Writer matching could not finish. Try checking the page again.")
                return
            single_pdf_name = None
            different_pdf_writers = False
            if multiple:
                assignments = upload_page_writer_assignments(
                    file, checked_pages, references, settings, output_hashes, None if pdf_warning else document_writer,
                    confirmed_pdf=document_match.confirmed_pdf and not pdf_warning,
                )
                names = {
                    name for _, page_names in assignments for name in page_names
                    if name != PRINT_OUTPUT_LABEL
                }
                different_pdf_writers = len(names) > 1
                if show_pdf_summary and assignments:
                    handwriting = [page_names for _, page_names in assignments if page_names != (PRINT_OUTPUT_LABEL,)]
                    if all_read and len(names) == 1 and all(handwriting) and not pdf_warning:
                        single_pdf_name = next(iter(names))
                    number_pages = {page for page, checked in checked_pages.items() if not isinstance(checked, str)
                                    and checked.analysis.predominantly_numeric and not is_print_output(checked, output_hashes)}
                    show_page_writer_assignments(assignments, number_pages, single_writer=single_pdf_name is not None)
            if pdf_warning or different_pdf_writers:
                confirmed_page = match.evidence == MatchEvidence.CONFIRMED
                if ((confirmed_page and not different_pdf_writers)
                        or (not show_pdf_summary and (match.suggested_writer or match.mixed_writers))):
                    show_writer_result(page_number, match, store)
                st.warning(pdf_warning or pdf_profile_warning(file, checked_pages, different_pdf_writers))
                if ((not confirmed_page or different_pdf_writers) and not output_page and not match.mixed_writers
                        and eligible_reference(check, output_hashes)
                        and all(number in checked_pages and not isinstance(checked_pages[number], str)
                                for number in range(1, file.page_count + 1))):
                    with st.expander("Save this page to a writer profile"):
                        writer_form(upload, result, page_number, file, writers, identified=False)
                return
            visible_pdf_match = document_match if show_pdf_summary else PageMatch()
            if output_page:
                output_writer_name = single_pdf_name
                if output_writer_name is None and visible_pdf_match.suggested_writer:
                    output_writer_name = visible_pdf_match.suggested_writer.name
                if output_writer_name:
                    st.markdown("### Writer for handwritten pages")
                    show_writer_name(output_writer_name)
                with st.expander("Page label"):
                    st.button("Mark this page as handwriting", on_click=mark_current_page_handwritten,
                              args=(file, page_number))
                return
            if (result.retry and match.writer is None and not result.has_handwritten_numbers
                    and (not result.style or (visible_pdf_match.writer is None and not document_pending))):
                if single_pdf_name:
                    st.markdown("### Writer for handwritten pages")
                    show_writer_name(single_pdf_name)
                st.warning(result.retry)
                return
            if match.mixed_writers and not visible_pdf_match.confirmed_pdf:
                show_writer_result(page_number, match, store)
                return
            entire_pdf = bool(document_checks and visible_pdf_match.suggested_writer)
            scoped_checks = document_checks if entire_pdf else {page_number: check}
            displayed_match = visible_pdf_match if entire_pdf else match
            if show_pdf_summary and document_checks and references and not visible_pdf_match.suggested_writer:
                st.warning("No confident writer match across this PDF.")
            if result.writer_skip and not match.writer and not visible_pdf_match.confirmed_pdf:
                regions = result.reference_review_regions
                if regions:
                    suggested = match.suggested_writer
                    if suggested:
                        show_writer_result(page_number, match, store)
                    label = "Verify writer" if suggested else "Enter writer name"
                    with st.expander(label):
                        reviewed = confirmed_handwriting(result)
                        writer_form(upload, reviewed, page_number, file, writers, identified=False, manual_review=True)
                return

            show_writer_result(page_number, displayed_match, store)
            suggested = displayed_match.suggested_writer
            can_save_page = eligible_reference(check, output_hashes) and match.evidence != MatchEvidence.CONFIRMED
            if suggested:
                saved_hashes = {reference.file_hash for reference in references if reference.writer_id == suggested.id}
                pages = tuple(number for number, checked in sorted(scoped_checks.items())
                              if eligible_reference(
                                  replace(checked, analysis=confirmed_handwriting(checked.analysis))
                                  if same_writer_confirmed and not isinstance(checked, str) else checked, output_hashes
                              ))
                new_pages = any(scoped_checks[number].file_hash not in saved_hashes for number in pages)
                if new_pages and (entire_pdf or can_save_page):
                    show_profile_approval(file, suggested, pages, entire_pdf=entire_pdf)
                    if can_save_page:
                        label = "Choose a different writer for this PDF" if same_writer_confirmed else "Choose a different writer for this page"
                        with st.expander(label):
                            writer_form(upload, result, page_number, file, writers, identified=True)
                elif match.writer and match.evidence == MatchEvidence.CONFIRMED:
                    show_uploaded_files(store, suggested)
            elif can_save_page:
                st.button("Enter writer name", on_click=open_writer_prompt)
                if not st.session_state.get("writer_prompt_dismissed"):
                    writer_name_dialog(upload, result, page_number, file, writers)


def main():
    st.set_page_config(
        page_title="Handwriting Recognition and Writer Identifier",
        page_icon=":material/history_edu:",
        layout="wide",
    )
    st.html(STYLESHEET)
    show_header("Handwriting Recognition and Writer Identifier",
                "Find the languages and likely writers in handwritten images and PDFs.",
                supported_languages=True)

    if st.session_state.get("page_check_version") != PAGE_CHECK_VERSION:
        for key in ("checked_pages", "saved_pages", "preview", "preview_page", "preview_error", "checking", "check_scope"):
            st.session_state.pop(key, None)
        st.session_state.page_check_version = PAGE_CHECK_VERSION

    checking = st.session_state.get("checking")
    with st.container(key="page_workspace"), st.container(border=True, key="upload_panel"):
        file = st.file_uploader(
            "Upload a handwritten page or PDF",
            type=UPLOAD_TYPES,
            max_upload_size=MAX_UPLOAD_MB,
            disabled=bool(checking),
            key="page_file",
            on_change=change_upload,
        )
        st.caption(f"Files over {UPLOAD_COMPRESSION_MB} MB compress automatically.")
        if file is not None:
            previous = st.session_state.get("document")
            changed = file.file_id != st.session_state.get("document_id")
            # Streamlit can keep an upload from an older copy of the Python module.
            stale = previous is not None and not isinstance(previous, (Upload, PdfUpload))
            missing_document = previous is None and "upload_error" not in st.session_state
            if changed:
                change_upload()
                checking = None
                st.session_state.document_id = file.file_id
            if changed or stale or missing_document:
                try:
                    st.session_state.document = load_panel_upload(file.name, file.getvalue())
                except UploadError as error:
                    st.session_state.pop("document", None)
                    st.session_state.upload_error = str(error)
        document = st.session_state.get("document") if file is not None else None
        if st.session_state.get("upload_error"):
            st.error(st.session_state.upload_error)
        if document is not None:
            show_upload_compression(file.name, len(file.getvalue()), document.compressed_contents)
        multiple = isinstance(document, PdfUpload) and document.page_count > 1
        single_pdf_writer = False
        page_number = 1
        if multiple:
            st.session_state["pdf_page"] = normalize_pdf_page(
                st.session_state.get("pdf_page", 1), document.page_count,
            )
            page_number = st.number_input(
                "PDF page", min_value=1, max_value=document.page_count, step=1,
                key="pdf_page", disabled=bool(checking), on_change=clear_writer_form,
            )
            single_pdf_writer = st.checkbox("All pages are by the same writer", key="single_pdf_writer", disabled=bool(checking))
        upload = preview_page(document, page_number) if document is not None else None
        with st.container(key="page_actions"):
            if multiple:
                selected_action, batch_action = st.columns(2, gap="small")
            else:
                selected_action, batch_action = st.container(), None
            with selected_action:
                st.button("Check page", type="primary", width="stretch",
                          on_click=start_check, args=("selected",),
                          disabled=bool(checking) or upload is None)
            if batch_action is not None:
                with batch_action:
                    st.button("Check all pages", width="stretch", on_click=start_check, args=("all",),
                              disabled=bool(checking))
        if multiple:
            processed = len(st.session_state.get("checked_pages", {}))
            st.progress(processed / document.page_count)
            st.caption(f"{processed} of {document.page_count} pages processed.")
            if document.page_count <= PAGE_PICKER_LIMIT:
                if st.session_state.get("pdf_page_picker") != page_number:
                    st.session_state.pdf_page_picker = page_number
                checked = st.session_state.get("checked_pages", {})
                st.pills("Jump to page", range(1, document.page_count + 1), key="pdf_page_picker",
                         format_func=lambda page: f"✓ {page}" if page in checked else str(page),
                         disabled=bool(checking), on_change=select_pdf_page)
        progress_area = st.container()

    if document is None:
        return
    file_details = UploadFile(document.file_hash, Path(file.name).name, document.page_count if isinstance(document, PdfUpload) else 1)
    if checking:
        with progress_area:
            try:
                if checking == "all":
                    run_checks(
                        document,
                        page_number,
                        upload,
                        all_pages=True,
                    )
                else:
                    with st.spinner("Checking your page…", show_time=True):
                        run_checks(document, page_number, upload, all_pages=False)
            finally:
                st.session_state.pop("checking", None)
            st.session_state.check_scope = checking
            st.rerun()

    checked = st.session_state.get("checked_pages", {})
    check = checked.get(page_number)
    if isinstance(check, str):
        if check != st.session_state.get("preview_error"):
            st.error(check)
    elif upload and check:
        all_pages_checked = multiple and all(number in checked for number in range(1, document.page_count + 1))
        document_checks = checked if all_pages_checked else None
        show_result(upload, file_details, check, page_number, multiple, document_checks,
                    show_pdf_summary=multiple and st.session_state.get("check_scope") == "all",
                    same_writer_confirmed=single_pdf_writer)


if __name__ == "__main__":
    main()
