"""Persist confirmed samples with a unique file hash and an atomic DB write."""

import json
import logging
import os
import re
import sqlite3
import unicodedata
from collections.abc import Callable, Iterable
from contextlib import closing, suppress
from dataclasses import dataclass, field
from enum import IntEnum
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from PIL import Image

from .config import MODEL_VERSION, PREVIOUS_MODEL_VERSIONS
from .language_detection import LanguageResult
from .pipeline import Analysis
from .preprocessing import Upload, page_fingerprint, pdf_page_hash
from .writer_matching import Reference, Style

SCHEMA = """
CREATE TABLE IF NOT EXISTS writers (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    name_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS samples (
    id TEXT PRIMARY KEY,
    writer_id TEXT NOT NULL REFERENCES writers(id),
    image_path TEXT NOT NULL UNIQUE,
    file_hash TEXT NOT NULL UNIQUE,
    languages_json TEXT NOT NULL,
    features_json TEXT NOT NULL,
    model_version TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS samples_by_version ON samples(model_version);
CREATE TABLE IF NOT EXISTS uploaded_files (
    file_hash TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    page_count INTEGER NOT NULL CHECK (page_count > 0),
    recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    original_pdf_path TEXT
);
CREATE TABLE IF NOT EXISTS output_samples (
    file_hash TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    page_number INTEGER NOT NULL CHECK (page_number > 0),
    image_path TEXT NOT NULL UNIQUE,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS handwritten_pages (
    file_hash TEXT PRIMARY KEY
);
"""
UPLOADED_PAGES_SCHEMA = """
CREATE TABLE IF NOT EXISTS uploaded_pages (
    file_hash TEXT NOT NULL REFERENCES uploaded_files(file_hash) ON DELETE CASCADE,
    page_number INTEGER NOT NULL CHECK (page_number > 0),
    writer_id TEXT NOT NULL REFERENCES writers(id) ON DELETE CASCADE,
    evidence INTEGER NOT NULL CHECK (evidence BETWEEN 1 AND 4),
    PRIMARY KEY (file_hash, page_number, writer_id)
);
"""
SAMPLE_NAME = re.compile(r"[0-9a-f]{32}\.(?:png|tmp)")
ORIGINAL_PDF_NAME = re.compile(r"[0-9a-f]{32}\.(?:pdf|tmp)")
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Writer:
    id: str
    name: str


@dataclass(frozen=True)
class SavedSample:
    writer: Writer
    already_saved: bool


@dataclass(frozen=True)
class UploadFile:
    file_hash: str
    filename: str
    page_count: int


class MatchEvidence(IntEnum):
    PDF = 1
    PAGE = 2
    CONFIRMED = 3
    MIXED_PAGE = 4


@dataclass(frozen=True)
class UploadMatch:
    page_number: int
    writer_id: str
    evidence: MatchEvidence


@dataclass(frozen=True)
class WriterUpload:
    filename: str
    page_count: int
    pages: tuple[int, ...]
    file_hash: str | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class OutputReference:
    file_hash: str
    filename: str
    page_number: int
    image_path: Path | None
    text: str
    image_bytes: bytes | None = field(default=None, compare=False, repr=False)


class ConfirmWriter(ValueError):
    def __init__(self, writer: Writer):
        super().__init__("Confirm this is the same writer before adding another sample.")
        self.writer = writer


class DuplicatePage(ValueError):
    pass


def normalize_name(display_name: str) -> tuple[str, str]:
    name = " ".join(unicodedata.normalize("NFKC", display_name).split())
    if not name or len(name) > 80 or not name.isprintable():
        raise ValueError("Enter a writer name or alias between 1 and 80 characters.")
    return name, name.casefold()


@lru_cache(maxsize=256)
def saved_fingerprint(path: Path) -> bytes | None:
    with Image.open(path) as image:
        return page_fingerprint(image)


class SampleStore:
    def __init__(self, root: Path):
        self.database = root / "handwriting.sqlite3"
        self.samples = root / "samples"
        self.output_samples = root / "output_samples"
        self.original_pdfs = root / "original_pdfs"
        self.samples.mkdir(parents=True, exist_ok=True)
        self.output_samples.mkdir(parents=True, exist_ok=True)
        self.original_pdfs.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.executescript(SCHEMA)
            columns = {column[1] for column in db.execute("PRAGMA table_info(uploaded_files)")}
            if "original_pdf_path" not in columns:
                db.execute("ALTER TABLE uploaded_files ADD COLUMN original_pdf_path TEXT")
            db.execute("BEGIN IMMEDIATE")
            columns = db.execute("PRAGMA table_info(uploaded_pages)").fetchall()
            legacy_history = any(column[1] == "writer_id" and not column[5] for column in columns)
            if legacy_history:
                db.execute("ALTER TABLE uploaded_pages RENAME TO uploaded_pages_previous")
            db.execute(UPLOADED_PAGES_SCHEMA)
            if legacy_history:
                db.execute("""INSERT INTO uploaded_pages (file_hash, page_number, writer_id, evidence)
                              SELECT file_hash, page_number, writer_id, evidence FROM uploaded_pages_previous""")
                db.execute("DROP TABLE uploaded_pages_previous")
            db.execute("CREATE INDEX IF NOT EXISTS uploaded_pages_by_writer ON uploaded_pages(writer_id, file_hash)")
            referenced = {Path(row[0]).name for row in db.execute("SELECT image_path FROM samples")}
            # Recover files left by a process interruption before a DB commit.
            for path in self.samples.iterdir():
                if SAMPLE_NAME.fullmatch(path.name) and path.name not in referenced and path.is_file():
                    path.unlink()
            referenced_outputs = {Path(row[0]).name for row in db.execute("SELECT image_path FROM output_samples")}
            for path in self.output_samples.iterdir():
                if SAMPLE_NAME.fullmatch(path.name) and path.name not in referenced_outputs and path.is_file():
                    path.unlink()
            referenced_pdfs = {
                Path(row[0]).name for row in db.execute(
                    "SELECT original_pdf_path FROM uploaded_files WHERE original_pdf_path IS NOT NULL"
                )
            }
            for path in self.original_pdfs.iterdir():
                if ORIGINAL_PDF_NAME.fullmatch(path.name) and path.name not in referenced_pdfs and path.is_file():
                    path.unlink()

    def connect(self):
        db = sqlite3.connect(self.database, timeout=12)
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def references(self) -> list[Reference]:
        versions = (MODEL_VERSION, *PREVIOUS_MODEL_VERSIONS)
        placeholders = ", ".join("?" for _ in versions)
        with closing(self.connect()) as db:
            rows = db.execute(
                f"""SELECT writers.id, writers.display_name, samples.features_json, samples.file_hash, samples.image_path
                   FROM samples JOIN writers ON writers.id = samples.writer_id
                   WHERE samples.model_version IN ({placeholders})
                     AND NOT EXISTS (SELECT 1 FROM output_samples WHERE file_hash = samples.file_hash)
                   ORDER BY samples.created_at, samples.id""",
                versions,
            ).fetchall()
        references = []
        for writer_id, name, style, file_hash, image_path in rows:
            fingerprint = None
            with suppress(OSError, ValueError):
                fingerprint = saved_fingerprint(self.samples / Path(image_path).name)
            references.append(Reference(writer_id, name, json.loads(style), file_hash, fingerprint))
        return references

    def registered_writers(self) -> list[Writer]:
        with closing(self.connect()) as db:
            rows = db.execute("SELECT id, display_name FROM writers ORDER BY name_key").fetchall()
        return [Writer(*row) for row in rows]

    def languages_for_writer(self, writer_id: str) -> tuple[str, ...]:
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT languages_json FROM samples WHERE writer_id = ? ORDER BY created_at, id",
                (writer_id,),
            ).fetchall()
        languages = []
        for (metadata_json,) in rows:
            metadata = json.loads(metadata_json)
            detected = metadata.get("detected") if isinstance(metadata, dict) else None
            if not isinstance(detected, list) or not all(isinstance(language, str) for language in detected):
                raise ValueError("A saved writer sample has invalid language metadata.")
            languages.extend(detected)
        return tuple(dict.fromkeys(languages))

    def output_references(self) -> list[OutputReference]:
        with closing(self.connect()) as db:
            rows = db.execute(
                """SELECT file_hash, filename, page_number, image_path, text
                   FROM output_samples ORDER BY created_at, file_hash"""
            ).fetchall()
        return [
            OutputReference(file_hash, filename, page_number, self.output_samples / Path(image_path).name, text)
            for file_hash, filename, page_number, image_path, text in rows
        ]

    def output_reference_hashes(self) -> set[str]:
        with closing(self.connect()) as db:
            return {row[0] for row in db.execute("SELECT file_hash FROM output_samples")}

    def original_pdf(self, file_hash: str) -> bytes | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT original_pdf_path FROM uploaded_files WHERE file_hash = ?",
                (file_hash,),
            ).fetchone()
        if row is None or row[0] is None:
            return None
        return (self.original_pdfs / Path(row[0]).name).read_bytes()

    def handwritten_page_hashes(self) -> set[str]:
        with closing(self.connect()) as db:
            return {row[0] for row in db.execute("SELECT file_hash FROM handwritten_pages")}

    def mark_handwritten(self, source: UploadFile, pages: tuple[int, ...]) -> None:
        if any(not 1 <= page <= source.page_count for page in pages):
            raise ValueError("Choose a valid page in the uploaded file.")
        hashes = {page: pdf_page_hash(source.file_hash, source.page_count, page) for page in pages}
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.executemany("INSERT OR IGNORE INTO handwritten_pages (file_hash) VALUES (?)",
                           [(file_hash,) for file_hash in hashes.values()])
            db.executemany("DELETE FROM output_samples WHERE file_hash = ?",
                           [(file_hash,) for file_hash in hashes.values()])
            confirmed = {}
            for page, file_hash in hashes.items():
                sample = db.execute("SELECT writer_id FROM samples WHERE file_hash = ?", (file_hash,)).fetchone()
                if sample:
                    confirmed[page] = {(sample[0], MatchEvidence.CONFIRMED)}
            if confirmed:
                self.write_upload_matches(db, source, confirmed)

    def save_output_reference(self, upload: Upload, source: UploadFile, page_number: int, text: str,
                              *, replace_writer: bool = False) -> bool:
        if not 1 <= page_number <= source.page_count:
            raise ValueError("The output example must belong to a valid page in the uploaded file.")
        expected_hash = pdf_page_hash(source.file_hash, source.page_count, page_number)
        if upload.file_hash != expected_hash:
            raise ValueError("The output example must belong to the uploaded file.")
        sample_id = uuid4().hex
        staging = self.output_samples / f"{sample_id}.tmp"
        destination = self.output_samples / f"{sample_id}.png"
        try:
            with closing(self.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT 1 FROM output_samples WHERE file_hash = ?", (upload.file_hash,)).fetchone():
                    return False
                if not replace_writer and db.execute("SELECT 1 FROM samples WHERE file_hash = ?", (upload.file_hash,)).fetchone():
                    raise ValueError("This page is already saved as a writer sample and cannot be an output example.")
                with staging.open("xb") as handle:
                    upload.image.save(handle, format="PNG")
                    handle.flush()
                    os.fsync(handle.fileno())
                staging.replace(destination)
                db.execute(
                    """INSERT INTO output_samples (file_hash, filename, page_number, image_path, text)
                       VALUES (?, ?, ?, ?, ?)""",
                    (upload.file_hash, source.filename, page_number, f"output_samples/{destination.name}", text),
                )
                db.execute("DELETE FROM handwritten_pages WHERE file_hash = ?", (upload.file_hash,))
                db.execute("DELETE FROM uploaded_pages WHERE file_hash = ? AND page_number = ?",
                           (source.file_hash, page_number))
            return True
        except BaseException:
            with suppress(OSError):
                staging.unlink(missing_ok=True)
            if destination.exists():
                with suppress(OSError, sqlite3.Error), closing(self.connect()) as db, db:
                    db.execute("BEGIN IMMEDIATE")
                    committed = db.execute(
                        "SELECT 1 FROM output_samples WHERE file_hash = ?", (upload.file_hash,),
                    ).fetchone()
                    if not committed:
                        destination.unlink(missing_ok=True)
            raise

    def record_upload(self, file: UploadFile, matches: list[UploadMatch], *,
                      replace_file_matches: bool = False) -> None:
        if not matches and not replace_file_matches:
            return
        if any(not 1 <= match.page_number <= file.page_count for match in matches):
            raise ValueError("Upload matches must refer to valid pages.")
        by_page: dict[int, set[tuple[str, MatchEvidence]]] = {}
        for match in matches:
            by_page.setdefault(match.page_number, set()).add((match.writer_id, match.evidence))
        with closing(self.connect()) as db, db:
            if replace_file_matches:
                db.execute("DELETE FROM uploaded_pages WHERE file_hash = ? AND evidence != ?",
                           (file.file_hash, MatchEvidence.CONFIRMED))
            if not matches:
                return
            self.write_upload_matches(db, file, by_page)

    @staticmethod
    def write_upload_matches(db: sqlite3.Connection, file: UploadFile,
                             by_page: dict[int, set[tuple[str, MatchEvidence]]]):
        db.execute(
            """INSERT INTO uploaded_files (file_hash, filename, page_count) VALUES (?, ?, ?)
               ON CONFLICT(file_hash) DO NOTHING""",
            (file.file_hash, file.filename, file.page_count),
        )
        for page_number, proposed in by_page.items():
            page_hash = pdf_page_hash(file.file_hash, file.page_count, page_number)
            if db.execute("SELECT 1 FROM output_samples WHERE file_hash = ?", (page_hash,)).fetchone():
                continue
            evidence = max(strength for _, strength in proposed)
            selected = {(writer, strength) for writer, strength in proposed if strength == evidence}
            key = (file.file_hash, page_number)
            existing = set(db.execute(
                "SELECT writer_id, evidence FROM uploaded_pages WHERE file_hash = ? AND page_number = ?", key,
            ))
            if selected == existing or any(strength > evidence for _, strength in existing):
                continue
            db.execute("DELETE FROM uploaded_pages WHERE file_hash = ? AND page_number = ?", key)
            db.executemany(
                "INSERT INTO uploaded_pages (file_hash, page_number, writer_id, evidence) VALUES (?, ?, ?, ?)",
                [(file.file_hash, page_number, writer, strength) for writer, strength in selected],
            )

    def uploads_for_writer(self, writer_id: str, *, confirmed_only: bool = False) -> list[WriterUpload]:
        with closing(self.connect()) as db:
            rows = db.execute(
                """SELECT files.file_hash, files.filename, files.page_count, pages.page_number
                   FROM uploaded_pages AS pages JOIN uploaded_files AS files USING (file_hash)
                   WHERE pages.writer_id = ? AND (? = 0 OR pages.evidence = ?)
                   ORDER BY files.recorded_at DESC, files.file_hash, pages.page_number""",
                (writer_id, confirmed_only, MatchEvidence.CONFIRMED),
            ).fetchall()
        uploads: dict[str, tuple[str, int, list[int]]] = {}
        for file_hash, filename, page_count, page_number in rows:
            uploads.setdefault(file_hash, (filename, page_count, []))[2].append(page_number)
        return [
            WriterUpload(filename, page_count, tuple(pages), file_hash)
            for file_hash, (filename, page_count, pages) in uploads.items()
        ]

    def refresh_references(self, analyze: Callable[[Upload], Analysis]):
        placeholders = ", ".join("?" for _ in PREVIOUS_MODEL_VERSIONS)
        with closing(self.connect()) as db:
            rows = db.execute(
                f"""SELECT id, image_path, file_hash, model_version FROM samples WHERE model_version IN ({placeholders})
                    AND NOT EXISTS (SELECT 1 FROM output_samples WHERE file_hash = samples.file_hash)""",
                PREVIOUS_MODEL_VERSIONS,
            ).fetchall()
            pdf_pages = {pdf_page_hash(file_hash, count, page) for file_hash, count, page in db.execute(
                """SELECT files.file_hash, files.page_count, pages.page_number FROM uploaded_files AS files
                   JOIN uploaded_pages AS pages USING (file_hash)
                   WHERE lower(files.filename) LIKE '%.pdf' AND pages.evidence = ?""", (MatchEvidence.CONFIRMED,)
            )} if rows else set()
        for sample_id, path, file_hash, version in rows:
            try:
                with Image.open(self.samples / Path(path).name) as image:
                    result = analyze(Upload(image.convert("RGB"), file_hash, is_pdf=file_hash in pdf_pages))
                if result.retry or sum(map(len, result.style.values())) < 3:
                    continue
                languages_json, features_json = self.sample_metadata(result.languages, result.style)
                with closing(self.connect()) as db, db:
                    db.execute(
                        """UPDATE samples SET languages_json = ?, features_json = ?, model_version = ?
                           WHERE id = ? AND model_version = ?""",
                        (languages_json, features_json, MODEL_VERSION, sample_id, version),
                    )
            except (OSError, ValueError, RuntimeError, sqlite3.Error):
                LOGGER.exception("Could not refresh the features for a reference page")

    @staticmethod
    def sample_metadata(language: LanguageResult, style: Style) -> tuple[str, str]:
        return (
            json.dumps({
                "detected": language.languages,
                "uncertain_devanagari": language.uncertain_devanagari,
                "has_unread_regions": language.has_unread_regions,
            }),
            json.dumps(style, separators=(",", ":"), allow_nan=False),
        )

    def save(
        self,
        upload: Upload,
        display_name: str,
        language: LanguageResult,
        style: Style,
        confirmed_id: str | None = None,
        *,
        source: UploadFile | None = None,
        page_number: int = 1,
        single_writer: bool = False,
        original_pdf: bytes | None = None,
    ) -> SavedSample:
        pages = ((page_number, upload, language, style),)
        return self.save_pages(
            pages, display_name, confirmed_id, source,
            single_writer=single_writer, original_pdf=original_pdf,
        )[page_number]

    def save_confirmed_pages(
        self,
        pages: Iterable[tuple[int, Upload, LanguageResult, Style]],
        writer: Writer,
        source: UploadFile,
        *,
        single_writer: bool = False,
        original_pdf: bytes | None = None,
    ) -> dict[int, SavedSample]:
        return self.save_pages(
            pages, writer.name, writer.id, source,
            single_writer=single_writer, original_pdf=original_pdf,
        )

    def save_pages(
        self,
        pages: Iterable[tuple[int, Upload, LanguageResult, Style]],
        display_name: str,
        confirmed_id: str | None,
        source: UploadFile | None,
        *,
        single_writer: bool = False,
        original_pdf: bytes | None = None,
    ) -> dict[int, SavedSample]:
        name, key = normalize_name(display_name)
        files: list[tuple[str, Path, Path]] = []
        pdf_files: list[tuple[Path, Path]] = []
        saved: dict[int, SavedSample] = {}
        try:
            with closing(self.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                if single_writer and source and db.execute(
                    """SELECT 1 FROM uploaded_pages JOIN writers ON writers.id = uploaded_pages.writer_id
                       WHERE file_hash = ? AND evidence = ? AND name_key != ?""",
                    (source.file_hash, MatchEvidence.CONFIRMED, key),
                ).fetchone():
                    raise ValueError("Different writers are associated with this PDF. Profile saving is disabled.")
                writer = None
                for number, upload, language, style in pages:
                    if sum(map(len, style.values())) < 3:
                        raise ValueError("Add more handwriting before saving this page.")
                    if number in saved or (source and (not 1 <= number <= source.page_count
                                              or upload.file_hash != pdf_page_hash(source.file_hash, source.page_count, number))):
                        raise ValueError("The saved page must belong to the uploaded file.")
                    if db.execute("SELECT 1 FROM output_samples WHERE file_hash = ?", (upload.file_hash,)).fetchone():
                        raise ValueError("This page is labeled as output.")
                    duplicate = db.execute(
                        """SELECT writers.id, writers.display_name, writers.name_key
                           FROM samples JOIN writers ON writers.id = samples.writer_id
                           WHERE samples.file_hash = ?""", (upload.file_hash,),
                    ).fetchone()
                    if duplicate:
                        if duplicate[2] != key or (confirmed_id and duplicate[0] != confirmed_id):
                            raise DuplicatePage("This page is already saved under a different writer name.")
                        saved[number] = SavedSample(Writer(*duplicate[:2]), already_saved=True)
                        continue

                    if writer is None:
                        existing = db.execute("SELECT id, display_name FROM writers WHERE name_key = ?", (key,)).fetchone()
                        if confirmed_id is not None and (existing is None or existing[0] != confirmed_id):
                            raise ValueError("This writer profile changed. Select the writer again before adding a sample.")
                        if existing and existing[0] != confirmed_id:
                            raise ConfirmWriter(Writer(*existing))
                        writer = Writer(*existing) if existing else Writer(uuid4().hex, name)
                        if not existing:
                            db.execute("INSERT INTO writers (id, display_name, name_key) VALUES (?, ?, ?)",
                                       (writer.id, writer.name, key))

                    sample_id = uuid4().hex
                    staging = self.samples / f"{sample_id}.tmp"
                    destination = self.samples / f"{sample_id}.png"
                    files.append((sample_id, staging, destination))
                    with staging.open("xb") as handle:
                        upload.image.save(handle, format="PNG")
                        handle.flush()
                        os.fsync(handle.fileno())
                    staging.replace(destination)
                    languages_json, features_json = self.sample_metadata(language, style)
                    db.execute(
                        """INSERT INTO samples
                           (id, writer_id, image_path, file_hash, languages_json, features_json, model_version)
                           VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (sample_id, writer.id, f"samples/{destination.name}", upload.file_hash,
                         languages_json, features_json, MODEL_VERSION),
                    )
                    saved[number] = SavedSample(writer, already_saved=False)

                if source and saved:
                    db.executemany("DELETE FROM uploaded_pages WHERE file_hash = ? AND page_number = ? AND evidence != ?",
                                   [(source.file_hash, number, MatchEvidence.CONFIRMED) for number in saved])
                    self.write_upload_matches(db, source, {
                        number: {(sample.writer.id, MatchEvidence.CONFIRMED)} for number, sample in saved.items()
                    })
                    if original_pdf is not None:
                        existing_pdf = db.execute(
                            "SELECT original_pdf_path FROM uploaded_files WHERE file_hash = ?",
                            (source.file_hash,),
                        ).fetchone()
                        if existing_pdf is not None and existing_pdf[0] is None:
                            pdf_name = f"{uuid4().hex}.pdf"
                            staging = self.original_pdfs / f"{pdf_name[:-4]}.tmp"
                            destination = self.original_pdfs / pdf_name
                            pdf_files.append((staging, destination))
                            with staging.open("xb") as handle:
                                handle.write(original_pdf)
                                handle.flush()
                                os.fsync(handle.fileno())
                            staging.replace(destination)
                            db.execute(
                                "UPDATE uploaded_files SET original_pdf_path = ? WHERE file_hash = ?",
                                (f"original_pdfs/{destination.name}", source.file_hash),
                            )
            return saved
        except BaseException:
            if files:
                with suppress(OSError, sqlite3.Error), closing(self.connect()) as db, db:
                    db.execute("BEGIN IMMEDIATE")
                    for sample_id, staging, destination in files:
                        staging.unlink(missing_ok=True)
                        if not db.execute("SELECT 1 FROM samples WHERE id = ?", (sample_id,)).fetchone():
                            destination.unlink(missing_ok=True)
            if pdf_files:
                with suppress(OSError, sqlite3.Error), closing(self.connect()) as db:
                    for staging, destination in pdf_files:
                        staging.unlink(missing_ok=True)
                        if not db.execute(
                            "SELECT 1 FROM uploaded_files WHERE original_pdf_path = ?",
                            (f"original_pdfs/{destination.name}",),
                        ).fetchone():
                            destination.unlink(missing_ok=True)
            raise
