"""MongoDB and GridFS storage for confirmed handwriting references."""

import json
import logging
import sqlite3
from collections import defaultdict
from collections.abc import Callable, Iterable
from contextlib import closing
from datetime import datetime, timezone
from functools import wraps
from io import BytesIO
from pathlib import Path
from typing import TypeVar
from uuid import uuid4

from gridfs import GridFSBucket
from gridfs.errors import NoFile
from pymongo import ASCENDING, MongoClient
from pymongo.errors import DuplicateKeyError, PyMongoError

from .config import MODEL_VERSION, PREVIOUS_MODEL_VERSIONS
from .language_detection import LanguageResult
from .pipeline import Analysis
from .preprocessing import Upload, pdf_page_hash
from .storage import (
    ConfirmWriter, DuplicatePage, MatchEvidence, OutputReference, SavedSample, UploadFile, UploadMatch, Writer,
    WriterUpload, normalize_name,
)
from .writer_matching import Reference, Style

LOGGER = logging.getLogger(__name__)
T = TypeVar("T")


class StorageError(RuntimeError):
    """A storage backend could not complete an operation."""


def mongo_operation(function: Callable[..., T]) -> Callable[..., T]:
    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except PyMongoError as error:
            raise StorageError("MongoDB operation failed. Check the local MongoDB service and database permissions.") from error

    return wrapped


def timestamp(value: str | datetime | None = None) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed
    return datetime.now(timezone.utc)


class MongoSampleStore:
    def __init__(self, uri: str, database_name: str = "writer_identifier", *, client=None):
        if not uri and client is None:
            raise StorageError("Set the MONGODB_URI environment variable to connect to MongoDB.")
        try:
            self.client = client or MongoClient(
                uri,
                appname="HandwritingCheck",
                connectTimeoutMS=10_000,
                serverSelectionTimeoutMS=10_000,
            )
            self.database = self.client[database_name]
            self.files = GridFSBucket(self.database, bucket_name="handwriting_files")
            self.writers = self.database["writers"]
            self.samples = self.database["writer_samples"]
            self.uploaded_files = self.database["uploaded_files"]
            self.uploaded_pages = self.database["uploaded_pages"]
            self.output_samples = self.database["output_samples"]
            self.handwritten_pages = self.database["handwritten_pages"]
            self.client.admin.command("ping")
            self._ensure_indexes()
        except PyMongoError as error:
            if getattr(self, "client", None) is not None:
                self.client.close()
            raise StorageError(
                "Could not connect to MongoDB. Check that the local service is running and verify MONGODB_URI."
            ) from error

    def _ensure_indexes(self):
        self.writers.create_index([("name_key", ASCENDING)], unique=True)
        self.samples.create_index([("file_hash", ASCENDING)], unique=True)
        self.samples.create_index([("model_version", ASCENDING), ("created_at", ASCENDING)])
        self.uploaded_pages.create_index([("writer_id", ASCENDING), ("file_hash", ASCENDING)])
        self.uploaded_pages.create_index(
            [("file_hash", ASCENDING), ("page_number", ASCENDING), ("writer_id", ASCENDING)],
            unique=True,
        )

    def close(self):
        self.client.close()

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

    def _store_file(self, contents: bytes, filename: str, content_type: str, metadata: dict) -> object:
        with self.files.open_upload_stream(
            filename, metadata={"contentType": content_type, **metadata},
        ) as stream:
            stream.write(contents)
            return stream._id

    def _read_file(self, file_id: object) -> bytes:
        try:
            with self.files.open_download_stream(file_id) as stream:
                return stream.read()
        except NoFile as error:
            raise StorageError("A file referenced by a saved sample is missing from GridFS.") from error

    def _delete_file(self, file_id: object):
        self.database["handwriting_files.chunks"].delete_many({"files_id": file_id})
        self.database["handwriting_files.files"].delete_one({"_id": file_id})

    def _ensure_upload(self, source: UploadFile, original_pdf: bytes | None = None):
        upload_metadata = {
            "filename": source.filename,
            "page_count": source.page_count,
            "recorded_at": timestamp(),
        }
        try:
            result = self.uploaded_files.update_one(
                {"_id": source.file_hash},
                {"$setOnInsert": upload_metadata},
                upsert=True,
            )
        except DuplicateKeyError:
            self.uploaded_files.update_one(
                {"_id": source.file_hash},
                {"$setOnInsert": upload_metadata},
            )
            result = None
        created_record = result is not None and result.upserted_id is not None
        new_pdf_id = None
        if original_pdf is not None:
            record = self.uploaded_files.find_one({"_id": source.file_hash})
            if not record.get("original_pdf_file_id"):
                new_pdf_id = self._store_file(
                    original_pdf,
                    source.filename,
                    "application/pdf",
                    {"kind": "original_pdf", "file_hash": source.file_hash},
                )
                try:
                    updated = self.uploaded_files.update_one(
                        {"_id": source.file_hash, "original_pdf_file_id": {"$exists": False}},
                        {"$set": {"original_pdf_file_id": new_pdf_id}},
                    )
                except BaseException:
                    try:
                        self._delete_file(new_pdf_id)
                    except PyMongoError:
                        LOGGER.exception("Could not clean up an unreferenced original PDF")
                    raise
                if updated.modified_count == 0:
                    self._delete_file(new_pdf_id)
                    new_pdf_id = None
        return created_record, new_pdf_id

    def _write_upload_matches(
        self,
        source: UploadFile,
        by_page: dict[int, set[tuple[str, MatchEvidence]]],
    ):
        self.uploaded_files.update_one(
            {"_id": source.file_hash},
            {"$setOnInsert": {
                "filename": source.filename,
                "page_count": source.page_count,
                "recorded_at": timestamp(),
            }},
            upsert=True,
        )
        for page_number, proposed in by_page.items():
            page_hash = pdf_page_hash(source.file_hash, source.page_count, page_number)
            if self.output_samples.find_one({"_id": page_hash}):
                continue
            strength = max(value for _, value in proposed)
            selected = {
                writer_id for writer_id, evidence in proposed
                if evidence == strength
            }
            existing_docs = list(self.uploaded_pages.find({
                "file_hash": source.file_hash,
                "page_number": page_number,
            }))
            existing = {
                (item["writer_id"], MatchEvidence(item["evidence"]))
                for item in existing_docs
            }
            if selected == existing:
                continue
            if any(evidence > strength for _, evidence in existing):
                continue
            self.uploaded_pages.delete_many({
                "file_hash": source.file_hash,
                "page_number": page_number,
            })
            for writer_id in selected:
                document = {
                    "_id": f"{source.file_hash}:{page_number}:{writer_id}",
                    "file_hash": source.file_hash,
                    "page_number": page_number,
                    "writer_id": writer_id,
                    "evidence": int(strength),
                }
                self.uploaded_pages.update_one(
                    {"_id": document["_id"]},
                    {"$set": {
                        key: value for key, value in document.items()
                        if key != "_id"
                    }},
                    upsert=True,
                )

    @mongo_operation
    def references(self) -> list[Reference]:
        output_hashes = self.output_reference_hashes()
        query = {"model_version": {"$in": [MODEL_VERSION, *PREVIOUS_MODEL_VERSIONS]}}
        if output_hashes:
            query["file_hash"] = {"$nin": list(output_hashes)}
        rows = self.samples.find(query).sort([("created_at", ASCENDING), ("_id", ASCENDING)])
        references = []
        for sample in rows:
            writer = self.writers.find_one({"_id": sample["writer_id"]})
            if writer is None:
                raise StorageError("A saved sample refers to a missing writer profile.")
            image = self._read_file(sample["image_file_id"])
            try:
                from PIL import Image
                from .preprocessing import page_fingerprint

                with Image.open(BytesIO(image)) as page:
                    fingerprint = page_fingerprint(page)
            except (OSError, ValueError):
                fingerprint = None
            references.append(Reference(
                writer["_id"],
                writer["display_name"],
                json.loads(sample["features_json"]),
                sample["file_hash"],
                fingerprint,
            ))
        return references

    @mongo_operation
    def registered_writers(self) -> list[Writer]:
        return [
            Writer(item["_id"], item["display_name"])
            for item in self.writers.find({}, {"display_name": 1}).sort("name_key", ASCENDING)
        ]

    @mongo_operation
    def languages_for_writer(self, writer_id: str) -> tuple[str, ...]:
        languages = []
        for sample in self.samples.find({"writer_id": writer_id}).sort(
            [("created_at", ASCENDING), ("_id", ASCENDING)]
        ):
            metadata = json.loads(sample["languages_json"])
            detected = metadata.get("detected") if isinstance(metadata, dict) else None
            if not isinstance(detected, list) or not all(isinstance(language, str) for language in detected):
                raise ValueError("A saved writer sample has invalid language metadata.")
            languages.extend(detected)
        return tuple(dict.fromkeys(languages))

    @mongo_operation
    def output_references(self) -> list[OutputReference]:
        return [
            OutputReference(
                item["_id"],
                item["filename"],
                item["page_number"],
                None,
                item["text"],
                self._read_file(item["image_file_id"]),
            )
            for item in self.output_samples.find({}).sort([("created_at", ASCENDING), ("_id", ASCENDING)])
        ]

    @mongo_operation
    def output_reference_hashes(self) -> set[str]:
        return set(self.output_samples.distinct("_id"))

    @mongo_operation
    def handwritten_page_hashes(self) -> set[str]:
        return set(self.handwritten_pages.distinct("_id"))

    @mongo_operation
    def original_pdf(self, file_hash: str) -> bytes | None:
        file_record = self.uploaded_files.find_one({"_id": file_hash})
        if file_record is None or not file_record.get("original_pdf_file_id"):
            return None
        return self._read_file(file_record["original_pdf_file_id"])

    @mongo_operation
    def uploads_for_writer(self, writer_id: str, *, confirmed_only: bool = False) -> list[WriterUpload]:
        query = {"writer_id": writer_id}
        if confirmed_only:
            query["evidence"] = int(MatchEvidence.CONFIRMED)
        records: dict[str, tuple[str, int, list[int]]] = {}
        pages = self.uploaded_pages.find(query).sort(
            [("file_hash", ASCENDING), ("page_number", ASCENDING)]
        )
        for page in pages:
            file_record = self.uploaded_files.find_one({"_id": page["file_hash"]})
            if file_record is None:
                raise StorageError("A saved upload page refers to a missing upload record.")
            records.setdefault(
                page["file_hash"],
                (file_record["filename"], file_record["page_count"], []),
            )[2].append(page["page_number"])
        return [
            WriterUpload(filename, count, tuple(pages), file_hash)
            for file_hash, (filename, count, pages) in records.items()
        ]

    @mongo_operation
    def mark_handwritten(self, source: UploadFile, pages: tuple[int, ...]) -> None:
        if any(not 1 <= page <= source.page_count for page in pages):
            raise ValueError("Choose a valid PDF page.")
        for page_number in pages:
            file_hash = pdf_page_hash(source.file_hash, source.page_count, page_number)
            self.handwritten_pages.update_one(
                {"_id": file_hash},
                {"$setOnInsert": {"created_at": timestamp()}},
                upsert=True,
            )
            output = self.output_samples.find_one_and_delete({"_id": file_hash})
            if output:
                self._delete_file(output["image_file_id"])
            sample = self.samples.find_one({"file_hash": file_hash})
            if sample:
                self._write_upload_matches(
                    source,
                    {page_number: {(sample["writer_id"], MatchEvidence.CONFIRMED)}},
                )

    @mongo_operation
    def save_output_reference(
        self,
        upload: Upload,
        source: UploadFile,
        page_number: int,
        text: str,
        *,
        replace_writer: bool = False,
    ) -> bool:
        if not 1 <= page_number <= source.page_count:
            raise ValueError("The output example must belong to a valid page in the uploaded file.")
        if upload.file_hash != pdf_page_hash(source.file_hash, source.page_count, page_number):
            raise ValueError("The output example must belong to the uploaded file.")
        if self.output_samples.find_one({"_id": upload.file_hash}):
            return False
        if not replace_writer and self.samples.find_one({"file_hash": upload.file_hash}):
            raise ValueError("This page is already saved as a writer sample and cannot be an output example.")
        image_buffer = BytesIO()
        upload.image.save(image_buffer, format="PNG")
        image_id = self._store_file(
            image_buffer.getvalue(),
            f"{uuid4().hex}.png",
            "image/png",
            {"kind": "output_page", "file_hash": upload.file_hash},
        )
        try:
            self._ensure_upload(source)
            self.output_samples.insert_one({
                "_id": upload.file_hash,
                "filename": source.filename,
                "page_number": page_number,
                "image_file_id": image_id,
                "text": text,
                "created_at": timestamp(),
            })
            self.handwritten_pages.delete_one({"_id": upload.file_hash})
            self.uploaded_pages.delete_many({
                "file_hash": source.file_hash,
                "page_number": page_number,
            })
        except DuplicateKeyError:
            if self.output_samples.find_one({"_id": upload.file_hash}):
                self._delete_file(image_id)
                return False
            raise
        except BaseException:
            try:
                self.output_samples.delete_one({
                    "_id": upload.file_hash,
                    "image_file_id": image_id,
                })
            except PyMongoError:
                LOGGER.exception("Could not roll back an incomplete output reference")
            try:
                self._delete_file(image_id)
            except PyMongoError:
                LOGGER.exception("Could not clean up an unreferenced output image")
            raise
        return True

    @mongo_operation
    def record_upload(
        self,
        file: UploadFile,
        matches: list[UploadMatch],
        *,
        replace_file_matches: bool = False,
    ) -> None:
        if not matches and not replace_file_matches:
            return
        if any(not 1 <= match.page_number <= file.page_count for match in matches):
            raise ValueError("Upload matches must refer to valid pages.")
        self._ensure_upload(file)
        if replace_file_matches:
            self.uploaded_pages.delete_many({
                "file_hash": file.file_hash,
                "evidence": {"$ne": int(MatchEvidence.CONFIRMED)},
            })
        by_page: dict[int, set[tuple[str, MatchEvidence]]] = defaultdict(set)
        for match in matches:
            by_page[match.page_number].add((match.writer_id, match.evidence))
        if by_page:
            self._write_upload_matches(file, by_page)

    @mongo_operation
    def refresh_references(self, analyze: Callable[[Upload], Analysis]) -> None:
        old_versions = [version for version in PREVIOUS_MODEL_VERSIONS if version != MODEL_VERSION]
        uploads = self.uploaded_files.find({"filename": {"$regex": r"\.pdf$", "$options": "i"}})
        pdf_hashes = set()
        for file_record in uploads:
            pages = self.uploaded_pages.find({
                "file_hash": file_record["_id"],
                "evidence": int(MatchEvidence.CONFIRMED),
            })
            pdf_hashes.update(
                pdf_page_hash(file_record["_id"], file_record["page_count"], page["page_number"])
                for page in pages
            )
        for sample in self.samples.find({
            "model_version": {"$in": old_versions},
            "file_hash": {"$nin": list(self.output_reference_hashes())},
        }):
            try:
                from PIL import Image

                with Image.open(BytesIO(self._read_file(sample["image_file_id"]))) as image:
                    result = analyze(Upload(
                        image.convert("RGB"),
                        sample["file_hash"],
                        is_pdf=sample["file_hash"] in pdf_hashes,
                    ))
                if result.retry or sum(map(len, result.style.values())) < 3:
                    continue
                languages_json, features_json = self.sample_metadata(result.languages, result.style)
                self.samples.update_one(
                    {"_id": sample["_id"], "model_version": sample["model_version"]},
                    {"$set": {
                        "languages_json": languages_json,
                        "features_json": features_json,
                        "model_version": MODEL_VERSION,
                    }},
                )
            except (OSError, ValueError, RuntimeError, StorageError):
                LOGGER.exception("Could not refresh the features for a reference page")

    @mongo_operation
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
        result = self.save_pages(
            [(page_number, upload, language, style)],
            display_name,
            confirmed_id,
            source,
            single_writer=single_writer,
            original_pdf=original_pdf,
        )
        return result[page_number]

    @mongo_operation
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
            pages,
            writer.name,
            writer.id,
            source,
            single_writer=single_writer,
            original_pdf=original_pdf,
        )

    @mongo_operation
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
        name, name_key = normalize_name(display_name)
        page_list = list(pages)
        saved: dict[int, SavedSample] = {}
        new_sample_ids: list[str] = []
        new_file_ids: list[object] = []
        created_writer_id = None
        created_upload_record = False
        new_pdf_file_id = None
        try:
            seen_pages: set[int] = set()
            if single_writer and source:
                for page in self.uploaded_pages.find({
                    "file_hash": source.file_hash,
                    "evidence": int(MatchEvidence.CONFIRMED),
                }):
                    associated_writer = self.writers.find_one({"_id": page["writer_id"]})
                    if associated_writer and associated_writer["name_key"] != name_key:
                        raise ValueError(
                            "Different writers are associated with this PDF. Profile saving is disabled."
                        )

            for number, upload, _, style in page_list:
                if sum(map(len, style.values())) < 3:
                    raise ValueError("Add more handwriting before saving this page.")
                if number in seen_pages or (
                    source and (
                        not 1 <= number <= source.page_count
                        or upload.file_hash != pdf_page_hash(source.file_hash, source.page_count, number)
                    )
                ):
                    raise ValueError("The saved page must belong to the uploaded file.")
                seen_pages.add(number)
                if self.output_samples.find_one({"_id": upload.file_hash}):
                    raise ValueError("This page is labeled as output.")
                duplicate = self.samples.find_one({"file_hash": upload.file_hash})
                if duplicate:
                    duplicate_writer = self.writers.find_one({"_id": duplicate["writer_id"]})
                    if duplicate_writer is None:
                        raise StorageError("A saved sample refers to a missing writer profile.")
                    if duplicate_writer["name_key"] != name_key or (
                        confirmed_id and duplicate_writer["_id"] != confirmed_id
                    ):
                        raise DuplicatePage("This page is already saved under a different writer name.")
                    saved[number] = SavedSample(
                        Writer(duplicate_writer["_id"], duplicate_writer["display_name"]),
                        already_saved=True,
                    )

            writer_doc = self.writers.find_one({"name_key": name_key})
            if confirmed_id is not None and (
                writer_doc is None or writer_doc["_id"] != confirmed_id
            ):
                raise ValueError("This writer profile changed. Select the writer again before adding a sample.")
            if writer_doc and confirmed_id is None and len(saved) != len(page_list):
                raise ConfirmWriter(Writer(writer_doc["_id"], writer_doc["display_name"]))

            writer = (
                Writer(writer_doc["_id"], writer_doc["display_name"])
                if writer_doc
                else Writer(uuid4().hex, name)
            )
            if not writer_doc and len(saved) != len(page_list):
                try:
                    self.writers.insert_one({
                        "_id": writer.id,
                        "display_name": writer.name,
                        "name_key": name_key,
                        "created_at": timestamp(),
                    })
                except DuplicateKeyError:
                    existing = self.writers.find_one({"name_key": name_key})
                    if existing:
                        raise ConfirmWriter(Writer(existing["_id"], existing["display_name"]))
                    raise
                created_writer_id = writer.id

            for number, upload, language, style in page_list:
                if number in saved:
                    continue
                sample_id = uuid4().hex
                png = BytesIO()
                upload.image.save(png, format="PNG")
                file_id = self._store_file(
                    png.getvalue(),
                    f"{sample_id}.png",
                    "image/png",
                    {"kind": "writer_sample", "file_hash": upload.file_hash, "writer_id": writer.id},
                )
                new_file_ids.append(file_id)
                languages_json, features_json = self.sample_metadata(language, style)
                sample_document = {
                    "_id": sample_id,
                    "writer_id": writer.id,
                    "image_file_id": file_id,
                    "file_hash": upload.file_hash,
                    "languages_json": languages_json,
                    "features_json": features_json,
                    "model_version": MODEL_VERSION,
                    "created_at": timestamp(),
                }
                try:
                    self.samples.insert_one(sample_document)
                except DuplicateKeyError:
                    self._delete_file(file_id)
                    new_file_ids.remove(file_id)
                    duplicate = self.samples.find_one({"file_hash": upload.file_hash})
                    if duplicate:
                        duplicate_writer = self.writers.find_one({"_id": duplicate["writer_id"]})
                        if duplicate_writer and duplicate_writer["name_key"] == name_key:
                            saved[number] = SavedSample(
                                Writer(duplicate_writer["_id"], duplicate_writer["display_name"]),
                                already_saved=True,
                            )
                            continue
                        raise DuplicatePage("This page is already saved under a different writer name.")
                    raise
                new_sample_ids.append(sample_id)
                saved[number] = SavedSample(writer, already_saved=False)

            if source and saved:
                created_upload_record, original_pdf_file_id = self._ensure_upload(source, original_pdf)
                if original_pdf_file_id:
                    new_pdf_file_id = original_pdf_file_id
                    new_file_ids.append(original_pdf_file_id)
                self.uploaded_pages.delete_many({
                    "file_hash": source.file_hash,
                    "page_number": {"$in": list(saved)},
                    "evidence": {"$ne": int(MatchEvidence.CONFIRMED)},
                })
                self._write_upload_matches(source, {
                    number: {(sample.writer.id, MatchEvidence.CONFIRMED)}
                    for number, sample in saved.items()
                })
            return saved
        except BaseException:
            if new_pdf_file_id and source:
                try:
                    self.uploaded_files.update_one(
                        {"_id": source.file_hash, "original_pdf_file_id": new_pdf_file_id},
                        {"$unset": {"original_pdf_file_id": ""}},
                    )
                except PyMongoError:
                    LOGGER.exception("Could not remove a failed original PDF reference")
            if new_sample_ids:
                try:
                    self.samples.delete_many({"_id": {"$in": new_sample_ids}})
                except PyMongoError:
                    LOGGER.exception("Could not roll back MongoDB writer sample documents")
            for file_id in new_file_ids:
                try:
                    self._delete_file(file_id)
                except PyMongoError:
                    LOGGER.exception("Could not roll back a GridFS file")
            if created_upload_record and source:
                try:
                    self.uploaded_files.delete_one({"_id": source.file_hash})
                except PyMongoError:
                    LOGGER.exception("Could not remove an incomplete upload record")
            if created_writer_id:
                try:
                    if not self.samples.find_one({"writer_id": created_writer_id}):
                        self.writers.delete_one({"_id": created_writer_id})
                except PyMongoError:
                    LOGGER.exception("Could not remove an incomplete writer profile")
            raise

    @mongo_operation
    def migrate_from_sqlite(self, data_dir: Path) -> dict[str, int]:
        database_path = data_dir / "handwriting.sqlite3"
        if not database_path.is_file():
            raise FileNotFoundError(f"SQLite database not found: {database_path}")
        source_uri = database_path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(source_uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            self._migrate_rows(db, data_dir)
        return self.migration_counts

    def _migrate_rows(self, db: sqlite3.Connection, data_dir: Path):
        counts = defaultdict(int)

        def table_rows(name: str):
            exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,),
            ).fetchone()
            return list(db.execute(f"SELECT * FROM {name}")) if exists else []

        def add(collection, document, *, unique_key=None):
            if collection.find_one({"_id": document["_id"]}):
                counts[f"{collection.name}_skipped"] += 1
                return False
            if unique_key and collection.find_one(unique_key):
                counts[f"{collection.name}_skipped"] += 1
                return False
            collection.insert_one(document)
            counts[f"{collection.name}_migrated"] += 1
            return True

        writer_ids = {}
        for row in table_rows("writers"):
            writer = self.writers.find_one({"_id": row["id"]})
            if writer is None:
                writer = self.writers.find_one({"name_key": row["name_key"]})
            if writer is None:
                document = {
                    "_id": row["id"],
                    "display_name": row["display_name"],
                    "name_key": row["name_key"],
                    "created_at": timestamp(row["created_at"]),
                }
                add(self.writers, document, unique_key={"name_key": row["name_key"]})
                writer = self.writers.find_one({"_id": row["id"]})
                if writer is None:
                    writer = self.writers.find_one({"name_key": row["name_key"]})
            else:
                counts["writers_skipped"] += 1
            if writer is None:
                raise StorageError(f"Could not migrate writer profile {row['display_name']!r}.")
            writer_ids[row["id"]] = writer["_id"]

        for row in table_rows("uploaded_files"):
            if self.uploaded_files.find_one({"_id": row["file_hash"]}):
                counts["uploaded_files_skipped"] += 1
                continue
            document = {
                "_id": row["file_hash"],
                "filename": row["filename"],
                "page_count": row["page_count"],
                "recorded_at": timestamp(row["recorded_at"]),
            }
            if "original_pdf_path" in row.keys() and row["original_pdf_path"]:
                original_path = data_dir / Path(row["original_pdf_path"])
                document["original_pdf_file_id"] = self._store_file(
                    original_path.read_bytes(),
                    row["filename"],
                    "application/pdf",
                    {"kind": "original_pdf", "file_hash": row["file_hash"]},
                )
            try:
                inserted = add(self.uploaded_files, document)
                if not inserted and document.get("original_pdf_file_id"):
                    self._delete_file(document["original_pdf_file_id"])
            except BaseException:
                if document.get("original_pdf_file_id"):
                    self._delete_file(document["original_pdf_file_id"])
                raise

        for row in table_rows("samples"):
            writer_id = writer_ids.get(row["writer_id"], row["writer_id"])
            if not self.writers.find_one({"_id": writer_id}):
                raise StorageError("A local sample refers to a missing writer profile.")
            existing = self.samples.find_one({"_id": row["id"]}) or self.samples.find_one(
                {"file_hash": row["file_hash"]}
            )
            if existing:
                counts["writer_samples_skipped"] += 1
                if not self.writers.find_one({"_id": existing.get("writer_id")}):
                    self.samples.update_one({"_id": existing["_id"]}, {"$set": {"writer_id": writer_id}})
                    counts["writer_samples_relinked"] += 1
                continue
            image_path = data_dir / Path(row["image_path"])
            file_id = self._store_file(
                image_path.read_bytes(),
                image_path.name,
                "image/png",
                {"kind": "writer_sample", "file_hash": row["file_hash"], "writer_id": writer_id},
            )
            try:
                add(self.samples, {
                    "_id": row["id"],
                    "writer_id": writer_id,
                    "image_file_id": file_id,
                    "file_hash": row["file_hash"],
                    "languages_json": row["languages_json"],
                    "features_json": row["features_json"],
                    "model_version": row["model_version"],
                    "created_at": timestamp(row["created_at"]),
                }, unique_key={"file_hash": row["file_hash"]})
            except BaseException:
                self._delete_file(file_id)
                raise

        for row in table_rows("uploaded_pages"):
            writer_id = writer_ids.get(row["writer_id"], row["writer_id"])
            if not self.writers.find_one({"_id": writer_id}):
                raise StorageError("A local upload page refers to a missing writer profile.")
            document = {
                "_id": f"{row['file_hash']}:{row['page_number']}:{writer_id}",
                "file_hash": row["file_hash"],
                "page_number": row["page_number"],
                "writer_id": writer_id,
                "evidence": row["evidence"],
            }
            legacy_id = f"{row['file_hash']}:{row['page_number']}:{row['writer_id']}"
            legacy = self.uploaded_pages.find_one({"_id": legacy_id})
            if legacy_id != document["_id"] and legacy and not self.writers.find_one(
                {"_id": legacy.get("writer_id")}
            ):
                self.uploaded_pages.delete_one({"_id": legacy_id})
            add(self.uploaded_pages, document)

        for row in table_rows("handwritten_pages"):
            add(self.handwritten_pages, {"_id": row["file_hash"]})

        for row in table_rows("output_samples"):
            if self.output_samples.find_one({"_id": row["file_hash"]}):
                counts["output_samples_skipped"] += 1
                continue
            image_path = data_dir / Path(row["image_path"])
            file_id = self._store_file(
                image_path.read_bytes(),
                image_path.name,
                "image/png",
                {"kind": "output_page", "file_hash": row["file_hash"]},
            )
            try:
                add(self.output_samples, {
                    "_id": row["file_hash"],
                    "filename": row["filename"],
                    "page_number": row["page_number"],
                    "image_file_id": file_id,
                    "text": row["text"],
                    "created_at": timestamp(row["created_at"]),
                })
            except BaseException:
                self._delete_file(file_id)
                raise
        self.migration_counts = dict(counts)
