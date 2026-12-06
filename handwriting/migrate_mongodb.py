"""Preview or explicitly migrate the local SQLite store to MongoDB Atlas."""

import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from .config import DATA_DIR
from .mongo_storage import MongoSampleStore


def migration_preview(data_dir: Path) -> dict[str, int]:
    database_path = data_dir / "handwriting.sqlite3"
    if not database_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {database_path}")
    source_uri = database_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(source_uri, uri=True)) as db:
        tables = {
            row[0] for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'",
            )
        }
        counts = {
            table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("writers", "samples", "uploaded_files", "uploaded_pages", "output_samples", "handwritten_pages")
            if table in tables
        }
        if "uploaded_files" in tables:
            columns = {row[1] for row in db.execute("PRAGMA table_info(uploaded_files)")}
            if "original_pdf_path" in columns:
                counts["original_pdfs"] = db.execute(
                    "SELECT COUNT(*) FROM uploaded_files WHERE original_pdf_path IS NOT NULL",
                ).fetchone()[0]
        return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Local SQLite and sample-image directory")
    parser.add_argument("--apply", action="store_true", help="Upload the previewed data to MongoDB Atlas")
    args = parser.parse_args()

    counts = migration_preview(args.data_dir)
    print("Local records found:")
    for collection, count in counts.items():
        print(f"  {collection}: {count}")
    print("Original PDFs are included only when the local database references a saved file.")
    if not args.apply:
        print("Dry run only. Add --apply to upload these records and sample images to Atlas.")
        return

    uri = os.environ.get("MONGODB_URI")
    if not uri:
        parser.error("Set MONGODB_URI privately before using --apply.")
    database_name = os.environ.get("MONGODB_DATABASE", "writer_identifier")
    store = MongoSampleStore(uri, database_name)
    try:
        result = store.migrate_from_sqlite(args.data_dir)
    finally:
        store.close()
    print("Migration finished:")
    for collection, count in sorted(result.items()):
        print(f"  {collection}: {count}")


if __name__ == "__main__":
    main()
