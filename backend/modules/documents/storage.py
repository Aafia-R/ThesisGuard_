"""
Where document files live on disk, and safe cleanup of orphaned files.

Layout:
    storage/theses/<upload uuid>.pdf                          uploaded PDFs
    storage/processed/<user_id>/<document_id>-<upload uuid>/  processing output
        <generation id>/  manifest.json, pages/, images/

Why the upload uuid is part of the folder name:
SQLite may REUSE a document id after the newest document is deleted. If the
folder were named only by id, a processing run for a deleted document could
write into, or clean up, the folder of a new document with the same id.
The upload uuid (from stored_filename) is never reused, so every document,
past or present, has its own folder.
"""

import logging
import os
import re
import shutil
import time
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import settings
from backend.modules.documents.models import ThesisDocument


logger = logging.getLogger(__name__)

# Names ThesisGuard itself creates. The sweep never touches anything else.
UPLOAD_NAME = re.compile(r"^[0-9a-f]{32}\.pdf$")
DOCUMENT_FOLDER_NAME = re.compile(r"^\d+-[0-9a-f]{32}$")
LEGACY_DOCUMENT_FOLDER_NAME = re.compile(r"^\d+$")  # before Checkpoint 3.1
USER_FOLDER_NAME = re.compile(r"^\d+$")


def uploads_dir() -> Path:
    return Path(settings.upload_directory)


def processed_dir() -> Path:
    return uploads_dir().parent / "processed"


def storage_key(stored_filename: str) -> str:
    """The never-reused upload uuid, e.g. '3f2a...' from '3f2a....pdf'."""
    return Path(stored_filename).stem


def document_output_root(user_id: int, document_id: int, stored_filename: str) -> Path:
    """Folder holding all processing generations of exactly one document."""
    return (
        processed_dir()
        / str(user_id)
        / f"{document_id}-{storage_key(stored_filename)}"
    )


def legacy_output_root(user_id: int, processed_output_path: str | None) -> Path | None:
    """
    The pre-3.1 folder (processed/<user>/<id>/) a document still points at,
    if any. Used so deleting such a document also removes its old output.
    """
    if not processed_output_path:
        return None

    root = Path(processed_output_path).parent

    if (
        root.parent.resolve() == (processed_dir() / str(user_id)).resolve()
        and LEGACY_DOCUMENT_FOLDER_NAME.match(root.name)
    ):
        return root

    return None


# --- Orphan sweep ---------------------------------------------------------------


def _newest_mtime(path: Path) -> float:
    """Most recent modification time anywhere inside path (or of path itself)."""
    newest = path.stat().st_mtime

    if path.is_dir():
        for current, dirs, files in os.walk(path):
            for name in dirs + files:
                try:
                    newest = max(newest, os.stat(os.path.join(current, name)).st_mtime)
                except OSError:
                    pass

    return newest


def _is_safe_entry(entry: Path, base: Path) -> bool:
    """Only plain files/folders physically inside base; never links or junctions."""
    if entry.is_symlink() or (hasattr(entry, "is_junction") and entry.is_junction()):
        return False

    try:
        return entry.resolve().is_relative_to(base.resolve())
    except OSError:
        return False


def _old_enough(entry: Path, cutoff: float) -> bool:
    try:
        return _newest_mtime(entry) < cutoff
    except OSError:
        return False


def sweep_orphaned_files(db: Session, now: float | None = None) -> dict:
    """
    Delete uploads and processing folders that no database row references.

    Something is deleted only if ALL of these hold:
      - its name matches a pattern ThesisGuard creates;
      - it is directly inside the configured storage directories (no links);
      - no document row references it;
      - nothing inside it changed for ORPHAN_FILE_GRACE_MINUTES (so an
        upload that is still being written, or any other active work, is
        never touched).
    """
    now = time.time() if now is None else now
    cutoff = now - settings.orphan_file_grace_minutes * 60

    rows = db.execute(
        select(
            ThesisDocument.id,
            ThesisDocument.user_id,
            ThesisDocument.stored_filename,
            ThesisDocument.processed_output_path,
        )
    ).all()

    live_uploads = {row.stored_filename for row in rows}
    live_roots = {
        document_output_root(row.user_id, row.id, row.stored_filename).resolve()
        for row in rows
    }
    for row in rows:
        legacy = legacy_output_root(row.user_id, row.processed_output_path)
        if legacy is not None:
            live_roots.add(legacy.resolve())

    removed = {"uploads": 0, "processing_folders": 0}

    uploads = uploads_dir()
    if uploads.is_dir():
        for entry in uploads.iterdir():
            if (
                entry.is_file()
                and UPLOAD_NAME.match(entry.name)
                and entry.name not in live_uploads
                and _is_safe_entry(entry, uploads)
                and _old_enough(entry, cutoff)
            ):
                entry.unlink(missing_ok=True)
                removed["uploads"] += 1

    processed = processed_dir()
    if processed.is_dir():
        for user_folder in processed.iterdir():
            if not (
                user_folder.is_dir()
                and USER_FOLDER_NAME.match(user_folder.name)
                and _is_safe_entry(user_folder, processed)
            ):
                continue

            for entry in user_folder.iterdir():
                if (
                    entry.is_dir()
                    and (
                        DOCUMENT_FOLDER_NAME.match(entry.name)
                        or LEGACY_DOCUMENT_FOLDER_NAME.match(entry.name)
                    )
                    and entry.resolve() not in live_roots
                    and _is_safe_entry(entry, user_folder)
                    and _old_enough(entry, cutoff)
                ):
                    shutil.rmtree(entry, ignore_errors=True)
                    removed["processing_folders"] += 1

    if any(removed.values()):
        logger.warning(
            "Removed orphaned files: %s upload(s), %s processing folder(s).",
            removed["uploads"],
            removed["processing_folders"],
        )

    return removed
