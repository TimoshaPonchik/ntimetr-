"""Каталог библиотеки экспортов тестов (xlsx + sidecar-meta рядом)."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import current_app

from .core.test_excel_packaging import (
    build_export_snapshot_meta,
    library_basename_for_session,
    parse_session_id_from_library_basename,
    write_sidecar_meta_file,
    write_session_to_library_dir,
)
from .extensions import db
from .models import TestSession


logger = logging.getLogger(__name__)


def library_root() -> Path:
    return Path(current_app.config["TEST_LIBRARY_DIR"]).resolve()


def safe_library_xlsx(filename: str) -> Path | None:
    raw = Path(filename).name
    if not raw.lower().endswith(".xlsx"):
        return None
    root = library_root()
    candidate = (root / raw).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    return candidate


def delete_session_library_artifacts(session_id: int) -> None:
    fname = library_basename_for_session(session_id)
    root = library_root()
    for name in (fname, Path(fname).with_suffix(".meta.json").name):
        p = root / name
        if p.is_file():
            try:
                p.unlink()
            except OSError as exc:
                logger.warning("remove library file %s: %s", p, exc)


def sync_session_library_files(session_id: int) -> None:
    """После утверждения: записать xlsx + meta рядом; обновить поля БД."""
    sess = db.session.get(TestSession, session_id)
    if sess is None or not sess.questions:
        return
    lib = library_root()
    fname = library_basename_for_session(sess.id)
    write_session_to_library_dir(sess, lib)
    path = lib / fname
    meta_obj = build_export_snapshot_meta(session=sess, library_filename=fname)
    sess.export_library_filename = fname
    sess.export_meta_json = json.dumps(meta_obj, ensure_ascii=False)
    write_sidecar_meta_file(sess, path)
    db.session.commit()


def iter_library_catalog() -> list[dict[str, Any]]:
    root = library_root()
    if not root.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for p in sorted(root.glob("*.xlsx"), key=lambda x: x.name.lower()):
        st = p.stat()
        sid = parse_session_id_from_library_basename(p.name)
        entry: dict[str, Any] = {
            "filename": p.name,
            "size_bytes": st.st_size,
            "mtime_iso": datetime.utcfromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M UTC"),
            "session_id_hint": sid,
            "topic": "",
            "question_count": None,
            "meta_source": "",
        }
        if sid is not None:
            sess = db.session.get(TestSession, sid)
            if (
                sess
                and sess.export_library_filename == p.name
                and sess.export_meta_json
            ):
                try:
                    meta = json.loads(sess.export_meta_json)
                    entry["topic"] = meta.get("topic") or ""
                    qc = meta.get("question_count")
                    entry["question_count"] = int(qc) if qc is not None else None
                    entry["meta_source"] = "db"
                except (json.JSONDecodeError, TypeError, ValueError):
                    pass
        if not entry["meta_source"]:
            meta_path = p.with_suffix(".meta.json")
            if meta_path.is_file():
                try:
                    disk_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    entry["topic"] = disk_meta.get("topic") or entry["topic"]
                    qc = disk_meta.get("question_count")
                    if qc is not None:
                        entry["question_count"] = int(qc)
                    entry["meta_source"] = "file"
                except (OSError, json.JSONDecodeError, TypeError, ValueError):
                    pass
        rows.append(entry)
    return rows
