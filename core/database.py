"""Persistent Meeting History & Database Layer (PostgreSQL primary, SQLite fallback).

Stores:
- Meeting ID
- Meeting title
- Upload date
- Transcript & timestamped diarized segments
- Speaker information & custom speaker name mapping
- Structured & text summary
- Action items & 6-part meeting intelligence
- Embedding references (ChromaDB collection, chunk IDs, embedding model)

Supports reopening previous meetings, renaming speakers, and searching across all meetings.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import DateTime, Float, JSON, String, Text, create_engine, or_, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from core.diarizer import apply_speaker_names, segments_to_text
from core.vector_store import (
    CHROMA_DIR,
    COLLECTION_NAME,
    build_vector_store,
    delete_meeting_vectors,
    load_vector_store,
    search_documents,
)

DEFAULT_SQLITE_URL = "sqlite:///meeting_history.db"


class Base(DeclarativeBase):
    pass


class MeetingRecord(Base):
    __tablename__ = "meetings"

    meeting_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False, default="Untitled Meeting")
    upload_date: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    source: Mapped[str] = mapped_column(Text, nullable=False, default="")
    language: Mapped[str] = mapped_column(String(32), nullable=False, default="english")
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    transcript: Mapped[str] = mapped_column(Text, nullable=False, default="")
    transcript_segments: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    speaker_info: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    summary_structured: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    action_items: Mapped[str] = mapped_column(Text, nullable=False, default="")
    intelligence: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    embedding_references: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    def to_dict(self) -> Dict[str, Any]:
        intel = self.intelligence or {}
        spk_info = self.speaker_info or {}
        return {
            "meeting_id": self.meeting_id,
            "title": self.title,
            "upload_date": self.upload_date.isoformat() if self.upload_date else None,
            "source": self.source,
            "language": self.language,
            "duration_seconds": self.duration_seconds,
            "transcript": self.transcript,
            "segments": self.transcript_segments or [],
            "speaker_info": spk_info,
            "speakers": spk_info.get("speakers", []),
            "speaker_map": spk_info.get("speaker_map", {}),
            "summary": self.summary,
            "summary_structured": self.summary_structured or {},
            "action_items": self.action_items,
            "key_points": intel.get("key_points", ""),
            "deadlines": intel.get("deadlines", ""),
            "key_decisions": intel.get("decisions", ""),
            "open_questions": intel.get("questions", ""),
            "follow_ups": intel.get("follow_ups", ""),
            "action_items_structured": intel.get("action_items_structured", []),
            "intelligence": intel,
            "embedding_references": self.embedding_references or {},
        }


_engine_cache: Dict[str, Any] = {}


def _resolve_database_url(database_url: Optional[str] = None) -> str:
    url = database_url or os.getenv("DATABASE_URL") or DEFAULT_SQLITE_URL
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+psycopg2://", 1)
    return url


def get_engine(database_url: Optional[str] = None):
    url = _resolve_database_url(database_url)
    if url in _engine_cache:
        return _engine_cache[url]

    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, pool_pre_ping=True, connect_args=connect_args)

    # Test PostgreSQL connectivity; fall back cleanly to SQLite if local Postgres isn't started
    if not url.startswith("sqlite") and os.getenv("ALLOW_SQLITE_FALLBACK", "true").lower() in {"1", "true", "yes"}:
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception as exc:
            print(f"[DB Warning] Could not connect to PostgreSQL ({exc}). Falling back to {DEFAULT_SQLITE_URL}.")
            engine = create_engine(DEFAULT_SQLITE_URL, pool_pre_ping=True, connect_args={"check_same_thread": False})
            url = DEFAULT_SQLITE_URL

    Base.metadata.create_all(engine)
    _engine_cache[url] = engine
    return engine


def get_session(database_url: Optional[str] = None) -> Session:
    engine = get_engine(database_url)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    return SessionLocal()


def get_database_backend(database_url: Optional[str] = None) -> str:
    engine = get_engine(database_url)
    return engine.dialect.name


def init_db(database_url: Optional[str] = None) -> str:
    engine = get_engine(database_url)
    Base.metadata.create_all(engine)
    return engine.dialect.name


def dispose_engines() -> None:
    """Dispose cached SQLAlchemy engines and clear pool connections."""
    for eng in list(_engine_cache.values()):
        try:
            eng.dispose()
        except Exception:
            pass
    _engine_cache.clear()


def save_meeting(
    meeting_data: Dict[str, Any],
    database_url: Optional[str] = None,
) -> str:
    """Insert or update a meeting record and return its meeting_id."""
    meeting_id = str(meeting_data.get("meeting_id") or uuid.uuid4())
    segments = meeting_data.get("segments") or []
    speakers = meeting_data.get("speakers") or []
    speaker_map = meeting_data.get("speaker_map") or {s: s for s in speakers}

    intelligence = meeting_data.get("intelligence") or {
        "key_points": meeting_data.get("key_points", ""),
        "action_items": meeting_data.get("action_items", ""),
        "action_items_structured": meeting_data.get("action_items_structured", []),
        "deadlines": meeting_data.get("deadlines", ""),
        "decisions": meeting_data.get("key_decisions", ""),
        "questions": meeting_data.get("open_questions", ""),
        "follow_ups": meeting_data.get("follow_ups", ""),
    }

    speaker_info = meeting_data.get("speaker_info") or {
        "speakers": speakers,
        "speaker_map": speaker_map,
        "note": "Speaker diarization identifies distinct voices; labels may be renamed to real identities.",
    }

    with get_session(database_url) as session:
        existing = session.get(MeetingRecord, meeting_id)
        if existing is None:
            record = MeetingRecord(
                meeting_id=meeting_id,
                title=str(meeting_data.get("title") or "Untitled Meeting"),
                upload_date=datetime.now(timezone.utc),
                source=str(meeting_data.get("source") or ""),
                language=str(meeting_data.get("language") or "english"),
                duration_seconds=float(meeting_data.get("duration_seconds") or 0.0),
                transcript=str(meeting_data.get("transcript") or ""),
                transcript_segments=segments,
                speaker_info=speaker_info,
                summary=str(meeting_data.get("summary") or ""),
                summary_structured=meeting_data.get("summary_structured") or {},
                action_items=str(meeting_data.get("action_items") or ""),
                intelligence=intelligence,
                embedding_references=meeting_data.get("embedding_references") or {},
            )
            session.add(record)
        else:
            existing.title = str(meeting_data.get("title") or existing.title)
            existing.source = str(meeting_data.get("source") or existing.source)
            existing.language = str(meeting_data.get("language") or existing.language)
            existing.duration_seconds = float(meeting_data.get("duration_seconds") or existing.duration_seconds)
            existing.transcript = str(meeting_data.get("transcript") or existing.transcript)
            existing.transcript_segments = segments or existing.transcript_segments
            existing.speaker_info = speaker_info
            existing.summary = str(meeting_data.get("summary") or existing.summary)
            existing.summary_structured = meeting_data.get("summary_structured") or existing.summary_structured
            existing.action_items = str(meeting_data.get("action_items") or existing.action_items)
            existing.intelligence = intelligence
            existing.embedding_references = meeting_data.get("embedding_references") or existing.embedding_references

        session.commit()
    return meeting_id


def list_meetings(
    limit: int = 50,
    database_url: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """List saved meetings sorted newest-first."""
    with get_session(database_url) as session:
        rows = (
            session.query(MeetingRecord)
            .order_by(MeetingRecord.upload_date.desc())
            .limit(limit)
            .all()
        )
        return [r.to_dict() for r in rows]


def get_meeting(
    meeting_id: str,
    database_url: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Retrieve a single meeting by ID."""
    with get_session(database_url) as session:
        record = session.get(MeetingRecord, str(meeting_id))
        return record.to_dict() if record else None


def rename_meeting_speakers(
    meeting_id: str,
    speaker_map: Dict[str, str],
    reindex_vectors: bool = True,
    database_url: Optional[str] = None,
    persist_directory: Optional[str] = None,
    collection_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Persistently rename speakers (e.g. {'Speaker 1': 'Alice'}) in DB and optionally re-index Chroma."""
    with get_session(database_url) as session:
        record = session.get(MeetingRecord, str(meeting_id))
        if record is None:
            return None

        spk_info = dict(record.speaker_info or {})
        merged_map = dict(spk_info.get("speaker_map") or {})
        for k, v in speaker_map.items():
            merged_map[k] = v.strip() or k

        updated_segments = apply_speaker_names(record.transcript_segments or [], merged_map)
        updated_transcript = segments_to_text(updated_segments, merged_map)

        spk_info["speaker_map"] = merged_map
        record.speaker_info = spk_info
        record.transcript_segments = updated_segments
        record.transcript = updated_transcript

        refs = dict(record.embedding_references or {})
        if reindex_vectors and updated_segments:
            c_dir = persist_directory or refs.get("persist_directory") or CHROMA_DIR
            c_name = collection_name or refs.get("collection_name") or COLLECTION_NAME
            chunk_size = int(refs.get("chunk_size") or 500)
            chunk_overlap = int(refs.get("chunk_overlap") or 50)
            _, new_refs = build_vector_store(
                transcript=updated_transcript,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                meeting_id=str(meeting_id),
                meeting_title=record.title,
                segments=updated_segments,
                speaker_map=merged_map,
                persist_directory=c_dir,
                collection_name=c_name,
                return_metadata=True,
            )
            record.embedding_references = new_refs

        session.commit()
        session.refresh(record)
        return record.to_dict()


def search_meetings(
    query: str,
    speaker: Optional[str] = None,
    limit: int = 10,
    database_url: Optional[str] = None,
    persist_directory: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> Dict[str, Any]:
    """Search across all stored meetings using both SQL keyword matching and
    ChromaDB cross-meeting semantic search."""
    q = (query or "").strip()
    if not q:
        return {"sql_matches": [], "semantic_matches": []}

    with get_session(database_url) as session:
        pattern = f"%{q}%"
        rows = (
            session.query(MeetingRecord)
            .filter(
                or_(
                    MeetingRecord.title.ilike(pattern),
                    MeetingRecord.transcript.ilike(pattern),
                    MeetingRecord.summary.ilike(pattern),
                    MeetingRecord.action_items.ilike(pattern),
                )
            )
            .order_by(MeetingRecord.upload_date.desc())
            .limit(limit)
            .all()
        )
        sql_matches = [
            {
                "meeting_id": r.meeting_id,
                "title": r.title,
                "upload_date": r.upload_date.isoformat() if r.upload_date else None,
                "summary_preview": (r.summary or "")[:240],
            }
            for r in rows
        ]

    semantic_matches: List[Dict[str, Any]] = []
    try:
        vs = load_vector_store(persist_directory=persist_directory, collection_name=collection_name)
        docs_with_scores = search_documents(vs, query=q, k=limit, meeting_id=None, speaker=speaker)
        for doc, score in docs_with_scores:
            meta = doc.metadata or {}
            semantic_matches.append(
                {
                    "meeting_id": meta.get("meeting_id", ""),
                    "meeting_title": meta.get("meeting_title", ""),
                    "timestamp": meta.get("timestamp", "00:00"),
                    "speaker": meta.get("speakers") or meta.get("speaker") or "",
                    "relevance_score": round(float(score), 4),
                    "excerpt": doc.page_content,
                }
            )
    except Exception:
        pass

    return {
        "sql_matches": sql_matches,
        "semantic_matches": semantic_matches,
    }


def delete_meeting(
    meeting_id: str,
    database_url: Optional[str] = None,
    persist_directory: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> bool:
    """Delete a meeting from DB and remove its vectors from ChromaDB."""
    with get_session(database_url) as session:
        record = session.get(MeetingRecord, str(meeting_id))
        if record is None:
            return False
        refs = record.embedding_references or {}
        session.delete(record)
        session.commit()

    delete_meeting_vectors(
        meeting_id=str(meeting_id),
        persist_directory=refs.get("persist_directory", persist_directory),
        collection_name=refs.get("collection_name", collection_name),
    )
    return True
