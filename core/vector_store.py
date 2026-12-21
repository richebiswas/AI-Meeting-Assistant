"""ChromaDB vector store with configurable overlapping chunks, timestamp & speaker
metadata, per-meeting namespaces, and metadata-filtered semantic retrieval.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.diarizer import apply_speaker_names, format_timestamp

CHROMA_DIR = os.getenv("CHROMA_DIR", "vector_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "meeting_transcripts")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

_embeddings_cache = None


def get_embeddings():
    global _embeddings_cache
    if _embeddings_cache is None:
        from langchain_huggingface import HuggingFaceEmbeddings

        _embeddings_cache = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
    return _embeddings_cache


def parse_timestamped_lines(transcript: str) -> List[dict]:
    """Parse '[MM:SS] Speaker X: text' lines into segment dictionaries if formatted that way."""
    pattern = re.compile(
        r"^\[(\d{1,2}:\d{2}(?::\d{2})?)\]\s+([^:]+):\s*(.+)$"
    )
    segments: List[dict] = []
    for idx, raw_line in enumerate(transcript.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        match = pattern.match(line)
        if not match:
            continue
        ts_str, speaker, text = match.groups()
        parts = [int(p) for p in ts_str.split(":")]
        if len(parts) == 2:
            sec = parts[0] * 60 + parts[1]
        else:
            sec = parts[0] * 3600 + parts[1] * 60 + parts[2]
        segments.append(
            {
                "segment_index": idx,
                "start": float(sec),
                "end": float(sec + 5),
                "timestamp": ts_str,
                "end_timestamp": format_timestamp(sec + 5),
                "speaker_id": speaker.strip(),
                "speaker": speaker.strip(),
                "text": text.strip(),
            }
        )
    return segments


def chunk_segments(
    segments: List[dict],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    meeting_id: str = "default",
    meeting_title: str = "",
    speaker_map: Optional[Dict[str, str]] = None,
) -> List[Document]:
    """Group timestamped speaker segments into overlapping chunks while preserving
    start/end timestamps and speaker metadata."""
    resolved = apply_speaker_names(segments, speaker_map)
    if not resolved:
        return []

    chunk_size = max(100, int(chunk_size))
    chunk_overlap = max(0, min(int(chunk_overlap), chunk_size // 2))

    # Build atomic formatted lines with their time/speaker span
    atomic_items: List[dict] = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    for seg in resolved:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        ts = seg.get("timestamp") or format_timestamp(float(seg.get("start", 0.0)))
        end_ts = seg.get("end_timestamp") or format_timestamp(float(seg.get("end", 0.0)))
        speaker = seg.get("speaker", "Speaker 1")
        speaker_id = seg.get("speaker_id", speaker)
        start_sec = float(seg.get("start", 0.0))
        end_sec = float(seg.get("end", start_sec))
        formatted = f"[{ts}] {speaker}: {text}"

        if len(formatted) <= chunk_size:
            atomic_items.append(
                {
                    "line": formatted,
                    "start": start_sec,
                    "end": end_sec,
                    "timestamp": ts,
                    "end_timestamp": end_ts,
                    "speaker_id": speaker_id,
                    "speaker": speaker,
                }
            )
        else:
            for sub in splitter.split_text(text):
                atomic_items.append(
                    {
                        "line": f"[{ts}] {speaker}: {sub}",
                        "start": start_sec,
                        "end": end_sec,
                        "timestamp": ts,
                        "end_timestamp": end_ts,
                        "speaker_id": speaker_id,
                        "speaker": speaker,
                    }
                )

    if not atomic_items:
        return []

    docs: List[Document] = []
    i = 0
    chunk_idx = 0
    n = len(atomic_items)

    while i < n:
        buf: List[dict] = []
        buf_len = 0
        j = i

        while j < n:
            item_len = len(atomic_items[j]["line"]) + (1 if buf else 0)
            if buf and buf_len + item_len > chunk_size:
                break
            buf.append(atomic_items[j])
            buf_len += item_len
            j += 1

        content = "\n".join(x["line"] for x in buf)
        start_sec = min(x["start"] for x in buf)
        end_sec = max(x["end"] for x in buf)
        speakers_ordered: List[str] = []
        speaker_ids_ordered: List[str] = []
        for x in buf:
            if x["speaker"] not in speakers_ordered:
                speakers_ordered.append(x["speaker"])
            if x["speaker_id"] not in speaker_ids_ordered:
                speaker_ids_ordered.append(x["speaker_id"])

        all_speaker_tokens = list(dict.fromkeys(speakers_ordered + speaker_ids_ordered))
        speakers_csv = "|" + "|".join(all_speaker_tokens) + "|"

        docs.append(
            Document(
                page_content=content,
                metadata={
                    "meeting_id": str(meeting_id),
                    "meeting_title": str(meeting_title or ""),
                    "chunk_index": chunk_idx,
                    "chunk_id": f"{meeting_id}_chunk_{chunk_idx}",
                    "start_sec": float(start_sec),
                    "end_sec": float(end_sec),
                    "timestamp": buf[0]["timestamp"],
                    "end_timestamp": buf[-1]["end_timestamp"],
                    "speaker": speakers_ordered[0],
                    "speaker_id": speaker_ids_ordered[0],
                    "speakers": ", ".join(speakers_ordered),
                    "speakers_csv": speakers_csv,
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                },
            )
        )
        chunk_idx += 1

        if j >= n:
            break

        # Step backwards from j to retain ~chunk_overlap characters of trailing segments
        if chunk_overlap > 0 and len(buf) > 1:
            overlap_chars = 0
            next_i = j
            for k in range(len(buf) - 1, 0, -1):
                overlap_chars += len(buf[k]["line"]) + 1
                next_i = i + k
                if overlap_chars >= chunk_overlap:
                    break
            i = max(i + 1, next_i)
        else:
            i = j

    return docs


def chunk_transcript(
    transcript: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    meeting_id: str = "default",
    meeting_title: str = "",
    segments: Optional[List[dict]] = None,
    speaker_map: Optional[Dict[str, str]] = None,
) -> List[Document]:
    """Create Document chunks with configurable size/overlap and timestamp metadata."""
    seg_list = segments if segments else parse_timestamped_lines(transcript)
    if seg_list:
        return chunk_segments(
            seg_list,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            meeting_id=meeting_id,
            meeting_title=meeting_title,
            speaker_map=speaker_map,
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max(100, int(chunk_size)),
        chunk_overlap=max(0, min(int(chunk_overlap), max(100, int(chunk_size)) // 2)),
    )
    raw_chunks = splitter.split_text(transcript or "")
    return [
        Document(
            page_content=chunk,
            metadata={
                "meeting_id": str(meeting_id),
                "meeting_title": str(meeting_title or ""),
                "chunk_index": i,
                "chunk_id": f"{meeting_id}_chunk_{i}",
                "start_sec": 0.0,
                "end_sec": 0.0,
                "timestamp": "00:00",
                "end_timestamp": "00:00",
                "speaker": "Speaker 1",
                "speaker_id": "Speaker 1",
                "speakers": "Speaker 1",
                "speakers_csv": "|Speaker 1|",
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
            },
        )
        for i, chunk in enumerate(raw_chunks)
    ]


def delete_meeting_vectors(
    meeting_id: str,
    persist_directory: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Remove existing embeddings for a given meeting_id to avoid duplicates on re-index."""
    try:
        vs = load_vector_store(persist_directory=persist_directory, collection_name=collection_name)
        existing = vs.get(where={"meeting_id": str(meeting_id)})
        ids = existing.get("ids") or []
        if ids:
            vs.delete(ids=ids)
    except Exception:
        pass


def build_vector_store(
    transcript: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    meeting_id: str = "default",
    meeting_title: str = "",
    segments: Optional[List[dict]] = None,
    speaker_map: Optional[Dict[str, str]] = None,
    persist_directory: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    return_metadata: bool = False,
) -> Any:
    """Build or update a Chroma vector store for a meeting transcript."""
    print(f"Building vector store (meeting_id={meeting_id}, chunk_size={chunk_size}, overlap={chunk_overlap})...")
    docs = chunk_transcript(
        transcript=transcript,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        meeting_id=meeting_id,
        meeting_title=meeting_title,
        segments=segments,
        speaker_map=speaker_map,
    )

    delete_meeting_vectors(
        meeting_id=meeting_id,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )

    embeddings = get_embeddings()
    if not docs:
        vs = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=persist_directory,
            collection_metadata={"hnsw:space": "cosine"},
        )
        refs = {
            "collection_name": collection_name,
            "persist_directory": persist_directory,
            "embedding_model": EMBEDDING_MODEL,
            "meeting_id": str(meeting_id),
            "chunk_ids": [],
            "chunk_count": 0,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        }
        return (vs, refs) if return_metadata else vs

    ids = [doc.metadata["chunk_id"] for doc in docs]
    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        ids=ids,
        collection_name=collection_name,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"},
    )

    refs = {
        "collection_name": collection_name,
        "persist_directory": persist_directory,
        "embedding_model": EMBEDDING_MODEL,
        "meeting_id": str(meeting_id),
        "chunk_ids": ids,
        "chunk_count": len(ids),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }
    return (vector_store, refs) if return_metadata else vector_store


def load_vector_store(
    persist_directory: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> Chroma:
    embeddings = get_embeddings()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_where_filter(
    meeting_id: Optional[str] = None,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> Optional[dict]:
    """Construct a ChromaDB-compatible metadata filter dictionary."""
    clauses: List[dict] = []
    if meeting_id:
        clauses.append({"meeting_id": str(meeting_id)})
    if start_sec is not None:
        clauses.append({"end_sec": {"$gte": float(start_sec)}})
    if end_sec is not None:
        clauses.append({"start_sec": {"$lte": float(end_sec)}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def search_documents(
    vector_store: Chroma,
    query: str,
    k: int = 12,
    meeting_id: Optional[str] = None,
    speaker: Optional[str] = None,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> List[Tuple[Document, float]]:
    """Run metadata-filtered semantic retrieval returning (Document, relevance_score) pairs."""
    where_filter = build_where_filter(
        meeting_id=meeting_id,
        start_sec=start_sec,
        end_sec=end_sec,
    )
    fetch_k = max(k * 3, 24) if speaker else k

    try:
        raw_results = vector_store.similarity_search_with_score(
            query,
            k=fetch_k,
            filter=where_filter,
        )
        # Detect collection distance metric (cosine vs L2) and convert to [0, 1] similarity
        space = "l2"
        try:
            meta = getattr(vector_store._collection, "metadata", None) or {}
            space = str(meta.get("hnsw:space", "l2")).lower()
        except Exception:
            pass

        results: List[Tuple[Document, float]] = []
        for doc, dist in raw_results:
            d = float(dist)
            if space == "cosine":
                sim = max(0.0, min(1.0, 1.0 - d))
            elif space == "ip":
                sim = max(0.0, min(1.0, d))
            else:
                # For unit-normalized embeddings (all-MiniLM-L6-v2), squared L2 = 2 * (1 - cos_sim)
                sim = max(0.0, min(1.0, 1.0 - (d / 2.0)))
            results.append((doc, sim))
    except Exception:
        # Fallback if collection is empty or filter returns fewer docs than fetch_k
        try:
            docs = vector_store.similarity_search(query, k=fetch_k, filter=where_filter)
            results = [(d, 0.5) for d in docs]
        except Exception:
            return []

    if speaker:
        target = speaker.strip().lower()
        filtered: List[Tuple[Document, float]] = []
        for doc, score in results:
            meta = doc.metadata or {}
            speakers_csv = str(meta.get("speakers_csv", "")).lower()
            primary_spk = str(meta.get("speaker", "")).lower()
            primary_id = str(meta.get("speaker_id", "")).lower()
            if (
                f"|{target}|" in speakers_csv
                or target == primary_spk
                or target == primary_id
                or target in doc.page_content.lower()
            ):
                filtered.append((doc, float(score)))
        results = filtered[:k]
    else:
        results = [(d, float(s)) for d, s in results[:k]]

    return results


def get_retriever(
    vector_store: Chroma,
    k: int = 4,
    meeting_id: Optional[str] = None,
):
    search_kwargs: Dict[str, Any] = {"k": k}
    if meeting_id:
        search_kwargs["filter"] = {"meeting_id": str(meeting_id)}
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs=search_kwargs,
    )
