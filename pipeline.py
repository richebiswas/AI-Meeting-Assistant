"""Headless AI Meeting Assistant pipeline orchestrator and CLI entry point."""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, Optional

from dotenv import load_dotenv

load_dotenv()

from core.database import (
    get_database_backend,
    get_meeting,
    init_db,
    list_meetings,
    rename_meeting_speakers,
    save_meeting,
    search_meetings,
)
from core.extractor import extract_all_intelligence
from core.rag_engine import ask_question, build_rag_chain, load_rag_chain
from core.summarize import generate_title, summarize_structured
from core.transcriber import transcribe_all_structured
from utils.audio_processor import process_input


def run_pipeline(
    source: str,
    language: str = "english",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    num_speakers: Optional[int] = None,
    save_to_db: bool = True,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the full meeting intelligence pipeline end-to-end."""
    print("Starting AI Video & Meeting Assistant...")
    total_start = time.perf_counter()
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    chunks = process_input(source)
    timings["audio_processing_s"] = round(time.perf_counter() - t0, 2)

    t1 = time.perf_counter()
    stt = transcribe_all_structured(
        chunks,
        language=language,
        diarize=True,
        num_speakers=num_speakers,
    )
    timings["transcription_diarization_s"] = round(time.perf_counter() - t1, 2)

    transcript = str(stt["transcript"])
    print(f"Diarized transcript preview:\n{transcript[:350]}")

    t2 = time.perf_counter()
    title = generate_title(transcript, api_key=api_key)
    summary_data = summarize_structured(transcript, api_key=api_key)
    timings["summarization_s"] = round(time.perf_counter() - t2, 2)

    t3 = time.perf_counter()
    intelligence = extract_all_intelligence(transcript, api_key=api_key)
    timings["extraction_s"] = round(time.perf_counter() - t3, 2)

    meeting_id = str(uuid.uuid4())
    t4 = time.perf_counter()
    rag_chain, embedding_refs = build_rag_chain(
        transcript=transcript,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        meeting_id=meeting_id,
        meeting_title=title,
        segments=stt["segments"],
        speaker_map=stt["speaker_map"],
        return_refs=True,
        api_key=api_key,
    )
    timings["indexing_s"] = round(time.perf_counter() - t4, 2)
    timings["total_s"] = round(time.perf_counter() - total_start, 2)

    result: Dict[str, Any] = {
        "meeting_id": meeting_id,
        "title": title,
        "source": source,
        "language": language,
        "duration_seconds": stt["duration_seconds"],
        "engine": stt["engine"],
        "transcript": transcript,
        "raw_text": stt["raw_text"],
        "segments": stt["segments"],
        "speakers": stt["speakers"],
        "speaker_map": stt["speaker_map"],
        "summary": summary_data["formatted_markdown"],
        "summary_structured": summary_data,
        "key_points": intelligence["key_points"],
        "action_items": intelligence["action_items"],
        "action_items_structured": intelligence["action_items_structured"],
        "deadlines": intelligence["deadlines"],
        "key_decisions": intelligence["decisions"],
        "open_questions": intelligence["questions"],
        "follow_ups": intelligence["follow_ups"],
        "intelligence": intelligence,
        "embedding_references": embedding_refs,
        "latency": timings,
        "rag_chain": rag_chain,
    }

    if save_to_db:
        init_db()
        save_meeting(result)

    return result


def reopen_meeting(meeting_id: str, api_key: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Load a previously saved meeting from DB and re-attach its RAG session."""
    data = get_meeting(meeting_id)
    if data is None:
        return None
    refs = data.get("embedding_references") or {}
    data["rag_chain"] = load_rag_chain(
        meeting_id=meeting_id,
        persist_directory=refs.get("persist_directory", "vector_db"),
        collection_name=refs.get("collection_name", "meeting_transcripts"),
        api_key=api_key,
    )
    return data


def rename_speakers(
    meeting_id: str,
    speaker_map: Dict[str, str],
    api_key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Rename speakers for a saved meeting and refresh its RAG session."""
    updated = rename_meeting_speakers(meeting_id, speaker_map, reindex_vectors=True)
    if updated is None:
        return None
    refs = updated.get("embedding_references") or {}
    updated["rag_chain"] = load_rag_chain(
        meeting_id=meeting_id,
        persist_directory=refs.get("persist_directory", "vector_db"),
        collection_name=refs.get("collection_name", "meeting_transcripts"),
        api_key=api_key,
    )
    return updated


def search_all_meetings(query: str, speaker: Optional[str] = None, limit: int = 10) -> Dict[str, Any]:
    """Search across all saved meetings (SQL + cross-meeting Chroma semantic search)."""
    return search_meetings(query=query, speaker=speaker, limit=limit)


if __name__ == "__main__":
    backend = init_db()
    print(f"Database backend active: {backend} (set DATABASE_URL for PostgreSQL)")
    print("\n1) Process new meeting\n2) Reopen saved meeting\n3) Search across meetings")
    choice = input("Choose [1/2/3] (default 1): ").strip() or "1"

    active_meeting = None
    if choice == "2":
        saved = list_meetings(limit=10)
        if not saved:
            print("No saved meetings found.")
        else:
            for idx, m in enumerate(saved, start=1):
                print(f"{idx}. [{m['meeting_id'][:8]}] {m['title']} ({m['upload_date']})")
            sel = int(input("Select meeting number: ").strip() or "1") - 1
            active_meeting = reopen_meeting(saved[sel]["meeting_id"])
    elif choice == "3":
        q = input("Cross-meeting search query: ").strip()
        hits = search_all_meetings(q)
        print("\nKeyword matches:", len(hits["sql_matches"]))
        for m in hits["sql_matches"]:
            print(f" - {m['title']} [{m['meeting_id'][:8]}]")
        print("\nSemantic matches:", len(hits["semantic_matches"]))
        for s in hits["semantic_matches"]:
            print(f" - [{s['meeting_title']} @ {s['timestamp']}] {s['speaker']}: {s['excerpt'][:120]}")
    else:
        src = input("Enter YouTube URL or local file path: ").strip()
        lang = input("Language (english/hinglish): ").strip() or "english"
        c_size = int(input("Chunk size (default 500): ").strip() or "500")
        c_overlap = int(input("Chunk overlap (default 50): ").strip() or "50")
        active_meeting = run_pipeline(src, language=lang, chunk_size=c_size, chunk_overlap=c_overlap)

    if active_meeting:
        print("\n" + "=" * 60)
        print(f"Meeting ID: {active_meeting['meeting_id']}")
        print(f"Title: {active_meeting['title']}")
        print(f"Speakers: {', '.join(active_meeting.get('speakers', []))}")
        print(f"\n{active_meeting['summary']}")
        print(f"\nKey Points:\n{active_meeting['key_points']}")
        print(f"\nDeadlines:\n{active_meeting['deadlines']}")
        print(f"\nOpen Questions:\n{active_meeting['open_questions']}")
        print(f"\nFollow-ups:\n{active_meeting['follow_ups']}")
        print("=" * 60)

        rename_opt = input("\nRename speakers? (y/N): ").strip().lower()
        if rename_opt == "y":
            new_map = {}
            for spk in active_meeting.get("speakers", []):
                new_name = input(f"  New name for {spk} (Enter to keep): ").strip()
                if new_name:
                    new_map[spk] = new_name
            if new_map:
                active_meeting = rename_speakers(active_meeting["meeting_id"], new_map)
                print("Speakers updated!")

        print("\nChat with your meeting (type 'exit' to quit; prefix '@Speaker 2:' to filter by speaker)\n")
        rag_chain = active_meeting["rag_chain"]
        while True:
            question = input("You: ").strip()
            if question.lower() in ["exit", "quit", "q"]:
                print("Goodbye!")
                break
            if not question:
                continue
            spk_filter = None
            if question.startswith("@") and ":" in question:
                spk_part, question = question[1:].split(":", 1)
                spk_filter = spk_part.strip()
                question = question.strip()
            details = ask_question(rag_chain, question, speaker=spk_filter, return_details=True)
            trace = details.get("agent_trace") or []
            if trace:
                path_str = " -> ".join(step.get("step", "?") for step in trace)
                print(f"[Agent Trace: {path_str}]")
            print(f"\nAssistant: {details['answer']}")
            if details["citations"]:
                print("Sources:")
                for c in details["citations"]:
                    print(f"  - [{c['timestamp']}] {c['speaker']}: {c['text'].splitlines()[0][:120]}")
            print()
