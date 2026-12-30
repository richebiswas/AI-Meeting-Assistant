"""Unit and integration tests for upgraded AI Meeting Assistant features."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
import wave
from unittest.mock import patch

import numpy as np

os.environ.setdefault("DISABLE_CROSS_ENCODER", "1")

from core.database import (
    delete_meeting,
    dispose_engines,
    get_meeting,
    init_db,
    list_meetings,
    rename_meeting_speakers,
    save_meeting,
    search_meetings,
)
from core.diarizer import (
    apply_speaker_names,
    diarize_segments,
    format_timestamp,
    segments_to_text,
)
from core.extractor import extract_all_intelligence
from core.rag_engine import NO_ANSWER_MESSAGE, MeetingRAGSession, rerank_documents
from core.summarize import format_structured_summary, generate_title, summarize_structured
from core.vector_store import build_vector_store, chunk_segments, search_documents
from eval.metrics import (
    compute_answer_faithfulness,
    compute_citation_accuracy,
    compute_recall_at_k,
    compute_wer,
)


def _create_multi_speaker_wav(path: str, sample_rate: int = 16000) -> None:
    """Synthesize a 12-second 16kHz mono WAV with two distinct harmonic voice profiles."""
    def synth_voice(duration_s: float, f0: float, formant_scale: float) -> np.ndarray:
        t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
        sig = (
            0.5 * np.sin(2 * np.pi * f0 * t)
            + 0.35 * np.sin(2 * np.pi * (f0 * 2.1 * formant_scale) * t)
            + 0.25 * np.sin(2 * np.pi * (f0 * 4.5 * formant_scale) * t)
            + 0.15 * np.sin(2 * np.pi * (f0 * 7.2 * formant_scale) * t)
        )
        # Gentle amplitude modulation like speech syllables
        env = 0.6 + 0.4 * np.sin(2 * np.pi * 3.5 * t)
        return (sig * env * 0.4).astype(np.float32)

    # Alternates: Speaker A (0-3s), Speaker B (3-6s), Speaker A (6-9s), Speaker B (9-12s)
    audio = np.concatenate(
        [
            synth_voice(3.0, f0=115.0, formant_scale=1.0),
            synth_voice(3.0, f0=235.0, formant_scale=1.35),
            synth_voice(3.0, f0=115.0, formant_scale=1.0),
            synth_voice(3.0, f0=235.0, formant_scale=1.35),
        ]
    )
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


class TestDiarization(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="test_diar_")
        self.wav_path = os.path.join(self.tmp_dir, "multi.wav")
        _create_multi_speaker_wav(self.wav_path)

    def tearDown(self):
        dispose_engines()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_diarize_separates_distinct_voices_and_renames(self):
        raw_segments = [
            {"start": 0.2, "end": 2.8, "text": "We need to finish the project by Friday."},
            {"start": 3.2, "end": 5.8, "text": "I will handle the backend."},
            {"start": 6.2, "end": 8.8, "text": "Great, let us sync tomorrow."},
            {"start": 9.2, "end": 11.8, "text": "I will share the API docs."},
        ]
        diarized = diarize_segments(raw_segments, audio_path=self.wav_path)
        self.assertEqual(len(diarized), 4)
        self.assertEqual(diarized[0]["speaker_id"], "Speaker 1")
        # Speaker A segments (0 and 2) should share label; Speaker B segments (1 and 3) should share label
        self.assertEqual(diarized[0]["speaker_id"], diarized[2]["speaker_id"])
        self.assertEqual(diarized[1]["speaker_id"], diarized[3]["speaker_id"])
        self.assertNotEqual(diarized[0]["speaker_id"], diarized[1]["speaker_id"])

        renamed = apply_speaker_names(diarized, {"Speaker 1": "Alice", "Speaker 2": "Bob"})
        formatted = segments_to_text(renamed)
        self.assertIn("Alice:", formatted)
        self.assertIn("Bob:", formatted)
        self.assertEqual(format_timestamp(75), "01:15")


class TestRAGAndDatabase(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="test_rag_db_")
        self.chroma_dir = os.path.join(self.tmp_dir, "chroma")
        self.db_path = os.path.join(self.tmp_dir, "history.db")
        self.db_url = f"sqlite:///{self.db_path}"
        init_db(self.db_url)

    def tearDown(self):
        dispose_engines()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_chunking_metadata_filtering_reranking_and_db_lifecycle(self):
        segments = [
            {"start": 2, "end": 14, "timestamp": "00:02", "speaker_id": "Speaker 1", "speaker": "Speaker 1", "text": "We need to finish the AI project by Friday."},
            {"start": 15, "end": 27, "timestamp": "00:15", "speaker_id": "Speaker 2", "speaker": "Speaker 2", "text": "I will handle the backend API and PostgreSQL database."},
            {"start": 28, "end": 42, "timestamp": "00:28", "speaker_id": "Speaker 3", "speaker": "Speaker 3", "text": "I will complete the frontend dashboard."},
        ]
        docs = chunk_segments(segments, chunk_size=180, chunk_overlap=40, meeting_id="m1", meeting_title="Sprint Sync")
        self.assertGreaterEqual(len(docs), 2)
        self.assertIn("timestamp", docs[0].metadata)
        self.assertIn("speakers_csv", docs[0].metadata)

        transcript = segments_to_text(segments)
        vs, refs = build_vector_store(
            transcript=transcript,
            chunk_size=180,
            chunk_overlap=40,
            meeting_id="m1",
            meeting_title="Sprint Sync",
            segments=segments,
            persist_directory=self.chroma_dir,
            collection_name="test_col",
            return_metadata=True,
        )
        self.assertEqual(refs["chunk_count"], len(docs))

        # Metadata filter by Speaker 2
        candidates = search_documents(vs, "What did Speaker 2 promise to complete?", k=5, meeting_id="m1", speaker="Speaker 2")
        self.assertGreaterEqual(len(candidates), 1)
        self.assertIn("backend API", candidates[0][0].page_content)

        ranked = rerank_documents("What did Speaker 2 promise to complete?", candidates, top_k=2, use_cross_encoder=False)
        self.assertIn("00:15", ranked[0]["document"].metadata["timestamp"])

        # Unrelated question should be gated out cleanly
        session = MeetingRAGSession(vs, meeting_id="m1", min_relevance_score=0.25, use_cross_encoder=False)
        unrelated_res = session.query("What is the boiling point of liquid nitrogen?")
        self.assertFalse(unrelated_res["answered"])
        self.assertEqual(unrelated_res["answer"], NO_ANSWER_MESSAGE)
        self.assertEqual(unrelated_res["citations"], [])

        # Agentic RAG graph: routing, speaker tool call, citation, refusal, and grounding trace
        from core.agentic_rag import AgenticRAGSession

        agentic = AgenticRAGSession(
            vs,
            meeting_id="m1",
            min_relevance_score=0.18,
            use_cross_encoder=False,
            generator_fn=lambda q, ctx, items: f"Speaker 2 will handle the backend API and PostgreSQL database [{items[0]['document'].metadata['timestamp']}].",
        )
        ag_ans = agentic.query("What did Speaker 2 promise to complete?")
        self.assertTrue(ag_ans["answered"])
        self.assertEqual(ag_ans["intent"], "speaker_specific")
        self.assertEqual(ag_ans["hallucination_check"], "grounded")
        trace_steps = [s["step"] for s in ag_ans["agent_trace"]]
        self.assertIn("route_query", trace_steps)
        self.assertIn("retrieve", trace_steps)
        self.assertIn("grade_documents", trace_steps)
        self.assertIn("generate", trace_steps)
        self.assertIn("verify_grounding", trace_steps)

        ag_refuse = agentic.query("What is the capital city of France?")
        self.assertFalse(ag_refuse["answered"])
        self.assertEqual(ag_refuse["intent"], "unrelated")
        self.assertEqual(ag_refuse["answer"], NO_ANSWER_MESSAGE)
        self.assertEqual([s["step"] for s in ag_refuse["agent_trace"]], ["route_query", "refuse"])

        # Save, reopen, rename speakers, search across meetings, and delete
        mid = save_meeting(
            {
                "meeting_id": "m1",
                "title": "Sprint Sync",
                "transcript": transcript,
                "segments": segments,
                "speakers": ["Speaker 1", "Speaker 2", "Speaker 3"],
                "speaker_map": {"Speaker 1": "Speaker 1", "Speaker 2": "Speaker 2", "Speaker 3": "Speaker 3"},
                "summary": "Team discussed backend and frontend tasks.",
                "action_items": "Backend API - Speaker 2 - Friday",
                "embedding_references": refs,
            },
            database_url=self.db_url,
        )
        self.assertEqual(mid, "m1")
        self.assertEqual(len(list_meetings(database_url=self.db_url)), 1)

        reopened = get_meeting("m1", database_url=self.db_url)
        self.assertEqual(reopened["title"], "Sprint Sync")

        renamed = rename_meeting_speakers(
            "m1",
            {"Speaker 2": "Riche"},
            reindex_vectors=True,
            database_url=self.db_url,
            persist_directory=self.chroma_dir,
            collection_name="test_col",
        )
        self.assertIn("Riche:", renamed["transcript"])

        search_res = search_meetings(
            "backend API",
            speaker="Riche",
            database_url=self.db_url,
            persist_directory=self.chroma_dir,
            collection_name="test_col",
        )
        self.assertGreaterEqual(len(search_res["sql_matches"]), 1)
        self.assertGreaterEqual(len(search_res["semantic_matches"]), 1)

        self.assertTrue(
            delete_meeting(
                "m1",
                database_url=self.db_url,
                persist_directory=self.chroma_dir,
                collection_name="test_col",
            )
        )
        self.assertIsNone(get_meeting("m1", database_url=self.db_url))


class TestMetricsAndFormatting(unittest.TestCase):
    def test_wer_and_rag_metrics(self):
        self.assertEqual(compute_wer("hello world", "hello world"), 0.0)
        self.assertAlmostEqual(compute_wer("we need to finish by friday", "we need finish on friday"), 2 / 6, places=3)

        retrieved = [{"start_sec": 12.0, "end_sec": 27.0, "text": "[00:15] Speaker 2: I will handle the backend."}]
        self.assertEqual(compute_recall_at_k(retrieved, ["00:15"], k=3), 1.0)
        self.assertEqual(compute_answer_faithfulness("Speaker 2 will handle the backend [00:15].", retrieved, True), 1.0)
        self.assertEqual(compute_answer_faithfulness(NO_ANSWER_MESSAGE, retrieved, False), 1.0)
        self.assertEqual(compute_citation_accuracy("Speaker 2 will handle the backend [00:15].", retrieved, ["00:15"], True), 1.0)
        self.assertEqual(compute_citation_accuracy(NO_ANSWER_MESSAGE, [], [], False), 1.0)

    def test_structured_summary_and_intelligence_with_mocked_llm(self):
        mock_json = (
            '{"meeting_summary": "Team reviewed release tasks.", '
            '"key_discussion_points": ["Backend API development"], '
            '"decisions": ["Complete backend before Friday"], '
            '"action_items": [{"task": "Backend API", "owner": "Speaker 2", "deadline": "Friday", "timestamp": "00:15"}]}'
        )
        with patch("core.summarize._invoke_with_fallback", return_value=mock_json):
            summary_data = summarize_structured("[00:15] Speaker 2: I will handle the backend before Friday.")
            self.assertEqual(summary_data["action_items"][0]["owner"], "Speaker 2")
            self.assertIn("| Backend API | Speaker 2 | Friday |", summary_data["formatted_markdown"])

        with patch("core.summarize._invoke_with_fallback", side_effect=RuntimeError("503 Unavailable")):
            self.assertEqual(generate_title("Some meeting transcript"), "Untitled Meeting")

        from langchain_core.runnables import RunnableLambda

        mock_llm = RunnableLambda(lambda _: '{"action_items": []}')
        with patch("core.extractor.get_llm", return_value=mock_llm):
            intel = extract_all_intelligence("[00:02] Speaker 1: Hello team.")
            for key in ("key_points", "action_items", "action_items_structured", "deadlines", "decisions", "questions", "follow_ups"):
                self.assertIn(key, intel)


if __name__ == "__main__":
    unittest.main()
