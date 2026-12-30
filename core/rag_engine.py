"""Upgraded RAG Engine with configurable chunking, metadata filtering,
Cross-Encoder / hybrid re-ranking, timestamped source citations, and
strict unanswerable-question refusal.
"""

from __future__ import annotations

import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from core.vector_store import (
    CHROMA_DIR,
    COLLECTION_NAME,
    build_vector_store,
    load_vector_store,
    search_documents,
)

NO_ANSWER_MESSAGE = "I could not find this information in the meeting transcript."
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "by", "with", "about", "as",
    "into", "from", "up", "out", "over", "what", "which", "who", "whom",
    "when", "where", "why", "how", "did", "do", "does", "will", "would",
    "could", "should", "can", "may", "might", "this", "that", "these",
    "those", "it", "its", "they", "them", "their", "we", "our", "you",
    "your", "he", "she", "his", "her", "and", "or", "but", "if", "not",
    "no", "yes", "any", "all", "some", "more", "most", "said", "say",
    "mention", "mentioned", "meeting", "transcript", "discuss", "discussed",
}

_cross_encoder = None
_cross_encoder_attempted = False


def get_llm(api_key: Optional[str] = None, temperature: float = 0.1):
    groq_key = api_key or os.getenv("GROQ_API_KEY")
    if groq_key:
        return ChatGroq(
            model=os.getenv("GROQ_RAG_MODEL", "openai/gpt-oss-20b"),
            groq_api_key=groq_key,
            temperature=temperature,
        )
    google_key = os.getenv("GOOGLE_API_KEY")
    if google_key:
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-3.6-flash"),
            google_api_key=google_key,
            temperature=temperature,
        )
    raise RuntimeError("Neither GROQ_API_KEY nor GOOGLE_API_KEY is configured.")


def _get_cross_encoder(enable: bool = True):
    global _cross_encoder, _cross_encoder_attempted
    if not enable or os.getenv("DISABLE_CROSS_ENCODER", "").lower() in {"1", "true", "yes"}:
        return None
    if _cross_encoder_attempted:
        return _cross_encoder
    _cross_encoder_attempted = True
    try:
        from sentence_transformers import CrossEncoder

        _cross_encoder = CrossEncoder(RERANKER_MODEL)
    except Exception:
        _cross_encoder = None
    return _cross_encoder


def _content_tokens(text: str) -> set:
    words = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    return {w for w in words if w not in _STOPWORDS and len(w) > 1}


def _lexical_overlap_score(query: str, text: str) -> float:
    q_tokens = _content_tokens(query)
    if not q_tokens:
        return 0.0
    d_tokens = _content_tokens(text)
    if not d_tokens:
        return 0.0
    hits = len(q_tokens & d_tokens)
    return hits / len(q_tokens)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def rerank_documents(
    query: str,
    candidates: List[Tuple[Document, float]],
    top_k: int = 4,
    use_cross_encoder: bool = True,
) -> List[Dict[str, Any]]:
    """Re-rank retrieved candidate documents using Cross-Encoder (when available)
    and hybrid semantic + lexical overlap scoring."""
    if not candidates:
        return []

    ce = _get_cross_encoder(enable=use_cross_encoder)
    ce_scores: Optional[List[float]] = None

    if ce is not None:
        try:
            pairs = [(query, doc.page_content) for doc, _ in candidates]
            raw_scores = ce.predict(pairs)
            ce_scores = [float(s) for s in raw_scores]
        except Exception:
            ce_scores = None

    ranked: List[Dict[str, Any]] = []
    for idx, (doc, sem_score) in enumerate(candidates):
        lex_score = _lexical_overlap_score(query, doc.page_content)

        # Boost if query explicitly references a speaker present in metadata
        speaker_boost = 0.0
        q_lower = query.lower()
        meta = doc.metadata or {}
        for spk_token in str(meta.get("speakers_csv", "")).split("|"):
            spk_clean = spk_token.strip().lower()
            if spk_clean and spk_clean in q_lower:
                speaker_boost = 0.20
                break

        if ce_scores is not None:
            ce_prob = _sigmoid(ce_scores[idx])
            combined = 0.65 * ce_prob + 0.25 * max(0.0, sem_score) + 0.10 * lex_score + speaker_boost
            rerank_raw = ce_scores[idx]
        else:
            combined = 0.55 * max(0.0, sem_score) + 0.45 * lex_score + speaker_boost
            rerank_raw = combined

        ranked.append(
            {
                "document": doc,
                "semantic_score": round(float(sem_score), 4),
                "lexical_score": round(float(lex_score), 4),
                "rerank_score": round(float(rerank_raw), 4),
                "combined_score": round(float(combined), 4),
            }
        )

    ranked.sort(key=lambda x: x["combined_score"], reverse=True)
    return ranked[:top_k]


def format_docs_with_citations(ranked_items: List[Dict[str, Any]]) -> str:
    """Format retrieved chunks with explicit timestamp and speaker headers for LLM grounding."""
    blocks: List[str] = []
    for i, item in enumerate(ranked_items, start=1):
        doc: Document = item["document"]
        meta = doc.metadata or {}
        ts = meta.get("timestamp", "00:00")
        end_ts = meta.get("end_timestamp", ts)
        spk = meta.get("speakers") or meta.get("speaker") or "Unknown"
        title = meta.get("meeting_title") or meta.get("meeting_id") or ""
        header = f"[Source {i} | Timestamp: {ts}-{end_ts} | Speakers: {spk}"
        if title:
            header += f" | Meeting: {title}"
        header += "]"
        blocks.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(blocks)


def _extract_speaker_hint(question: str) -> Optional[str]:
    match = re.search(r"\b(Speaker\s+\d+)\b", question, flags=re.IGNORECASE)
    if match:
        return match.group(1).title()
    return None


def _build_citation_records(ranked_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    citations: List[Dict[str, Any]] = []
    for item in ranked_items:
        doc: Document = item["document"]
        meta = doc.metadata or {}
        citations.append(
            {
                "chunk_id": meta.get("chunk_id", ""),
                "timestamp": meta.get("timestamp", "00:00"),
                "end_timestamp": meta.get("end_timestamp", meta.get("timestamp", "00:00")),
                "start_sec": float(meta.get("start_sec", 0.0)),
                "end_sec": float(meta.get("end_sec", 0.0)),
                "speaker": meta.get("speakers") or meta.get("speaker") or "Speaker 1",
                "meeting_id": meta.get("meeting_id", ""),
                "meeting_title": meta.get("meeting_title", ""),
                "text": doc.page_content,
                "semantic_score": item["semantic_score"],
                "rerank_score": item["rerank_score"],
                "combined_score": item["combined_score"],
            }
        )
    return citations


class MeetingRAGSession:
    """Runnable RAG session supporting metadata filters, re-ranking, citations,
    unanswerable-question detection, and cross-meeting search."""

    def __init__(
        self,
        vector_store,
        meeting_id: Optional[str] = None,
        initial_k: int = 12,
        top_k: int = 4,
        min_relevance_score: float = 0.16,
        use_cross_encoder: bool = True,
        api_key: Optional[str] = None,
    ):
        self.vector_store = vector_store
        self.meeting_id = meeting_id
        self.initial_k = initial_k
        self.top_k = top_k
        self.min_relevance_score = min_relevance_score
        self.use_cross_encoder = use_cross_encoder
        self.api_key = api_key

        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an expert meeting assistant. Answer the user's question based ONLY "
                    "on the timestamped meeting transcript excerpts provided below.\n\n"
                    "STRICT RULES:\n"
                    f'1. If the answer is NOT explicitly supported by the context, say ONLY: "{NO_ANSWER_MESSAGE}"\n'
                    "2. If the transcript mentions the general topic (e.g. a project or invoice) but does NOT "
                    f'state the specific detail asked (such as a budget, tax rate, unnamed owner, or unchosen option), say ONLY: "{NO_ANSWER_MESSAGE}"\n'
                    "3. Never invent deadlines, owners, numbers, or facts not present in the context.\n"
                    "4. Always cite supporting timestamps inline in square brackets like [00:15].\n"
                    "5. Mention the speaker name/label clearly when attributing statements.\n\n"
                    "Context from meeting transcript:\n{context}",
                ),
                ("human", "{question}"),
            ]
        )

    def retrieve_and_rerank(
        self,
        question: str,
        meeting_id: Optional[str] = None,
        speaker: Optional[str] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        effective_meeting = meeting_id if meeting_id is not None else self.meeting_id
        effective_top_k = top_k or self.top_k

        t0 = time.perf_counter()
        speaker_filter = speaker or _extract_speaker_hint(question)
        candidates = search_documents(
            self.vector_store,
            query=question,
            k=self.initial_k,
            meeting_id=effective_meeting,
            speaker=speaker_filter,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        # If explicit speaker hint yielded nothing (e.g. speaker was talked ABOUT), retry without speaker filter
        if not candidates and speaker is None and speaker_filter is not None:
            candidates = search_documents(
                self.vector_store,
                query=question,
                k=self.initial_k,
                meeting_id=effective_meeting,
                speaker=None,
                start_sec=start_sec,
                end_sec=end_sec,
            )
        t_ret = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        ranked = rerank_documents(
            question,
            candidates,
            top_k=effective_top_k,
            use_cross_encoder=self.use_cross_encoder,
        )
        t_rerank = (time.perf_counter() - t1) * 1000.0

        return ranked, {
            "retrieval_ms": round(t_ret, 2),
            "rerank_ms": round(t_rerank, 2),
        }

    def query(
        self,
        question: str,
        meeting_id: Optional[str] = None,
        speaker: Optional[str] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute full retrieve -> rerank -> relevance gate -> cited LLM generation pipeline."""
        total_start = time.perf_counter()
        ranked, timings = self.retrieve_and_rerank(
            question=question,
            meeting_id=meeting_id,
            speaker=speaker,
            start_sec=start_sec,
            end_sec=end_sec,
            top_k=top_k,
        )

        if not ranked:
            total_ms = (time.perf_counter() - total_start) * 1000.0
            timings["generation_ms"] = 0.0
            timings["total_ms"] = round(total_ms, 2)
            return {
                "answer": NO_ANSWER_MESSAGE,
                "citations": [],
                "retrieved_chunks": [],
                "answered": False,
                "latency_ms": timings,
            }

        best = ranked[0]
        max_sem = max(item["semantic_score"] for item in ranked)
        max_lex = max(item["lexical_score"] for item in ranked)

        # Relevance gate: reject clearly unrelated questions before calling LLM
        if max_sem < self.min_relevance_score and max_lex == 0.0:
            total_ms = (time.perf_counter() - total_start) * 1000.0
            timings["generation_ms"] = 0.0
            timings["total_ms"] = round(total_ms, 2)
            return {
                "answer": NO_ANSWER_MESSAGE,
                "citations": [],
                "retrieved_chunks": _build_citation_records(ranked),
                "answered": False,
                "latency_ms": timings,
            }

        context_str = format_docs_with_citations(ranked)
        t_gen_start = time.perf_counter()
        llm = get_llm(api_key=self.api_key, temperature=0.1)
        chain = self.prompt | llm | StrOutputParser()
        answer = chain.invoke({"context": context_str, "question": question}).strip()
        timings["generation_ms"] = round((time.perf_counter() - t_gen_start) * 1000.0, 2)
        timings["total_ms"] = round((time.perf_counter() - total_start) * 1000.0, 2)

        refused = NO_ANSWER_MESSAGE.lower() in answer.lower() or "could not find this information" in answer.lower()
        citations = [] if refused else _build_citation_records(ranked)

        return {
            "answer": answer,
            "citations": citations,
            "retrieved_chunks": _build_citation_records(ranked),
            "answered": not refused,
            "best_score": best["combined_score"],
            "latency_ms": timings,
        }

    def invoke(self, question: str) -> str:
        """Backward-compatible LangChain-style invoke returning formatted answer + citations."""
        res = self.query(question)
        answer = res["answer"]
        citations = res["citations"]
        if citations:
            sources_lines = [
                f"- [{c['timestamp']}] {c['speaker']}: {c['text'].splitlines()[0][:140]}"
                for c in citations[:3]
            ]
            return f"{answer}\n\nSources:\n" + "\n".join(sources_lines)
        return answer


def build_rag_chain(
    transcript: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    meeting_id: str = "default",
    meeting_title: str = "",
    segments: Optional[List[dict]] = None,
    speaker_map: Optional[Dict[str, str]] = None,
    initial_k: int = 12,
    top_k: int = 4,
    persist_directory: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    use_cross_encoder: bool = True,
    use_agentic: bool = True,
    max_retries: int = 2,
    api_key: Optional[str] = None,
    return_refs: bool = False,
):
    """Build an AgenticRAGSession (default) or legacy MeetingRAGSession."""
    vector_store, refs = build_vector_store(
        transcript=transcript,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        meeting_id=meeting_id,
        meeting_title=meeting_title,
        segments=segments,
        speaker_map=speaker_map,
        persist_directory=persist_directory,
        collection_name=collection_name,
        return_metadata=True,
    )
    if use_agentic:
        from core.agentic_rag import AgenticRAGSession

        session = AgenticRAGSession(
            vector_store=vector_store,
            meeting_id=meeting_id,
            initial_k=initial_k,
            top_k=top_k,
            max_retries=max_retries,
            use_cross_encoder=use_cross_encoder,
            api_key=api_key,
        )
    else:
        session = MeetingRAGSession(
            vector_store=vector_store,
            meeting_id=meeting_id,
            initial_k=initial_k,
            top_k=top_k,
            use_cross_encoder=use_cross_encoder,
            api_key=api_key,
        )
    return (session, refs) if return_refs else session


def load_rag_chain(
    meeting_id: Optional[str] = None,
    initial_k: int = 12,
    top_k: int = 4,
    persist_directory: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    use_cross_encoder: bool = True,
    use_agentic: bool = True,
    max_retries: int = 2,
    api_key: Optional[str] = None,
):
    """Load an existing persisted ChromaDB RAG session (Agentic by default)."""
    vector_store = load_vector_store(
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    if use_agentic:
        from core.agentic_rag import AgenticRAGSession

        return AgenticRAGSession(
            vector_store=vector_store,
            meeting_id=meeting_id,
            initial_k=initial_k,
            top_k=top_k,
            max_retries=max_retries,
            use_cross_encoder=use_cross_encoder,
            api_key=api_key,
        )
    return MeetingRAGSession(
        vector_store=vector_store,
        meeting_id=meeting_id,
        initial_k=initial_k,
        top_k=top_k,
        use_cross_encoder=use_cross_encoder,
        api_key=api_key,
    )


def ask_question(
    rag_chain: MeetingRAGSession,
    question: str,
    speaker: Optional[str] = None,
    meeting_id: Optional[str] = None,
    return_details: bool = False,
):
    """Query the RAG session. Returns formatted string by default, or full dict if return_details=True."""
    print(f"Question: {question}")
    if hasattr(rag_chain, "query"):
        details = rag_chain.query(question, meeting_id=meeting_id, speaker=speaker)
        if return_details:
            return details
        if details["citations"]:
            sources_lines = [
                f"- [{c['timestamp']}] {c['speaker']}"
                for c in details["citations"][:3]
            ]
            formatted = f"{details['answer']}\n\nSources:\n" + "\n".join(sources_lines)
        else:
            formatted = details["answer"]
        print(f"Answer: {formatted}")
        return formatted

    answer = rag_chain.invoke(question)
    print(f"Answer: {answer}")
    return answer
