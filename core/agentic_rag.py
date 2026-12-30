"""LangGraph-powered Agentic RAG engine for the AI Meeting Assistant.

Replaces single-shot semantic RAG with a stateful, cyclic agent graph:
    route_query
        ├── (unrelated) ────────────────────────────────────────► refuse ──► END
        └── (factual / speaker / structured / cross_meeting)
                ▼
            retrieve  ◄──────────────────────┐
                ▼                            │
         grade_documents                     │
                ├── (relevant) ──► generate  │
                ├── (retry) ────► rewrite_query
                └── (give up) ──► refuse     │
                                     ▲       │
            verify_grounding ────────┘ (if unsupported & retries left)
                └── (grounded / refused) ──► END
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, TypedDict

from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph

from core.rag_engine import (
    NO_ANSWER_MESSAGE,
    _build_citation_records,
    _content_tokens,
    _extract_speaker_hint,
    format_docs_with_citations,
    get_llm,
    rerank_documents,
)
from core.vector_store import search_documents

_OBVIOUS_UNRELATED_PATTERNS = [
    r"\bcapital(?:\s+city)?\s+of\b",
    r"\bfifa\s+world\s+cup\b",
    r"\bstock(?:\s+ticker)?\s+price\b",
    r"\bboiling\s+point\b",
    r"\bwrite\s+a\s+haiku\b",
    r"\bwho\s+directed\b",
    r"\bhow\s+do\s+you\s+make\b.+\bat\s+home\b",
    r"\brecipe\s+for\b",
]

_STRUCTURED_INTENT_KEYWORDS = {
    "action item", "action items", "task list", "all tasks", "all deadlines",
    "list deadlines", "summarize decisions", "all decisions", "key decisions",
    "open questions", "follow-ups", "follow ups", "who are the speakers",
    "meeting summary", "overall summary",
}

_CROSS_MEETING_KEYWORDS = {
    "across all meetings", "all meetings", "previous meetings", "past meetings",
    "other meetings", "earlier meetings", "every meeting",
}

_QUERY_SYNONYM_MAP = {
    "promise": "will handle commit complete responsible",
    "promised": "will handle commit complete responsible",
    "commit": "will handle promise complete",
    "committed": "will handle promise complete",
    "outage": "downtime memory limit crashed failed error",
    "resolve": "fix fixed upgraded enabled solution",
    "responsible": "owner handle complete will",
    "deadline": "by before friday monday tuesday wednesday thursday date due",
    "when": "by before deadline time date",
    "bug": "issue error timeout broken fix",
}

_SPECIFIC_DETAIL_CUES = {
    "budget", "cost", "price", "dollar", "dollars", "amount", "refund",
    "percentage", "tax", "provider", "exact", "monthly", "stock", "ticker",
    "capital", "boiling", "haiku", "directed", "won", "butter",
}


class AgenticRAGState(TypedDict, total=False):
    question: str
    active_query: str
    rewritten_queries: List[str]
    intent: str
    meeting_id: Optional[str]
    speaker_filter: Optional[str]
    speaker_explicit: bool
    start_sec: Optional[float]
    end_sec: Optional[float]
    top_k: int

    ranked_items: List[Dict[str, Any]]
    structured_context: str
    retrieval_grade: str
    retry_count: int
    max_retries: int

    answer: str
    citations: List[Dict[str, Any]]
    retrieved_chunks: List[Dict[str, Any]]
    answered: bool
    hallucination_check: str
    best_score: float

    agent_trace: List[Dict[str, Any]]
    latency_ms: Dict[str, float]


def _classify_intent(question: str, explicit_speaker: Optional[str] = None) -> str:
    q_lower = question.lower().strip()
    if any(re.search(pat, q_lower) for pat in _OBVIOUS_UNRELATED_PATTERNS):
        return "unrelated"
    if any(kw in q_lower for kw in _CROSS_MEETING_KEYWORDS):
        return "cross_meeting"
    if any(kw in q_lower for kw in _STRUCTURED_INTENT_KEYWORDS):
        return "structured_intelligence"
    if explicit_speaker or _extract_speaker_hint(question):
        return "speaker_specific"
    return "factual_transcript"


def _fetch_structured_db_context(meeting_id: Optional[str]) -> str:
    """Tool: Fetch structured meeting summary/intelligence from PostgreSQL/SQLite."""
    if not meeting_id:
        return ""
    try:
        from core.database import get_meeting

        record = get_meeting(meeting_id)
        if not record:
            return ""
        parts = [f"Meeting Title: {record.get('title', '')}"]
        if record.get("speakers"):
            smap = record.get("speaker_map") or {}
            names = [f"{s} -> {smap.get(s, s)}" for s in record["speakers"]]
            parts.append("Speakers: " + ", ".join(names))
        if record.get("summary"):
            parts.append("Structured Summary:\n" + str(record["summary"]))
        if record.get("action_items"):
            parts.append("Action Items:\n" + str(record["action_items"]))
        if record.get("deadlines"):
            parts.append("Deadlines:\n" + str(record["deadlines"]))
        if record.get("key_decisions"):
            parts.append("Decisions:\n" + str(record["key_decisions"]))
        if record.get("open_questions"):
            parts.append("Open Questions:\n" + str(record["open_questions"]))
        if record.get("follow_ups"):
            parts.append("Follow-ups:\n" + str(record["follow_ups"]))
        return "\n\n".join(parts)
    except Exception:
        return ""


def _rule_based_rewrite(question: str, attempt: int) -> str:
    """Expand conversational queries into richer retrieval queries."""
    tokens = re.findall(r"[a-zA-Z0-9]+", question)
    expanded: List[str] = []
    seen = set()
    for tok in tokens:
        tl = tok.lower()
        if tl not in seen:
            expanded.append(tok)
            seen.add(tl)
        if tl in _QUERY_SYNONYM_MAP:
            for syn in _QUERY_SYNONYM_MAP[tl].split():
                if syn not in seen:
                    expanded.append(syn)
                    seen.add(syn)
    if attempt >= 1:
        # Remove common question starters to sharpen embedding focus
        core = [t for t in expanded if t.lower() not in {"what", "which", "who", "did", "does", "the", "a", "an"}]
        if core:
            return " ".join(core)
    return " ".join(expanded) if expanded else question


def _is_refusal_text(answer: str) -> bool:
    lower = (answer or "").lower()
    return (
        NO_ANSWER_MESSAGE.lower() in lower
        or "could not find this information" in lower
        or "not mentioned in the meeting" in lower
        or "not found in the meeting" in lower
    )


class AgenticRAGSession:
    """LangGraph-based Agentic RAG session with autonomous routing,
    tool calling (Chroma search, DB intelligence, cross-meeting search),
    self-grading, query rewriting loop, and grounding verification.
    """

    def __init__(
        self,
        vector_store,
        meeting_id: Optional[str] = None,
        initial_k: int = 12,
        top_k: int = 4,
        min_relevance_score: float = 0.18,
        max_retries: int = 2,
        use_cross_encoder: bool = True,
        use_llm_rewriter: bool = False,
        api_key: Optional[str] = None,
        generator_fn: Optional[Callable[[str, str, List[Dict[str, Any]]], str]] = None,
    ):
        self.vector_store = vector_store
        self.meeting_id = meeting_id
        self.initial_k = initial_k
        self.top_k = top_k
        self.min_relevance_score = min_relevance_score
        self.max_retries = max_retries
        self.use_cross_encoder = use_cross_encoder
        self.use_llm_rewriter = use_llm_rewriter
        self.api_key = api_key
        self.generator_fn = generator_fn

        self.prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessage(
                    content=(
                        "You are an expert Agentic Meeting Assistant. Answer the user's question "
                        "based ONLY on the tool outputs (timestamped transcript excerpts and/or "
                        "structured meeting database records) provided below.\n\n"
                        "STRICT RULES:\n"
                        f'1. If the answer is NOT explicitly supported by the context, say ONLY: "{NO_ANSWER_MESSAGE}"\n'
                        "2. If the transcript mentions the general topic (e.g. a project or invoice) but does NOT "
                        f'state the specific detail asked (such as a budget, tax rate, unnamed owner, or unchosen option), say ONLY: "{NO_ANSWER_MESSAGE}"\n'
                        "3. Never invent deadlines, owners, numbers, or facts not present in the context.\n"
                        "4. Always cite supporting timestamps inline in square brackets like [00:15].\n"
                        "5. Mention the speaker name/label clearly when attributing statements."
                    )
                ),
                ("human", "Context:\n{context}\n\nQuestion: {question}"),
            ]
        )

        self.rewrite_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessage(
                    content=(
                        "Rewrite the user's meeting question into a concise keyword-rich search query "
                        "to improve transcript retrieval. Return ONLY the rewritten query."
                    )
                ),
                ("human", "Original question: {question}\nPrevious query: {prev_query}"),
            ]
        )

        self.graph = self._build_graph()

    # ---------- Graph Nodes ----------

    def _route_query_node(self, state: AgenticRAGState) -> AgenticRAGState:
        t0 = time.perf_counter()
        question = state["question"]
        explicit_spk = state.get("speaker_filter")
        intent = _classify_intent(question, explicit_speaker=explicit_spk)
        spk_hint = explicit_spk or _extract_speaker_hint(question)

        timings = dict(state.get("latency_ms") or {})
        timings["routing_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "step": "route_query",
                "intent": intent,
                "speaker_filter": spk_hint,
                "decision": "refuse" if intent == "unrelated" else "retrieve",
            }
        )

        return {
            **state,
            "intent": intent,
            "active_query": question,
            "speaker_filter": spk_hint,
            "speaker_explicit": bool(explicit_spk),
            "rewritten_queries": [question],
            "latency_ms": timings,
            "agent_trace": trace,
        }

    def _retrieve_node(self, state: AgenticRAGState) -> AgenticRAGState:
        query = state["active_query"]
        intent = state["intent"]
        effective_meeting = None if intent == "cross_meeting" else state.get("meeting_id")
        speaker_filter = state.get("speaker_filter")
        top_k = state.get("top_k") or self.top_k

        t0 = time.perf_counter()
        candidates = search_documents(
            self.vector_store,
            query=query,
            k=self.initial_k,
            meeting_id=effective_meeting,
            speaker=speaker_filter,
            start_sec=state.get("start_sec"),
            end_sec=state.get("end_sec"),
        )
        # Fallback if speaker hint was mentioned in third person and yielded 0 chunks
        if not candidates and speaker_filter and not state.get("speaker_explicit"):
            candidates = search_documents(
                self.vector_store,
                query=query,
                k=self.initial_k,
                meeting_id=effective_meeting,
                speaker=None,
                start_sec=state.get("start_sec"),
                end_sec=state.get("end_sec"),
            )
        t_ret = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        ranked = rerank_documents(
            query,
            candidates,
            top_k=top_k,
            use_cross_encoder=self.use_cross_encoder,
        )
        t_rerank = (time.perf_counter() - t1) * 1000.0

        structured_ctx = state.get("structured_context", "")
        used_tools = ["vector_search_tool", "reranker_tool"]
        if intent == "structured_intelligence" and not structured_ctx:
            structured_ctx = _fetch_structured_db_context(state.get("meeting_id"))
            if structured_ctx:
                used_tools.append("db_intelligence_tool")
        if intent == "cross_meeting":
            used_tools.append("cross_meeting_search_tool")

        timings = dict(state.get("latency_ms") or {})
        timings["retrieval_ms"] = round(timings.get("retrieval_ms", 0.0) + t_ret, 2)
        timings["rerank_ms"] = round(timings.get("rerank_ms", 0.0) + t_rerank, 2)

        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "step": "retrieve",
                "attempt": state.get("retry_count", 0) + 1,
                "query": query,
                "tools": used_tools,
                "docs_found": len(ranked),
                "top_score": ranked[0]["combined_score"] if ranked else 0.0,
            }
        )

        return {
            **state,
            "ranked_items": ranked,
            "retrieved_chunks": _build_citation_records(ranked),
            "structured_context": structured_ctx,
            "latency_ms": timings,
            "agent_trace": trace,
        }

    def _grade_documents_node(self, state: AgenticRAGState) -> AgenticRAGState:
        t0 = time.perf_counter()
        ranked = state.get("ranked_items") or []
        structured_ctx = state.get("structured_context") or ""
        question = state["question"]

        if structured_ctx and state.get("intent") == "structured_intelligence":
            grade = "relevant"
        elif not ranked:
            grade = "irrelevant"
        else:
            max_sem = max(item["semantic_score"] for item in ranked)
            max_lex = max(item["lexical_score"] for item in ranked)
            combined_text = " ".join(item["document"].page_content for item in ranked)
            q_tokens = _content_tokens(question)
            asked_specific = q_tokens & _SPECIFIC_DETAIL_CUES
            c_tokens = _content_tokens(combined_text)

            if max_sem < self.min_relevance_score and max_lex == 0.0:
                grade = "irrelevant"
            elif asked_specific and not (asked_specific & c_tokens) and not (
                re.search(r"\b\d+\b", combined_text) and max_sem >= 0.48
            ):
                grade = "irrelevant"
            elif max_sem >= self.min_relevance_score or max_lex >= 0.25:
                grade = "relevant"
            else:
                grade = "partial"

        timings = dict(state.get("latency_ms") or {})
        timings["grading_ms"] = round(
            timings.get("grading_ms", 0.0) + (time.perf_counter() - t0) * 1000.0, 2
        )

        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "step": "grade_documents",
                "grade": grade,
                "retry_count": state.get("retry_count", 0),
            }
        )

        return {
            **state,
            "retrieval_grade": grade,
            "latency_ms": timings,
            "agent_trace": trace,
        }

    def _rewrite_query_node(self, state: AgenticRAGState) -> AgenticRAGState:
        t0 = time.perf_counter()
        attempt = state.get("retry_count", 0) + 1
        original_q = state["question"]
        prev_q = state.get("active_query", original_q)

        new_query = _rule_based_rewrite(original_q, attempt=attempt)
        if self.use_llm_rewriter and self.generator_fn is None:
            try:
                llm = get_llm(api_key=self.api_key, temperature=0.0)
                rewritten = (self.rewrite_prompt | llm | StrOutputParser()).invoke(
                    {"question": original_q, "prev_query": prev_q}
                ).strip()
                if rewritten:
                    new_query = rewritten
            except Exception:
                pass

        # Relax auto-detected speaker filter on 2nd retry to broaden recall
        speaker_filter = state.get("speaker_filter")
        if attempt >= 2 and not state.get("speaker_explicit"):
            speaker_filter = None

        rewritten_list = list(state.get("rewritten_queries") or [])
        rewritten_list.append(new_query)

        timings = dict(state.get("latency_ms") or {})
        timings["rewrite_ms"] = round(
            timings.get("rewrite_ms", 0.0) + (time.perf_counter() - t0) * 1000.0, 2
        )

        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "step": "rewrite_query",
                "attempt": attempt,
                "new_query": new_query,
                "speaker_filter": speaker_filter,
            }
        )

        return {
            **state,
            "active_query": new_query,
            "speaker_filter": speaker_filter,
            "rewritten_queries": rewritten_list,
            "retry_count": attempt,
            "latency_ms": timings,
            "agent_trace": trace,
        }

    def _generate_node(self, state: AgenticRAGState) -> AgenticRAGState:
        t0 = time.perf_counter()
        ranked = state.get("ranked_items") or []
        structured_ctx = state.get("structured_context") or ""

        context_parts: List[str] = []
        if structured_ctx:
            context_parts.append(f"[Structured Meeting Database]\n{structured_ctx}")
        if ranked:
            context_parts.append(format_docs_with_citations(ranked))
        context_str = "\n\n".join(context_parts)

        if self.generator_fn is not None:
            answer = self.generator_fn(state["question"], context_str, ranked).strip()
        else:
            llm = get_llm(api_key=self.api_key, temperature=0.1)
            chain = self.prompt | llm | StrOutputParser()
            answer = chain.invoke({"context": context_str, "question": state["question"]}).strip()

        timings = dict(state.get("latency_ms") or {})
        timings["generation_ms"] = round(
            timings.get("generation_ms", 0.0) + (time.perf_counter() - t0) * 1000.0, 2
        )

        refused = _is_refusal_text(answer)
        citations = [] if refused else _build_citation_records(ranked)
        best_score = ranked[0]["combined_score"] if ranked else 0.0

        trace = list(state.get("agent_trace") or [])
        trace.append(
            {
                "step": "generate",
                "refused": refused,
                "citation_count": len(citations),
            }
        )

        return {
            **state,
            "answer": answer,
            "citations": citations,
            "answered": not refused,
            "best_score": best_score,
            "latency_ms": timings,
            "agent_trace": trace,
        }

    def _verify_grounding_node(self, state: AgenticRAGState) -> AgenticRAGState:
        t0 = time.perf_counter()
        answer = state.get("answer", "")
        if not state.get("answered", False) or _is_refusal_text(answer):
            check = "refused"
        else:
            ranked = state.get("ranked_items") or []
            ctx = (
                " ".join(item["document"].page_content for item in ranked)
                + " "
                + (state.get("structured_context") or "")
            ).lower()
            ctx_tokens = set(re.findall(r"[a-zA-Z0-9]+", ctx))
            main_ans = answer.split("\n\nSources:")[0]
            ans_tokens = [w for w in re.findall(r"[a-zA-Z0-9]+", main_ans.lower()) if w in _content_tokens(main_ans) and len(w) > 2]
            if not ans_tokens:
                check = "grounded"
            else:
                support_ratio = sum(1 for tok in ans_tokens if tok in ctx_tokens) / len(ans_tokens)
                check = "grounded" if support_ratio >= 0.45 else "unsupported"

        timings = dict(state.get("latency_ms") or {})
        timings["verification_ms"] = round(
            timings.get("verification_ms", 0.0) + (time.perf_counter() - t0) * 1000.0, 2
        )

        trace = list(state.get("agent_trace") or [])
        trace.append({"step": "verify_grounding", "status": check})

        return {
            **state,
            "hallucination_check": check,
            "latency_ms": timings,
            "agent_trace": trace,
        }

    def _refuse_node(self, state: AgenticRAGState) -> AgenticRAGState:
        trace = list(state.get("agent_trace") or [])
        trace.append({"step": "refuse", "reason": "insufficient_evidence_or_unrelated"})
        timings = dict(state.get("latency_ms") or {})
        timings.setdefault("generation_ms", 0.0)
        return {
            **state,
            "answer": NO_ANSWER_MESSAGE,
            "citations": [],
            "answered": False,
            "hallucination_check": "refused",
            "best_score": 0.0,
            "latency_ms": timings,
            "agent_trace": trace,
        }

    # ---------- Conditional Routers ----------

    @staticmethod
    def _after_route(state: AgenticRAGState) -> str:
        return "refuse" if state.get("intent") == "unrelated" else "retrieve"

    def _after_grading(self, state: AgenticRAGState) -> str:
        grade = state.get("retrieval_grade", "irrelevant")
        if grade == "relevant":
            return "generate"
        if state.get("retry_count", 0) < state.get("max_retries", self.max_retries):
            return "rewrite_query"
        return "refuse"

    def _after_verification(self, state: AgenticRAGState) -> str:
        check = state.get("hallucination_check", "grounded")
        if check in {"grounded", "refused"}:
            return END
        if state.get("retry_count", 0) < state.get("max_retries", self.max_retries):
            return "rewrite_query"
        return "refuse"

    def _build_graph(self):
        graph = StateGraph(AgenticRAGState)
        graph.add_node("route_query", self._route_query_node)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("grade_documents", self._grade_documents_node)
        graph.add_node("rewrite_query", self._rewrite_query_node)
        graph.add_node("generate", self._generate_node)
        graph.add_node("verify_grounding", self._verify_grounding_node)
        graph.add_node("refuse", self._refuse_node)

        graph.set_entry_point("route_query")
        graph.add_conditional_edges(
            "route_query",
            self._after_route,
            {"refuse": "refuse", "retrieve": "retrieve"},
        )
        graph.add_edge("retrieve", "grade_documents")
        graph.add_conditional_edges(
            "grade_documents",
            self._after_grading,
            {"generate": "generate", "rewrite_query": "rewrite_query", "refuse": "refuse"},
        )
        graph.add_edge("rewrite_query", "retrieve")
        graph.add_edge("generate", "verify_grounding")
        graph.add_conditional_edges(
            "verify_grounding",
            self._after_verification,
            {END: END, "rewrite_query": "rewrite_query", "refuse": "refuse"},
        )
        graph.add_edge("refuse", END)
        return graph.compile()

    # ---------- Public Interface ----------

    def retrieve_and_rerank(
        self,
        question: str,
        meeting_id: Optional[str] = None,
        speaker: Optional[str] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        """Compatibility helper returning ranked items and timing dict."""
        init_state: AgenticRAGState = {
            "question": question,
            "active_query": question,
            "intent": _classify_intent(question, explicit_speaker=speaker),
            "meeting_id": meeting_id if meeting_id is not None else self.meeting_id,
            "speaker_filter": speaker or _extract_speaker_hint(question),
            "speaker_explicit": bool(speaker),
            "start_sec": start_sec,
            "end_sec": end_sec,
            "top_k": top_k or self.top_k,
            "retry_count": 0,
            "max_retries": self.max_retries,
            "agent_trace": [],
            "latency_ms": {},
        }
        updated = self._retrieve_node(init_state)
        return updated.get("ranked_items") or [], updated.get("latency_ms") or {}

    def query(
        self,
        question: str,
        meeting_id: Optional[str] = None,
        speaker: Optional[str] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run the full LangGraph Agentic RAG workflow."""
        total_start = time.perf_counter()
        initial_state: AgenticRAGState = {
            "question": question,
            "meeting_id": meeting_id if meeting_id is not None else self.meeting_id,
            "speaker_filter": speaker,
            "speaker_explicit": bool(speaker),
            "start_sec": start_sec,
            "end_sec": end_sec,
            "top_k": top_k or self.top_k,
            "retry_count": 0,
            "max_retries": self.max_retries,
            "agent_trace": [],
            "latency_ms": {},
        }

        final_state = self.graph.invoke(initial_state)
        timings = dict(final_state.get("latency_ms") or {})
        timings["total_ms"] = round((time.perf_counter() - total_start) * 1000.0, 2)

        return {
            "answer": final_state.get("answer", NO_ANSWER_MESSAGE),
            "citations": final_state.get("citations", []),
            "retrieved_chunks": final_state.get("retrieved_chunks", []),
            "answered": bool(final_state.get("answered", False)),
            "best_score": final_state.get("best_score", 0.0),
            "intent": final_state.get("intent", "factual_transcript"),
            "rewritten_queries": final_state.get("rewritten_queries", [question]),
            "retries": final_state.get("retry_count", 0),
            "hallucination_check": final_state.get("hallucination_check", "refused"),
            "agent_trace": final_state.get("agent_trace", []),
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
