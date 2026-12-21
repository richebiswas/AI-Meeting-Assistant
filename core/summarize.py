"""Structured meeting summarization and title generation."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field


class ActionItemSchema(BaseModel):
    task: str = Field(description="Concrete task mentioned in the meeting")
    owner: str = Field(
        default="Not specified",
        description="Explicitly mentioned speaker/owner, or 'Not specified' if not stated",
    )
    deadline: str = Field(
        default="Not specified",
        description="Explicitly mentioned date/deadline, or 'Not specified' if not stated",
    )
    timestamp: str = Field(
        default="",
        description="Timestamp from transcript supporting this item (e.g. '00:15'), or ''",
    )


class StructuredSummarySchema(BaseModel):
    meeting_summary: str = Field(description="Concise narrative overview of the meeting")
    key_discussion_points: List[str] = Field(
        default_factory=list,
        description="Main topics discussed in the meeting",
    )
    decisions: List[str] = Field(
        default_factory=list,
        description="Only explicitly agreed decisions. Empty list if none.",
    )
    action_items: List[ActionItemSchema] = Field(
        default_factory=list,
        description="Only explicitly mentioned action items. Empty list if none.",
    )


def get_llm(api_key: Optional[str] = None, temperature: float = 0.2):
    """Return Gemini LLM if configured, falling back to Groq if GOOGLE_API_KEY is absent."""
    google_key = api_key or os.getenv("GOOGLE_API_KEY")
    if google_key:
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-3.6-flash"),
            google_api_key=google_key,
            temperature=temperature,
        )
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            groq_api_key=groq_key,
            temperature=temperature,
        )
    raise RuntimeError("Neither GOOGLE_API_KEY nor GROQ_API_KEY is configured.")


def _invoke_with_fallback(prompt_template: ChatPromptTemplate, variables: dict, api_key: Optional[str] = None, temperature: float = 0.2) -> str:
    """Invoke primary LLM and fall back to Groq on transient API errors if available."""
    try:
        llm = get_llm(api_key=api_key, temperature=temperature)
        chain = prompt_template | llm | StrOutputParser()
        return chain.invoke(variables)
    except Exception as primary_err:
        groq_key = os.getenv("GROQ_API_KEY")
        if groq_key and (api_key or os.getenv("GOOGLE_API_KEY")):
            fallback_llm = ChatGroq(
                model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                groq_api_key=groq_key,
                temperature=temperature,
            )
            chain = prompt_template | fallback_llm | StrOutputParser()
            return chain.invoke(variables)
        raise primary_err


def split_transcript(transcript: str, chunk_size: int = 3500, chunk_overlap: int = 250) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(transcript)


def _extract_json_block(raw: str) -> Optional[dict]:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                return data if isinstance(data, dict) else None
            except Exception:
                return None
    return None


def format_structured_summary(data: Dict[str, Any]) -> str:
    """Render a structured summary dictionary into clean Markdown."""
    summary_text = str(data.get("meeting_summary", "")).strip() or "No summary generated."
    points = data.get("key_discussion_points") or []
    decisions = data.get("decisions") or []
    action_items = data.get("action_items") or []

    lines = ["### Meeting Summary", "", summary_text, "", "### Key Discussion Points"]
    if points:
        for p in points:
            lines.append(f"- {p}")
    else:
        lines.append("- No key discussion points found.")

    lines.extend(["", "### Decisions"])
    if decisions:
        for d in decisions:
            lines.append(f"- {d}")
    else:
        lines.append("- No explicit decisions recorded.")

    lines.extend(["", "### Action Items"])
    if action_items:
        lines.append("| Task | Owner | Deadline |")
        lines.append("| :--- | :--- | :--- |")
        for item in action_items:
            task = str(item.get("task", "")).replace("|", "/")
            owner = str(item.get("owner", "Not specified") or "Not specified").replace("|", "/")
            deadline = str(item.get("deadline", "Not specified") or "Not specified").replace("|", "/")
            lines.append(f"| {task} | {owner} | {deadline} |")
    else:
        lines.append("No action items found.")

    return "\n".join(lines)


def summarize_structured(transcript: str, api_key: Optional[str] = None) -> Dict[str, Any]:
    """Generate a structured meeting summary (overview, key points, decisions, action items)
    using Map-Reduce for long transcripts and strict anti-hallucination rules."""
    if not transcript or not transcript.strip():
        empty = StructuredSummarySchema(
            meeting_summary="Transcript is empty.",
            key_discussion_points=[],
            decisions=[],
            action_items=[],
        ).model_dump()
        empty["formatted_markdown"] = format_structured_summary(empty)
        return empty

    chunks = split_transcript(transcript)

    if len(chunks) > 1:
        map_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an expert meeting analyst. Summarize this portion of a timestamped "
                    "meeting transcript concisely, preserving speaker names, timestamps, explicitly "
                    "mentioned decisions, tasks, owners, and deadlines. Do NOT invent any owners, "
                    "deadlines, or decisions that are not explicitly stated.",
                ),
                ("human", "{text}"),
            ]
        )
        partials: List[str] = []
        for idx, chunk in enumerate(chunks):
            partials.append(_invoke_with_fallback(map_prompt, {"text": chunk}, api_key=api_key, temperature=0.2))
            if idx < len(chunks) - 1:
                time.sleep(0.5)
        source_for_reduce = "\n\n".join(partials)
    else:
        source_for_reduce = chunks[0]

    reduce_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert meeting analyst. Produce a strictly grounded JSON summary of the meeting.\n"
                "CRITICAL RULES:\n"
                "1. NEVER invent deadlines, owners, or decisions that were not explicitly mentioned.\n"
                "2. If an owner or deadline is not explicitly stated, set it to 'Not specified'.\n"
                "3. Return ONLY valid JSON matching this schema:\n"
                "{{\n"
                '  "meeting_summary": "2-4 sentence executive overview",\n'
                '  "key_discussion_points": ["point 1", "point 2"],\n'
                '  "decisions": ["decision 1"],\n'
                '  "action_items": [{{"task": "...", "owner": "...", "deadline": "...", "timestamp": "MM:SS"}}]\n'
                "}}",
            ),
            ("human", "{text}"),
        ]
    )

    raw = _invoke_with_fallback(reduce_prompt, {"text": source_for_reduce}, api_key=api_key, temperature=0.1)
    parsed = _extract_json_block(raw)

    if parsed is not None:
        validated = StructuredSummarySchema.model_validate(parsed).model_dump()
    else:
        validated = {
            "meeting_summary": raw.strip(),
            "key_discussion_points": [],
            "decisions": [],
            "action_items": [],
        }

    validated["formatted_markdown"] = format_structured_summary(validated)
    return validated


def summarize(transcript: str, api_key: Optional[str] = None) -> str:
    """Backward-compatible wrapper returning formatted structured Markdown summary."""
    return str(summarize_structured(transcript, api_key=api_key)["formatted_markdown"])


def generate_title(transcript: str, api_key: Optional[str] = None) -> str:
    """Generate a concise meeting title with graceful fallback on API failures."""
    if not transcript or not transcript.strip():
        return "Untitled Meeting"

    title_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Based on the meeting transcript, generate a short professional meeting title "
                "(max 8 words). Only return the title, nothing else.",
            ),
            ("human", "{text}"),
        ]
    )
    try:
        title = _invoke_with_fallback(
            title_prompt,
            {"text": transcript[:2000]},
            api_key=api_key,
            temperature=0.2,
        )
        return title.strip().strip('"') or "Untitled Meeting"
    except Exception:
        return "Untitled Meeting"
