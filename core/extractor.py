"""Six-part Meeting Intelligence Extraction module.

Extracts:
1. Key points (important discussion points)
2. Action items (tasks, owners, deadlines)
3. Deadlines (explicitly mentioned dates/timelines)
4. Decisions (agreed decisions)
5. Questions (unresolved questions)
6. Follow-ups (pending matters / next steps)

Strict grounding: The model is instructed never to invent deadlines, owners,
or decisions that were not explicitly mentioned in the transcript.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

STRICT_GROUNDING_RULE = (
    "CRITICAL GROUNDING RULE:\n"
    "- Extract ONLY facts explicitly stated in the meeting transcript.\n"
    "- NEVER invent, assume, or infer deadlines, dates, owners, or decisions that were not actually spoken.\n"
    "- If an owner or deadline is not explicitly mentioned, write 'Not specified'.\n"
    "- Include the supporting timestamp (e.g. [00:15]) from the transcript whenever available."
)


def get_llm(api_key: Optional[str] = None, temperature: float = 0.1):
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


def _invoke(system_prompt: str, transcript: str, api_key: Optional[str] = None) -> str:
    if not transcript or not transcript.strip():
        return "No transcript content provided."

    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=f"{system_prompt}\n\n{STRICT_GROUNDING_RULE}"),
            ("human", "{text}"),
        ]
    )
    try:
        llm = get_llm(api_key=api_key, temperature=0.1)
        return (prompt | llm | StrOutputParser()).invoke({"text": transcript}).strip()
    except Exception as primary_err:
        groq_key = os.getenv("GROQ_API_KEY")
        if groq_key and (api_key or os.getenv("GOOGLE_API_KEY")):
            fallback = ChatGroq(
                model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                groq_api_key=groq_key,
                temperature=0.1,
            )
            return (prompt | fallback | StrOutputParser()).invoke({"text": transcript}).strip()
        raise primary_err


def extract_key_points(transcript: str, api_key: Optional[str] = None) -> str:
    """Extract important discussion points with timestamps."""
    return _invoke(
        "You are an expert meeting analyst. Extract the key discussion points from the "
        "meeting transcript as a concise bulleted list, citing timestamps (e.g. [00:02]) where available. "
        "If none found, say 'No key points found.'",
        transcript,
        api_key=api_key,
    )


def extract_action_items(transcript: str, api_key: Optional[str] = None) -> str:
    """Extract tasks, owners, and deadlines without inventing missing fields."""
    return _invoke(
        "You are an expert meeting analyst. From the meeting transcript, extract all explicitly "
        "committed or assigned action items. For each provide:\n"
        "- Task description\n"
        "- Owner (who is explicitly responsible, else 'Not specified')\n"
        "- Deadline (only if explicitly mentioned, else 'Not specified')\n"
        "- Timestamp (from transcript, if available)\n\n"
        "Format as a numbered list. If none found, say 'No action items found.'",
        transcript,
        api_key=api_key,
    )


def extract_deadlines(transcript: str, api_key: Optional[str] = None) -> str:
    """Extract explicitly mentioned dates, days, and deadlines."""
    return _invoke(
        "You are an expert meeting analyst. Extract all dates, days, milestones, or deadlines "
        "explicitly mentioned in the meeting transcript, along with what task/deliverable each "
        "deadline applies to and its timestamp. Do NOT invent or guess dates. "
        "Format as a numbered list. If none found, say 'No deadlines mentioned.'",
        transcript,
        api_key=api_key,
    )


def extract_key_decisions(transcript: str, api_key: Optional[str] = None) -> str:
    """Record agreed decisions without inventing unstated approvals."""
    return _invoke(
        "You are an expert meeting analyst. Extract ONLY decisions that were explicitly agreed "
        "upon or finalized in the meeting transcript (with timestamps if available). "
        "Do not turn open suggestions into decisions. "
        "Format as a numbered list. If none found, say 'No key decisions found.'",
        transcript,
        api_key=api_key,
    )


extract_decisions = extract_key_decisions


def extract_questions(transcript: str, api_key: Optional[str] = None) -> str:
    """List unresolved questions raised in the meeting."""
    return _invoke(
        "You are an expert meeting analyst. From the meeting transcript, extract all unresolved "
        "or open questions that were asked and not fully answered during the meeting (with timestamps). "
        "Format as a numbered list. If none found, say 'No open questions found.'",
        transcript,
        api_key=api_key,
    )


def extract_follow_ups(transcript: str, api_key: Optional[str] = None) -> str:
    """Identify pending matters and topics needing follow-up."""
    return _invoke(
        "You are an expert meeting analyst. Identify all pending matters, blockers, or follow-up "
        "items requiring future coordination after this meeting (with owner if stated, else 'Not specified', "
        "and timestamp). Format as a numbered list. If none found, say 'No follow-ups found.'",
        transcript,
        api_key=api_key,
    )


def _parse_json_safe(raw: str) -> Optional[dict]:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def extract_structured_action_items(transcript: str, api_key: Optional[str] = None) -> List[Dict[str, str]]:
    """Extract action items as structured JSON rows: [{task, owner, deadline, timestamp}]."""
    raw = _invoke(
        "Extract all explicitly mentioned action items from the transcript and return ONLY valid JSON "
        'in the format: {"action_items": [{"task": "...", "owner": "Not specified or speaker", '
        '"deadline": "Not specified or date/day", "timestamp": "MM:SS"}]}. '
        "If none exist, return {\"action_items\": []}.",
        transcript,
        api_key=api_key,
    )
    parsed = _parse_json_safe(raw)
    if not parsed:
        return []
    items = parsed.get("action_items", [])
    normalized: List[Dict[str, str]] = []
    for item in items:
        if isinstance(item, dict) and item.get("task"):
            normalized.append(
                {
                    "task": str(item.get("task", "")).strip(),
                    "owner": str(item.get("owner", "Not specified") or "Not specified").strip(),
                    "deadline": str(item.get("deadline", "Not specified") or "Not specified").strip(),
                    "timestamp": str(item.get("timestamp", "") or "").strip(),
                }
            )
    return normalized


def extract_all_intelligence(
    transcript: str,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Run all 6 meeting intelligence extractors concurrently and return a unified dictionary."""
    from concurrent.futures import ThreadPoolExecutor

    tasks = {
        "key_points": lambda: extract_key_points(transcript, api_key=api_key),
        "action_items": lambda: extract_action_items(transcript, api_key=api_key),
        "action_items_structured": lambda: extract_structured_action_items(transcript, api_key=api_key),
        "deadlines": lambda: extract_deadlines(transcript, api_key=api_key),
        "decisions": lambda: extract_key_decisions(transcript, api_key=api_key),
        "questions": lambda: extract_questions(transcript, api_key=api_key),
        "follow_ups": lambda: extract_follow_ups(transcript, api_key=api_key),
    }
    results: Dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {k: pool.submit(fn) for k, fn in tasks.items()}
        for k, fut in futures.items():
            results[k] = fut.result()
    return results
