"""Evaluation metrics for Transcription (WER), RAG Retrieval (Recall@K),
Answer Faithfulness, Citation Accuracy, and Latency.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "by", "with", "about", "as",
    "into", "from", "up", "out", "over", "what", "which", "who", "whom",
    "when", "where", "why", "how", "did", "do", "does", "will", "would",
    "could", "should", "can", "may", "might", "this", "that", "these",
    "those", "it", "its", "they", "them", "their", "we", "our", "you",
    "your", "he", "she", "his", "her", "and", "or", "but", "if", "not",
    "no", "yes", "any", "all", "some", "more", "most", "promised", "promise",
    "complete", "completed", "mentioned", "mention", "according", "speaker",
    "based", "transcript", "meeting", "context", "information", "found",
    "could", "answer", "question", "sources", "source",
}


def normalize_for_wer(text: str) -> List[str]:
    """Lowercase and strip punctuation to tokenize words for WER computation."""
    cleaned = re.sub(r"[^\w\s']", " ", (text or "").lower())
    return [w for w in cleaned.split() if w]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER) = (Substitutions + Deletions + Insertions) / N."""
    ref_words = normalize_for_wer(reference)
    hyp_words = normalize_for_wer(hypothesis)

    n = len(ref_words)
    m = len(hyp_words)
    if n == 0:
        return 0.0 if m == 0 else 1.0

    # Levenshtein dynamic programming table
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost,  # substitution
            )

    return round(dp[n][m] / n, 4)


def timestamp_to_seconds(ts: str) -> float:
    parts = [int(p) for p in ts.strip().split(":")]
    if len(parts) == 2:
        return float(parts[0] * 60 + parts[1])
    if len(parts) == 3:
        return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
    return 0.0


def _chunk_covers_timestamp(chunk_meta: Dict[str, Any], target_ts: str, tolerance_sec: float = 5.0) -> bool:
    target_sec = timestamp_to_seconds(target_ts)
    start_sec = float(chunk_meta.get("start_sec", 0.0))
    end_sec = float(chunk_meta.get("end_sec", start_sec))
    if (start_sec - tolerance_sec) <= target_sec <= (end_sec + tolerance_sec):
        return True
    if target_ts in str(chunk_meta.get("text", "")):
        return True
    return False


def compute_recall_at_k(
    retrieved_chunks: List[Dict[str, Any]],
    expected_timestamps: Sequence[str],
    k: int = 5,
    expected_answerable: bool = True,
) -> float:
    """Measure Retrieval Recall@K: fraction of expected ground-truth timestamps
    covered within the top-K retrieved chunks."""
    if not expected_answerable or not expected_timestamps:
        # For unanswerable questions, recall is evaluated on answerable queries (return 1.0 as N/A or exclude)
        return 1.0

    top_k = retrieved_chunks[:k]
    if not top_k:
        return 0.0

    matched = 0
    for ts in expected_timestamps:
        if any(_chunk_covers_timestamp(chunk, ts) for chunk in top_k):
            matched += 1
    return round(matched / len(expected_timestamps), 4)


def _is_refusal(answer: str) -> bool:
    lower = (answer or "").lower()
    refusal_phrases = [
        "could not find this information",
        "not found in the meeting transcript",
        "not mentioned in the meeting",
        "not specified in the meeting",
        "no information about",
        "does not mention",
        "was not discussed",
    ]
    return any(p in lower for p in refusal_phrases)


def compute_answer_faithfulness(
    answer: str,
    retrieved_chunks: List[Dict[str, Any]],
    expected_answerable: bool = True,
) -> float:
    """Measure whether the answer is grounded in retrieved context (or properly refused
    when expected_answerable=False)."""
    refused = _is_refusal(answer)
    if not expected_answerable:
        return 1.0 if refused else 0.0

    if refused:
        return 0.0

    context_text = " ".join(c.get("text", "") for c in retrieved_chunks).lower()
    if not context_text.strip():
        return 0.0

    # Strip trailing "Sources:" section before checking answer tokens
    main_answer = answer.split("\n\nSources:")[0]
    ans_tokens = [
        w for w in re.findall(r"[a-zA-Z0-9]+", main_answer.lower())
        if w not in _STOPWORDS and len(w) > 2
    ]
    if not ans_tokens:
        return 1.0

    ctx_tokens = set(re.findall(r"[a-zA-Z0-9]+", context_text))
    supported = sum(1 for tok in ans_tokens if tok in ctx_tokens)
    return round(supported / len(ans_tokens), 4)


def compute_citation_accuracy(
    answer: str,
    citations: List[Dict[str, Any]],
    expected_timestamps: Sequence[str],
    expected_answerable: bool = True,
) -> float:
    """Measure whether cited timestamps accurately support the expected ground-truth segment(s)."""
    if not expected_answerable:
        # Unanswerable questions should not fabricate source citations
        inline_ts = re.findall(r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]", answer or "")
        return 1.0 if (not citations and not inline_ts) else 0.0

    if not expected_timestamps:
        return 1.0 if citations else 0.0

    # Check inline [MM:SS] citations AND returned citation metadata ranges
    inline_ts = re.findall(r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]", answer or "")
    exp_secs = [timestamp_to_seconds(t) for t in expected_timestamps]

    hits = 0
    total_checks = 0

    for ts in inline_ts:
        total_checks += 1
        sec = timestamp_to_seconds(ts)
        if any(abs(sec - es) <= 15.0 for es in exp_secs) or any(
            (c.get("start_sec", 0.0) - 5.0) <= sec <= (c.get("end_sec", 0.0) + 5.0)
            and any(_chunk_covers_timestamp(c, ets) for ets in expected_timestamps)
            for c in citations
        ):
            hits += 1

    # Also verify at least one top citation covers an expected timestamp
    top_cites = citations[:3]
    if top_cites:
        total_checks += 1
        if any(
            any(_chunk_covers_timestamp(c, ets) for ets in expected_timestamps)
            for c in top_cites
        ):
            hits += 1

    if total_checks == 0:
        return 0.0
    return round(hits / total_checks, 4)


def summarize_latencies(latencies_ms: List[float]) -> Dict[str, float]:
    if not latencies_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(latencies_ms)
    n = len(ordered)
    p50 = ordered[n // 2]
    p95 = ordered[min(n - 1, int(0.95 * n))]
    return {
        "mean_ms": round(sum(ordered) / n, 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "min_ms": round(ordered[0], 2),
        "max_ms": round(ordered[-1], 2),
    }
