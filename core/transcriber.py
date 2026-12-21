"""Speech-to-text transcription module supporting Whisper (English) and Sarvam AI (Hinglish),
with segment timestamps and speaker diarization integration.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import whisper
from pydub import AudioSegment
from sarvamai import SarvamAI

from core.diarizer import (
    diarize_segments,
    get_unique_speakers,
    segments_to_raw_text,
    segments_to_text,
)

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
SARVAM_MODEL = os.getenv("SARVAM_MODEL", "saaras:v4")
SARVAM_PIECE_SECONDS = 25

_model = None


def load_model():
    global _model
    if _model is None:
        print(f"Loading Whisper model ({WHISPER_MODEL})...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded successfully.")
    return _model


def transcribe_chunk_whisper_segments(chunk_path: str, offset_sec: float = 0.0) -> List[dict]:
    """Transcribe a single WAV chunk with Whisper and return timestamped segments."""
    model = load_model()
    result = model.transcribe(chunk_path, task="transcribe")
    raw_segments = result.get("segments") or []

    segments: List[dict] = []
    if raw_segments:
        for seg in raw_segments:
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            local_start = float(seg.get("start", 0.0))
            local_end = float(seg.get("end", local_start + 1.0))
            segments.append(
                {
                    "audio_path": chunk_path,
                    "local_start": local_start,
                    "local_end": local_end,
                    "start": offset_sec + local_start,
                    "end": offset_sec + local_end,
                    "text": text,
                }
            )
    else:
        text = str(result.get("text", "")).strip()
        if text:
            duration = AudioSegment.from_wav(chunk_path).duration_seconds
            segments.append(
                {
                    "audio_path": chunk_path,
                    "local_start": 0.0,
                    "local_end": duration,
                    "start": offset_sec,
                    "end": offset_sec + duration,
                    "text": text,
                }
            )
    return segments


def transcribe_chunk_whisper(chunk_path: str) -> str:
    """Transcribe a single WAV chunk with Whisper and return plain text."""
    segs = transcribe_chunk_whisper_segments(chunk_path, offset_sec=0.0)
    return " ".join(s["text"] for s in segs).strip()


def transcribe_chunk_sarvam_segments(
    chunk_path: str,
    offset_sec: float = 0.0,
    api_key: Optional[str] = None,
) -> List[dict]:
    """Transcribe a Hinglish WAV chunk via Sarvam AI in 25s pieces with timestamps."""
    sarvam_key = api_key or os.getenv("SARVAM_API_KEY")
    if not sarvam_key:
        raise RuntimeError("SARVAM_API_KEY is not set in environment / .env")

    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000
    total_pieces = max(1, (len(audio) + piece_ms - 1) // piece_ms)
    client = SarvamAI(api_subscription_key=sarvam_key)

    segments: List[dict] = []
    for i, start_ms in enumerate(range(0, len(audio), piece_ms)):
        end_ms = min(len(audio), start_ms + piece_ms)
        piece = audio[start_ms:end_ms]
        piece_path = f"{chunk_path}_sv_{i}.wav"
        piece.export(piece_path, format="wav")

        try:
            print(f"  -> Sarvam piece {i + 1}/{total_pieces} ...")
            with open(piece_path, "rb") as f:
                response = client.speech_to_text.transcribe(
                    file=f,
                    model=SARVAM_MODEL,
                    mode="translate",
                )
            text = str(getattr(response, "transcript", "") or "").strip()
            if text:
                local_start = start_ms / 1000.0
                local_end = end_ms / 1000.0
                segments.append(
                    {
                        "audio_path": chunk_path,
                        "local_start": local_start,
                        "local_end": local_end,
                        "start": offset_sec + local_start,
                        "end": offset_sec + local_end,
                        "text": text,
                    }
                )
        finally:
            if os.path.exists(piece_path):
                os.remove(piece_path)

    return segments


def transcribe_chunk_sarvam(chunk_path: str, api_key: Optional[str] = None) -> str:
    """Transcribe a Hinglish WAV chunk via Sarvam AI and return plain text."""
    segs = transcribe_chunk_sarvam_segments(chunk_path, offset_sec=0.0, api_key=api_key)
    return " ".join(s["text"] for s in segs).strip()


def transcribe_chunk(
    chunk_path: str,
    language: str = "english",
    api_key: Optional[str] = None,
) -> str:
    if language.lower() == "hinglish":
        return transcribe_chunk_sarvam(chunk_path, api_key=api_key)
    return transcribe_chunk_whisper(chunk_path)


def transcribe_all_structured(
    chunks: List[str],
    language: str = "english",
    diarize: bool = True,
    num_speakers: Optional[int] = None,
    sarvam_api_key: Optional[str] = None,
) -> Dict[str, object]:
    """Transcribe all audio chunks, preserve timestamps, and perform speaker diarization."""
    is_hinglish = language.lower() == "hinglish"
    engine = "Sarvam AI" if is_hinglish else "Whisper"
    print(f"Using {engine} for transcription.")

    all_segments: List[dict] = []
    offset_sec = 0.0

    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")
        chunk_duration = AudioSegment.from_wav(chunk).duration_seconds

        if is_hinglish:
            segs = transcribe_chunk_sarvam_segments(
                chunk, offset_sec=offset_sec, api_key=sarvam_api_key
            )
        else:
            segs = transcribe_chunk_whisper_segments(chunk, offset_sec=offset_sec)

        all_segments.extend(segs)
        offset_sec += chunk_duration

    if diarize and all_segments:
        diarized_segments = diarize_segments(
            all_segments,
            audio_path=chunks[0] if len(chunks) == 1 else None,
            num_speakers=num_speakers,
        )
    else:
        diarized_segments = [
            {
                "segment_index": idx,
                "start": round(float(seg.get("start", 0.0)), 2),
                "end": round(float(seg.get("end", 0.0)), 2),
                "timestamp": f"{int(seg.get('start', 0)) // 60:02d}:{int(seg.get('start', 0)) % 60:02d}",
                "end_timestamp": f"{int(seg.get('end', 0)) // 60:02d}:{int(seg.get('end', 0)) % 60:02d}",
                "speaker_id": "Speaker 1",
                "speaker": "Speaker 1",
                "text": str(seg.get("text", "")).strip(),
            }
            for idx, seg in enumerate(all_segments)
        ]

    speakers = get_unique_speakers(diarized_segments)
    speaker_map = {spk: spk for spk in speakers}

    print("Transcription completed.")
    return {
        "segments": diarized_segments,
        "transcript": segments_to_text(diarized_segments, speaker_map),
        "raw_text": segments_to_raw_text(diarized_segments),
        "speakers": speakers,
        "speaker_map": speaker_map,
        "duration_seconds": round(offset_sec, 2),
        "engine": engine,
    }


def transcribe_all(
    chunks: List[str],
    language: str = "english",
    sarvam_api_key: Optional[str] = None,
) -> str:
    """Backward-compatible helper returning formatted transcript text."""
    result = transcribe_all_structured(
        chunks,
        language=language,
        diarize=True,
        sarvam_api_key=sarvam_api_key,
    )
    return str(result["transcript"])
