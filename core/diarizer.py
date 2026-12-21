"""Speaker diarization and transcript segment formatting utilities.

Note: Speaker diarization groups speech segments by distinct voice
characteristics (Speaker 1, Speaker 2, ...). It does not automatically
establish the real-world identity of a speaker; users can rename speaker
labels after processing.
"""

from __future__ import annotations

import os
import wave
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.fft import dct
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS."""
    total_seconds = max(0, int(round(seconds)))
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _read_wav_mono_16k(wav_path: str) -> Tuple[int, np.ndarray]:
    """Read a WAV file into a normalized float32 mono numpy array."""
    with wave.open(wav_path, "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if sample_width == 2:
        audio = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sample_width == 1:
        audio = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")

    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    return sample_rate, audio


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(sample_rate: int, n_fft: int, n_mels: int = 26) -> np.ndarray:
    low_mel = _hz_to_mel(np.array([80.0]))[0]
    high_mel = _hz_to_mel(np.array([min(7600.0, sample_rate / 2.0)]))[0]
    mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = bins[m - 1], bins[m], bins[m + 1]
        if f_center > f_left:
            for k in range(f_left, f_center):
                fbank[m - 1, k] = (k - f_left) / (f_center - f_left)
        if f_right > f_center:
            for k in range(f_center, f_right):
                fbank[m - 1, k] = (f_right - k) / (f_right - f_center)
    return fbank


def extract_voice_embedding(
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    n_mfcc: int = 20,
) -> Optional[np.ndarray]:
    """Extract an L2-normalized acoustic speaker embedding (MFCC + delta + spectral stats)
    for a segment of audio."""
    start_idx = max(0, int(start_sec * sample_rate))
    end_idx = min(len(audio), int(end_sec * sample_rate))
    segment = audio[start_idx:end_idx]

    # Need at least 250ms of audio to extract stable spectral statistics
    if len(segment) < int(0.25 * sample_rate):
        return None

    emphasized = np.append(segment[0], segment[1:] - 0.97 * segment[:-1])

    frame_len = int(0.025 * sample_rate)
    frame_step = int(0.010 * sample_rate)
    n_fft = 512

    if len(emphasized) < frame_len:
        return None

    num_frames = 1 + (len(emphasized) - frame_len) // frame_step
    indices = (
        np.tile(np.arange(0, frame_len), (num_frames, 1))
        + np.tile(np.arange(0, num_frames * frame_step, frame_step), (frame_len, 1)).T
    )
    frames = emphasized[indices.astype(np.int32)]

    # Energy-based voice activity filter to ignore silent frames inside the segment
    frame_energy = np.mean(frames ** 2, axis=1)
    max_energy = float(np.max(frame_energy)) if len(frame_energy) > 0 else 0.0
    if max_energy <= 1e-8:
        return None

    active_mask = frame_energy > max(1e-7, 0.05 * max_energy)
    active_frames = frames[active_mask] if np.sum(active_mask) >= 5 else frames

    window = np.hamming(frame_len).astype(np.float32)
    windowed = active_frames * window

    mag_spec = np.abs(np.fft.rfft(windowed, n=n_fft))
    pow_spec = (1.0 / n_fft) * (mag_spec ** 2)

    fbank = _mel_filterbank(sample_rate, n_fft, n_mels=26)
    mel_energies = np.dot(pow_spec, fbank.T)
    mel_energies = np.where(mel_energies == 0, np.finfo(float).eps, mel_energies)
    log_mel = np.log(mel_energies)

    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, 1 : n_mfcc + 1]
    if mfcc.shape[0] < 3:
        return None

    delta = np.gradient(mfcc, axis=0)

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    spec_sum = np.sum(mag_spec, axis=1, keepdims=True) + 1e-8
    spectral_centroid = np.sum(mag_spec * freqs, axis=1, keepdims=True) / spec_sum / 4000.0
    zcr = np.mean(np.abs(np.diff(np.sign(active_frames), axis=1)), axis=1, keepdims=True) * 0.5

    features = np.hstack([mfcc, delta, spectral_centroid, zcr])
    embedding = np.concatenate([np.mean(features, axis=0), np.std(features, axis=0)])

    norm = np.linalg.norm(embedding)
    if norm <= 1e-8 or np.isnan(norm):
        return None
    return embedding / norm


def _try_pyannote_diarization(
    audio_path: str,
    segments: List[dict],
    num_speakers: Optional[int] = None,
) -> Optional[List[str]]:
    """Use pyannote.audio if installed and HF_TOKEN/PYANNOTE_AUTH_TOKEN is configured."""
    token = os.getenv("PYANNOTE_AUTH_TOKEN") or os.getenv("HF_TOKEN")
    if not token:
        return None

    try:
        from pyannote.audio import Pipeline  # type: ignore

        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=token,
        )
        diarization = (
            pipeline(audio_path, num_speakers=num_speakers)
            if num_speakers
            else pipeline(audio_path)
        )

        turns = []
        for turn, _, spk in diarization.itertracks(yield_label=True):
            turns.append((float(turn.start), float(turn.end), str(spk)))

        if not turns:
            return None

        raw_labels: List[str] = []
        for seg in segments:
            s0 = float(seg.get("local_start", seg.get("start", 0.0)))
            s1 = float(seg.get("local_end", seg.get("end", s0 + 0.5)))
            overlap_by_spk: Dict[str, float] = {}
            for t0, t1, spk in turns:
                ov = max(0.0, min(s1, t1) - max(s0, t0))
                if ov > 0:
                    overlap_by_spk[spk] = overlap_by_spk.get(spk, 0.0) + ov
            if overlap_by_spk:
                raw_labels.append(max(overlap_by_spk, key=overlap_by_spk.get))
            else:
                raw_labels.append(raw_labels[-1] if raw_labels else "SPEAKER_00")

        return _canonicalize_speaker_labels(raw_labels)
    except Exception:
        return None


def _canonicalize_speaker_labels(raw_labels: Sequence[str]) -> List[str]:
    """Map arbitrary cluster IDs to 'Speaker 1', 'Speaker 2', ... ordered by first appearance."""
    mapping: Dict[str, str] = {}
    ordered: List[str] = []
    for lbl in raw_labels:
        key = str(lbl)
        if key not in mapping:
            mapping[key] = f"Speaker {len(mapping) + 1}"
        ordered.append(mapping[key])
    return ordered


def _cluster_embeddings(
    embeddings: np.ndarray,
    num_speakers: Optional[int] = None,
    max_speakers: int = 6,
) -> np.ndarray:
    """Cluster segment voice embeddings into speaker IDs."""
    n = len(embeddings)
    if n <= 1:
        return np.zeros(n, dtype=int)

    if num_speakers is not None:
        k = max(1, min(num_speakers, n))
        if k == 1:
            return np.zeros(n, dtype=int)
        model = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
        return model.fit_predict(embeddings)

    sim_matrix = np.clip(embeddings @ embeddings.T, -1.0, 1.0)
    dist_matrix = 1.0 - sim_matrix
    upper_dists = dist_matrix[np.triu_indices(n, k=1)]

    # If all segments are tightly clustered, treat as single speaker
    if len(upper_dists) == 0 or float(np.percentile(upper_dists, 90)) < 0.04:
        return np.zeros(n, dtype=int)

    upper_k = min(max_speakers, n - 1)
    if upper_k < 2:
        if n == 2 and float(upper_dists[0]) >= 0.08:
            return np.array([0, 1], dtype=int)
        return np.zeros(n, dtype=int)

    best_score = -1.0
    best_labels = np.zeros(n, dtype=int)

    for k in range(2, upper_k + 1):
        model = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
        labels = model.fit_predict(embeddings)
        if len(set(labels)) < 2:
            continue
        score = float(silhouette_score(embeddings, labels, metric="cosine"))
        if score > best_score:
            best_score = score
            best_labels = labels

    if best_score < 0.14:
        return np.zeros(n, dtype=int)

    return best_labels


def diarize_segments(
    segments: List[dict],
    audio_path: Optional[str] = None,
    num_speakers: Optional[int] = None,
    max_speakers: int = 6,
) -> List[dict]:
    """Assign speaker labels ('Speaker 1', 'Speaker 2', ...) to timestamped transcript segments.

    Each segment may specify `audio_path` (for multi-chunk audio) or share the top-level
    `audio_path` argument, along with `local_start` / `local_end` (or `start` / `end`).
    """
    if not segments:
        return []

    if audio_path and os.path.exists(audio_path):
        pyannote_labels = _try_pyannote_diarization(audio_path, segments, num_speakers=num_speakers)
        if pyannote_labels is not None:
            return _attach_labels(segments, pyannote_labels)

    audio_cache: Dict[str, Tuple[int, np.ndarray]] = {}
    valid_indices: List[int] = []
    embeddings: List[np.ndarray] = []

    for idx, seg in enumerate(segments):
        seg_audio_path = seg.get("audio_path") or audio_path
        if not seg_audio_path or not os.path.exists(seg_audio_path):
            continue
        if seg_audio_path not in audio_cache:
            audio_cache[seg_audio_path] = _read_wav_mono_16k(seg_audio_path)

        sr, wav_data = audio_cache[seg_audio_path]
        s0 = float(seg.get("local_start", seg.get("start", 0.0)))
        s1 = float(seg.get("local_end", seg.get("end", s0 + 1.0)))
        emb = extract_voice_embedding(wav_data, sr, s0, s1)
        if emb is not None:
            valid_indices.append(idx)
            embeddings.append(emb)

    if not embeddings:
        return _attach_labels(segments, ["Speaker 1"] * len(segments))

    cluster_ids = _cluster_embeddings(
        np.vstack(embeddings),
        num_speakers=num_speakers,
        max_speakers=max_speakers,
    )

    assigned: List[Optional[str]] = [None] * len(segments)
    for pos, seg_idx in enumerate(valid_indices):
        assigned[seg_idx] = f"cluster_{cluster_ids[pos]}"

    last_seen = None
    for i in range(len(assigned)):
        if assigned[i] is not None:
            last_seen = assigned[i]
        elif last_seen is not None:
            assigned[i] = last_seen

    next_seen = None
    for i in range(len(assigned) - 1, -1, -1):
        if assigned[i] is not None:
            next_seen = assigned[i]
        elif next_seen is not None:
            assigned[i] = next_seen
        else:
            assigned[i] = "cluster_0"

    canonical_labels = _canonicalize_speaker_labels([str(x) for x in assigned])
    return _attach_labels(segments, canonical_labels)


def _attach_labels(segments: List[dict], speaker_labels: Sequence[str]) -> List[dict]:
    """Produce standardized segment dictionaries with timestamps and speaker IDs."""
    enriched: List[dict] = []
    for i, (seg, spk) in enumerate(zip(segments, speaker_labels)):
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        enriched.append(
            {
                "segment_index": i,
                "start": round(start, 2),
                "end": round(end, 2),
                "timestamp": format_timestamp(start),
                "end_timestamp": format_timestamp(end),
                "speaker_id": spk,
                "speaker": spk,
                "text": str(seg.get("text", "")).strip(),
            }
        )
    return enriched


def get_unique_speakers(segments: List[dict]) -> List[str]:
    """Return unique speaker_ids ordered by first appearance."""
    seen: List[str] = []
    for seg in segments:
        sid = seg.get("speaker_id") or seg.get("speaker") or "Speaker 1"
        if sid not in seen:
            seen.append(sid)
    return seen


def apply_speaker_names(
    segments: List[dict],
    speaker_map: Optional[Dict[str, str]] = None,
) -> List[dict]:
    """Return a copy of segments with custom speaker display names applied."""
    mapping = speaker_map or {}
    updated: List[dict] = []
    for seg in segments:
        sid = seg.get("speaker_id") or seg.get("speaker") or "Speaker 1"
        existing = str(seg.get("speaker") or "").strip() or sid
        if speaker_map is not None and sid in mapping:
            custom_name = str(mapping[sid]).strip() or sid
        else:
            custom_name = existing
        item = dict(seg)
        item["speaker_id"] = sid
        item["speaker"] = custom_name
        updated.append(item)
    return updated


def segments_to_text(
    segments: List[dict],
    speaker_map: Optional[Dict[str, str]] = None,
    include_timestamps: bool = True,
) -> str:
    """Format structured segments into readable transcript text."""
    resolved = apply_speaker_names(segments, speaker_map)
    lines: List[str] = []
    for seg in resolved:
        text = seg.get("text", "").strip()
        if not text:
            continue
        speaker = seg.get("speaker", "Speaker 1")
        ts = seg.get("timestamp") or format_timestamp(float(seg.get("start", 0.0)))
        if include_timestamps:
            lines.append(f"[{ts}] {speaker}: {text}")
        else:
            lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


def segments_to_raw_text(segments: List[dict]) -> str:
    """Concatenate only the spoken words without timestamps or speaker tags."""
    return " ".join(seg.get("text", "").strip() for seg in segments if seg.get("text", "").strip())
