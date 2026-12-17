from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Callable

import numpy as np
from faster_whisper import WhisperModel


def _load_wav_float32(audio_path: Path) -> np.ndarray:
    with wave.open(str(audio_path), "rb") as wf:
        pcm = wf.readframes(wf.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def _fmt_time(seconds: float) -> str:
    mins, secs = divmod(int(seconds), 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours:d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _merge_short_segments(segments: list[dict]) -> list[dict]:
    """Merge very short adjacent segments so TTS phrasing sounds natural."""
    if not segments:
        return []

    merged: list[dict] = [segments[0].copy()]
    for seg in segments[1:]:
        prev = merged[-1]
        gap = seg["start"] - prev["end"]
        combined_duration = seg["end"] - prev["start"]
        prev_ends_sentence = prev["text"].rstrip().endswith((".", "!", "?"))

        if (
                not prev_ends_sentence
                and gap < 0.4
                and combined_duration <= 12.0
                and (prev["end"] - prev["start"] < 2.0 or len(prev["text"].split()) < 6)
        ):
            prev["end"] = seg["end"]
            prev["text"] = f"{prev['text']} {seg['text']}".strip()
        else:
            merged.append(seg.copy())

    return merged


def transcribe_and_translate(
        audio_path: Path,
        work_dir: Path,
        model_size: str = "small",
        duration: float = 0.0,
        log: Callable[[str], None] = print,
) -> list[dict]:
    """Transcribe speech and translate directly to English with timestamps."""
    cache_path = work_dir / "segments.json"
    if cache_path.exists():
        log(f"[2/4] Using cached transcript: {cache_path}")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    log(f"[2/4] Loading Whisper model '{model_size}' (translating to English)...")
    model = WhisperModel(model_size, device="auto", compute_type="int8")

    audio_array = _load_wav_float32(audio_path)
    raw_segments, info = model.transcribe(
        audio_array,
        task="translate",
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )

    detected_lang = getattr(info, "language", "unknown")
    total_dur = duration or getattr(info, "duration", 0.0) or 0.0
    log(f"[2/4] Detected source language: {detected_lang}")

    segments: list[dict] = []
    last_logged_pct = -10

    for seg in raw_segments:
        text = seg.text.strip()
        if not text:
            continue
        segments.append(
            {
                "id": len(segments),
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": text,
            }
        )
        if total_dur > 0:
            pct = int((seg.end / total_dur) * 100)
            if pct >= last_logged_pct + 10:
                last_logged_pct = pct
                log(
                    f"[2/4] Transcribing... {min(pct, 100)}% "
                    f"({_fmt_time(seg.end)} / {_fmt_time(total_dur)})"
                )

    segments = _merge_short_segments(segments)
    for idx, seg in enumerate(segments):
        seg["id"] = idx

    cache_path.write_text(json.dumps(segments, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[2/4] Extracted {len(segments)} English segments.")
    return segments