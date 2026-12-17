from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable

from pydub import AudioSegment
from tqdm import tqdm

SAMPLE_RATE = 24000
CHUNK_SECONDS = 600  # 10-minute chunks keep RAM low on 2-hour videos
MAX_ATEMPO = 1.45


def _probe_duration(media_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def _fit_clip_to_window(
        clip_path: Path,
        aligned_path: Path,
        target_duration: float,
) -> AudioSegment:
    """Speed up clip with bounded ffmpeg atempo if it exceeds its time window."""
    if not aligned_path.exists():
        raw_dur = _probe_duration(clip_path)
        speed = raw_dur / max(target_duration, 0.2)

        if speed > 1.03:
            atempo = min(speed, MAX_ATEMPO)
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(clip_path),
                "-filter:a",
                f"atempo={atempo:.3f}",
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "1",
                str(aligned_path),
            ]
        else:
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(clip_path),
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "1",
                str(aligned_path),
            ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    return AudioSegment.from_wav(aligned_path)


def align_and_mux(
        video_path: Path,
        segments: list[dict],
        clip_paths: list[Path],
        work_dir: Path,
        output_path: Path,
        log: Callable[[str], None] = print,
) -> Path:
    """Align dubbed clips to original timestamps and mux with original video."""
    aligned_dir = work_dir / "aligned"
    chunks_dir = work_dir / "chunks"
    aligned_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_duration = _probe_duration(video_path)
    num_chunks = max(1, int((total_duration + CHUNK_SECONDS - 1) // CHUNK_SECONDS))

    # Precompute aligned audio clips
    log(f"[4/4] Time-aligning {len(segments)} clips across {num_chunks} audio chunk(s)...")
    placed_clips: list[tuple[float, AudioSegment]] = []

    for idx, seg in enumerate(tqdm(segments, desc="[4/4] Aligning clips", unit="clip")):
        slot_dur = seg["end"] - seg["start"]
        if idx + 1 < len(segments):
            gap = max(0.0, segments[idx + 1]["start"] - seg["end"])
            available_dur = slot_dur + min(gap * 0.8, 1.5)
        else:
            available_dur = slot_dur + 1.5

        aligned_wav = aligned_dir / f"seg_{seg['id']:05d}.wav"
        audio = _fit_clip_to_window(clip_paths[idx], aligned_wav, available_dur)
        placed_clips.append((seg["start"], audio))

    # Build audio timeline in 10-minute chunks so memory stays bounded
    chunk_files: list[Path] = []
    for chunk_idx in range(num_chunks):
        chunk_start = chunk_idx * CHUNK_SECONDS
        chunk_end = min((chunk_idx + 1) * CHUNK_SECONDS, total_duration)
        chunk_ms = max(1, int((chunk_end - chunk_start) * 1000))

        canvas = AudioSegment.silent(duration=chunk_ms, frame_rate=SAMPLE_RATE).set_channels(1)
        for start_sec, clip_audio in placed_clips:
            clip_end_sec = start_sec + (len(clip_audio) / 1000.0)
            if clip_end_sec <= chunk_start or start_sec >= chunk_end:
                continue
            slice_start_ms = max(0, int((chunk_start - start_sec) * 1000))
            offset_ms = max(0, int((start_sec - chunk_start) * 1000))
            canvas = canvas.overlay(clip_audio[slice_start_ms:], position=offset_ms)

        chunk_path = chunks_dir / f"chunk_{chunk_idx:03d}.wav"
        canvas.export(chunk_path, format="wav")
        chunk_files.append(chunk_path)

    # Concatenate chunks into dubbed_full.wav
    dubbed_wav = work_dir / "dubbed_full.wav"
    concat_list = work_dir / "chunks.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve()}'" for p in chunk_files),
        encoding="utf-8",
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(dubbed_wav),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    # Mux dubbed audio with original video (no video re-encoding)
    log(f"[4/4] Muxing final video -> {output_path}")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(dubbed_wav),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-shortest",
            str(output_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    return output_path
