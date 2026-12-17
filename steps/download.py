from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Callable, Optional

import yt_dlp


def _sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/*?:"<>|]+', "", name).strip()
    return cleaned[:80] or "dubbed_video"


def download_video(
        url: str,
        work_root: Path,
        log: Callable[[str], None] = print,
) -> dict:
    """Download a YouTube video and extract a 16 kHz mono WAV track."""
    ydl_probe_opts = {"quiet": True, "no_warnings": True}
    with yt_dlp.YoutubeDL(ydl_probe_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    video_id = info["id"]
    title = _sanitize_filename(info.get("title", video_id))
    duration = float(info.get("duration") or 0.0)

    video_dir = work_root / video_id
    video_dir.mkdir(parents=True, exist_ok=True)

    video_path = video_dir / "source.mp4"
    audio_path = video_dir / "audio_16k.wav"

    if not video_path.exists():
        log(f"[1/4] Downloading video: {title}")
        ydl_opts = {
            "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "merge_output_format": "mp4",
            "outtmpl": str(video_path),
            "quiet": True,
            "no_warnings": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
    else:
        log(f"[1/4] Using cached video: {video_path}")

    if not audio_path.exists():
        log("[1/4] Extracting 16 kHz mono audio for transcription...")
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(audio_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    else:
        log(f"[1/4] Using cached audio: {audio_path}")

    return {
        "video_id": video_id,
        "title": title,
        "duration": duration,
        "work_dir": video_dir,
        "video_path": video_path,
        "audio_path": audio_path,
    }
