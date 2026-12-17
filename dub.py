from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, Optional

from steps.download import download_video
from steps.mux import align_and_mux
from steps.transcribe import transcribe_and_translate
from steps.tts import synthesize_segments

BASE_DIR = Path(__file__).resolve().parent
WORK_ROOT = BASE_DIR / "work"
OUTPUT_ROOT = BASE_DIR / "output"


def _format_elapsed(seconds: float) -> str:
    mins, secs = divmod(int(seconds), 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours}h {mins}m {secs}s"
    if mins:
        return f"{mins}m {secs}s"
    return f"{secs}s"


def _check_ffmpeg() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError(
            "ffmpeg and ffprobe are required but not found on PATH. "
            "Install them on macOS with: brew install ffmpeg"
        )


def run_dubbing(
        url: str,
        voice: str = "en-US-AndrewNeural",
        model_size: str = "small",
        output_path: Optional[Path] = None,
        log: Callable[[str], None] = print,
) -> tuple[Path, float]:
    """Run the 4-step dubbing pipeline and return (output_path, elapsed_seconds)."""
    _check_ffmpeg()
    start_time = time.perf_counter()

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    meta = download_video(url=url, work_root=WORK_ROOT, log=log)
    segments = transcribe_and_translate(
        audio_path=meta["audio_path"],
        work_dir=meta["work_dir"],
        model_size=model_size,
        duration=meta["duration"],
        log=log,
    )
    clip_paths = synthesize_segments(
        segments=segments,
        work_dir=meta["work_dir"],
        voice=voice,
        log=log,
    )

    final_output = output_path or (OUTPUT_ROOT / f"{meta['title']}_en_dub.mp4")
    align_and_mux(
        video_path=meta["video_path"],
        segments=segments,
        clip_paths=clip_paths,
        work_dir=meta["work_dir"],
        output_path=final_output,
        log=log,
    )

    elapsed = time.perf_counter() - start_time
    log(f"Done in {_format_elapsed(elapsed)} -> {final_output}")
    return final_output, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated Video Dubbing System: dub any YouTube video into English."
    )
    parser.add_argument("url", nargs="?", help="YouTube video URL")
    parser.add_argument(
        "--voice",
        default="en-US-AndrewNeural",
        help="edge-tts English voice (default: en-US-AndrewNeural)",
    )
    parser.add_argument(
        "--model",
        default="small",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="Whisper model size (default: small)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output .mp4 path (default: output/<title>_en_dub.mp4)",
    )
    args = parser.parse_args()

    url = (args.url or "").strip()
    if not url:
        url = input("Enter YouTube URL: ").strip()
    if not url:
        print("Error: A YouTube URL is required.", file=sys.stderr)
        sys.exit(1)

    try:
        run_dubbing(
            url=url,
            voice=args.voice,
            model_size=args.model,
            output_path=args.output,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
