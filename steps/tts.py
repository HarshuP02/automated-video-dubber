from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Callable, Optional

import edge_tts
from tqdm import tqdm


async def _synth_one(
        seg: dict,
        clips_dir: Path,
        voice: str,
        semaphore: asyncio.Semaphore,
) -> Path:
    clip_path = clips_dir / f"seg_{seg['id']:05d}.mp3"
    if clip_path.exists() and clip_path.stat().st_size > 0:
        return clip_path

    async with semaphore:
        for attempt in range(3):
            try:
                communicate = edge_tts.Communicate(seg["text"], voice=voice)
                await communicate.save(str(clip_path))
                return clip_path
            except Exception:
                if attempt == 2:
                    raise
                await asyncio.sleep(1.5 * (attempt + 1))

    return clip_path


async def _synth_all(
        segments: list[dict],
        clips_dir: Path,
        voice: str,
        concurrency: int,
        log: Callable[[str], None],
) -> list[Path]:
    semaphore = asyncio.Semaphore(concurrency)
    tasks = [_synth_one(seg, clips_dir, voice, semaphore) for seg in segments]

    results: list[Optional[Path]] = [None] * len(segments)
    completed = 0
    total = len(segments)

    with tqdm(total=total, desc="[3/4] Synthesizing TTS", unit="clip") as pbar:
        for idx, coro in enumerate(asyncio.as_completed(tasks)):
            clip_path = await coro
            # Match by filename index so results stay ordered
            clip_idx = int(clip_path.stem.split("_")[1])
            results[clip_idx] = clip_path
            completed += 1
            pbar.update(1)
            if total >= 20 and completed % max(1, total // 10) == 0:
                log(f"[3/4] Synthesized {completed}/{total} clips...")

    return [p for p in results if p is not None]


def synthesize_segments(
        segments: list[dict],
        work_dir: Path,
        voice: str = "en-US-AndrewNeural",
        concurrency: int = 5,
        log: Callable[[str], None] = print,
) -> list[Path]:
    """Generate natural English speech clips for all segments using edge-tts."""
    clips_dir = work_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    log(f"[3/4] Generating English speech ({len(segments)} clips, voice={voice})...")
    clip_paths = asyncio.run(_synth_all(segments, clips_dir, voice, concurrency, log))
    log(f"[3/4] Speech synthesis complete.")
    return clip_paths
