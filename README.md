Automated Video Dubbing System

Dubs any YouTube video into natural-sounding English while preserving the original video stream and segment timing.

Architecture (4-Step Pipeline)
Download (steps/download.py) — Uses yt-dlp to download the video and ffmpeg to extract a 16 kHz mono WAV track.
Transcribe & Translate (steps/transcribe.py) — Uses faster-whisper (task="translate", vad_filter=True) to transcribe speech and translate it into English with timestamps.
Synthesize (steps/tts.py) — Uses edge-tts (async, rate-limited) to generate natural English .mp3 clips for each segment.
Align & Mux (steps/mux.py) — Speed-fits each clip to its original timestamp window (borrowing trailing silence before applying bounded ffmpeg atempo), assembles the full audio track, and muxes it into the original video with -c:v copy (no video re-encoding).

Intermediate files are cached in work/<video_id>/ so long (30-min / 2-hour) runs can resume if interrupted. Final videos are saved in output/.

Setup
1. Install ffmpeg (macOS)
   bash
   brew install ffmpeg
2. Create a virtual environment & install Python dependencies
   bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   Usage
   Option A: CLI (Required)
   bash
   python dub.py "https://www.youtube.com/watch?v=VIDEO_ID"

Or run without arguments to be prompted for the URL:

bash
python dub.py

Optional flags:

--voice en-US-AndrewNeural (choose any edge-tts English voice)
--model base (tiny, base, small, medium, large-v3 — default: small)
--output output/my_dub.mp4
Option B: Web UI (Gradio)
bash
python app.py

Opens a local web interface with a URL input, voice selector, live progress, and video player.