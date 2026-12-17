from __future__ import annotations

import gradio as gr

from dub import _format_elapsed, run_dubbing

VOICES = [
    "en-US-AndrewNeural",
    "en-US-AriaNeural",
    "en-US-GuyNeural",
    "en-GB-RyanNeural",
    "en-GB-SoniaNeural",
]


def dub_from_ui(url: str, voice: str, model_size: str):
    url = (url or "").strip()
    if not url:
        raise gr.Error("Please enter a valid YouTube URL.")

    logs: list[str] = []

    def collect_log(msg: str) -> None:
        logs.append(msg)
        print(msg)

    output_path, elapsed = run_dubbing(
        url=url,
        voice=voice,
        model_size=model_size,
        log=collect_log,
    )
    logs.append(f"Total processing time: {_format_elapsed(elapsed)}")
    return str(output_path), "\n".join(logs)


with gr.Blocks(title="Automated Video Dubbing System") as demo:
    gr.Markdown("# Automated Video Dubbing System")
    gr.Markdown("Paste any YouTube URL to dub it into natural-sounding English.")

    with gr.Row():
        url_input = gr.Textbox(
            label="YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            scale=3,
        )
        voice_input = gr.Dropdown(
            choices=VOICES,
            value="en-US-AndrewNeural",
            label="English Voice",
            scale=1,
        )
        model_input = gr.Dropdown(
            choices=["tiny", "base", "small", "medium", "large-v3"],
            value="small",
            label="Whisper Model",
            scale=1,
        )

    run_btn = gr.Button("Dub Video", variant="primary")

    with gr.Row():
        video_out = gr.Video(label="Dubbed Video")
        logs_out = gr.Textbox(label="Processing Logs", lines=12, interactive=False)

    run_btn.click(
        fn=dub_from_ui,
        inputs=[url_input, voice_input, model_input],
        outputs=[video_out, logs_out],
    )


if __name__ == "__main__":
    demo.launch()
