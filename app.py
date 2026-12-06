import os
import tempfile
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import spaces
import gradio as gr
from huggingface_hub import download_bucket_files, list_bucket_tree
from muscriptor import TranscriptionModel
from muscriptor.utils.download import ModelDownloadError

BUCKET_ID = os.environ.get("MUSCRIPTOR_BUCKET_ID", "sbjenmac/muscriptor-large-bucket")
CACHE_DIR = Path(
    os.environ.get(
        "MUSCRIPTOR_CACHE_DIR",
        str(Path.home() / ".cache" / "muscriptor" / "bucket-model"),
    )
)
IS_SPACE = bool(os.environ.get("SPACE_ID"))


@lru_cache(maxsize=1)
def download_checkpoint() -> Path:
    """Fetch the checkpoint and optional config from the private HF Bucket."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_key = os.environ.get("MUSCRIPTOR_CHECKPOINT_PATH")

    if checkpoint_key:
        checkpoint_key = checkpoint_key.lstrip("/")
    else:
        checkpoint_files = [
            item.path
            for item in list_bucket_tree(BUCKET_ID, recursive=True)
            if item.type == "file" and item.path.endswith(".safetensors")
        ]
        if len(checkpoint_files) != 1:
            raise RuntimeError(
                f"Expected one .safetensors checkpoint in {BUCKET_ID}, "
                f"found {len(checkpoint_files)}. Set MUSCRIPTOR_CHECKPOINT_PATH "
                "to the checkpoint's path inside the bucket."
            )
        checkpoint_key = checkpoint_files[0]

    checkpoint_path = CACHE_DIR / Path(checkpoint_key).name
    config_key = str(Path(checkpoint_key).parent / "config.json")
    files_to_download = [(checkpoint_key, checkpoint_path)]

    # A config is optional for the published large architecture, but include it
    # when present so checkpoints with an explicit architecture load correctly.
    bucket_files = {item.path for item in list_bucket_tree(BUCKET_ID, recursive=True)}
    config_path = CACHE_DIR / "config.json"
    if config_key in bucket_files:
        files_to_download.append((config_key, config_path))
    download_bucket_files(BUCKET_ID, files=files_to_download)

    return checkpoint_path


@lru_cache(maxsize=1)
def load_model() -> TranscriptionModel:
    """Initialize the model on the device available to this process."""
    checkpoint_path = download_checkpoint()
    return TranscriptionModel.load_model(
        weights_path=checkpoint_path,
        device="cuda" if IS_SPACE else None,
    )


# Fetch the file at Space startup, but defer CUDA model initialization until the
# decorated callback runs with a ZeroGPU allocation.
if IS_SPACE:
    download_checkpoint()


@spaces.GPU(duration=120)
def transcribe_audio(audio_path: str | None, progress=gr.Progress()):
    if not audio_path:
        raise gr.Error("Upload an audio file first.")

    try:
        progress(0, desc="Loading the model from the Hugging Face Bucket")
        model = load_model()
        progress(0.1, desc="Transcribing audio")
        midi_bytes, _beat_grid = model.transcribe_and_postprocess(
            audio_path,
            detect_tempo="best-effort",
        )
    except ModelDownloadError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        raise gr.Error(f"Transcription failed: {exc}") from exc

    output_path = Path(tempfile.gettempdir()) / f"transcription-{uuid4().hex}.mid"
    output_path.write_bytes(midi_bytes)
    progress(1, desc="Done")
    return "Transcription complete.", str(output_path)


APP_CSS = """
.gradio-container {
    max-width: 1080px !important;
    margin: 0 auto !important;
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
body, .gradio-container {
    background:
        radial-gradient(ellipse at 5% 0%, rgba(124, 58, 237, .10), transparent 34%),
        radial-gradient(ellipse at 95% 8%, rgba(14, 165, 233, .09), transparent 30%),
        #f7f7fb !important;
    color: #26223a !important;
    color-scheme: light;
}
#app-shell { gap: 22px; padding: 24px 12px 40px; }
#hero {
    position: relative;
    overflow: hidden;
    padding: 38px 42px;
    border: 1px solid rgba(255,255,255,.18);
    border-radius: 26px;
    color: white;
    background: linear-gradient(120deg, #241447 0%, #4c1d95 52%, #155e75 100%);
    box-shadow: 0 18px 45px rgba(46, 16, 101, .18);
}
#hero:after {
    content: "";
    position: absolute;
    right: -4%; top: 10%; width: 42%; height: 80%;
    opacity: .26;
    background: repeating-linear-gradient(90deg, transparent 0 8px, rgba(255,255,255,.8) 8px 10px, transparent 10px 18px);
    mask-image: linear-gradient(90deg, transparent, black 25%, black 75%, transparent);
    transform: skewY(-8deg);
}
#hero .eyebrow { color: #c4b5fd; font-size: 12px; font-weight: 750; letter-spacing: .16em; text-transform: uppercase; }
#hero h1 { margin: 10px 0 8px; color: white; font-size: clamp(32px, 5vw, 48px); line-height: 1.05; letter-spacing: -.04em; }
#hero p { max-width: 560px; margin: 0; color: #e9e2f7; font-size: 16px; line-height: 1.6; }
.panel {
    height: 100%;
    padding: 24px;
    border: 1px solid #e7e4ef;
    border-radius: 22px;
    background: rgba(255,255,255,.88);
    box-shadow: 0 10px 28px rgba(31, 24, 48, .05);
}
.panel, .panel .prose, .panel .prose * {
    color: #302a43 !important;
}
.panel h2 { margin: 0 0 6px; color: #241447; font-size: 20px; letter-spacing: -.02em; }
.panel p { color: #5f5a70 !important; line-height: 1.55; }
#audio-upload { border: 1.5px dashed #c4b5fd !important; border-radius: 16px !important; background: #faf8ff !important; }
#audio-upload, #audio-upload * { color: #352457 !important; }
#audio-upload:hover { border-color: #7c3aed !important; background: #f5f0ff !important; }
#transcribe-button { min-height: 54px; border-radius: 15px !important; font-size: 16px !important; font-weight: 700 !important; box-shadow: 0 8px 20px rgba(109, 40, 217, .2); }
#transcribe-button, #transcribe-button * { color: #ffffff !important; }
#result-panel { padding: 18px 22px; border: 1px solid #e7e4ef; border-radius: 20px; background: white; }
#result-panel, #result-panel .prose, #result-panel .prose * { color: #302a43 !important; }
#result-panel label { color: #352457; font-weight: 650; }
#result-panel input, #result-panel textarea {
    color: #26223a !important;
    background: #ffffff !important;
}
#result-panel input::placeholder, #result-panel textarea::placeholder { color: #777184 !important; opacity: 1; }
@media (max-width: 700px) {
    #hero { padding: 28px 24px; }
    #hero:after { right: -22%; width: 54%; opacity: .16; }
    .panel { padding: 20px; }
    #app-shell { padding: 12px 4px 28px; }
}
"""

APP_THEME = gr.themes.Soft(
    primary_hue="violet",
    secondary_hue="cyan",
    neutral_hue="slate",
    radius_size="lg",
).set(
    # Keep Gradio's own component colors aligned with the light cards above,
    # even when the visitor's operating system or browser prefers dark mode.
    body_background_fill="#f7f7fb",
    body_background_fill_dark="#f7f7fb",
    body_text_color="#26223a",
    body_text_color_dark="#26223a",
    body_text_color_subdued="#5f5a70",
    body_text_color_subdued_dark="#5f5a70",
    background_fill_primary="#ffffff",
    background_fill_primary_dark="#ffffff",
    background_fill_secondary="#f7f7fb",
    background_fill_secondary_dark="#f7f7fb",
    block_background_fill="#ffffff",
    block_background_fill_dark="#ffffff",
    block_label_background_fill="#f3f0ff",
    block_label_background_fill_dark="#f3f0ff",
    block_label_text_color="#352457",
    block_label_text_color_dark="#352457",
    block_title_background_fill="#f3f0ff",
    block_title_background_fill_dark="#f3f0ff",
    block_title_text_color="#241447",
    block_title_text_color_dark="#241447",
    input_background_fill="#ffffff",
    input_background_fill_dark="#ffffff",
    input_placeholder_color="#777184",
    input_placeholder_color_dark="#777184",
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_dark="#ffffff",
    button_secondary_text_color="#302a43",
    button_secondary_text_color_dark="#302a43",
)

with gr.Blocks(title="Music to MIDI") as demo:
    with gr.Column(elem_id="app-shell"):
        gr.HTML(
            """
            <header id="hero">
                <div class="eyebrow">Audio → notes → music</div>
                <h1>Turn a recording<br>into editable MIDI.</h1>
                <p>Upload a song and let MuScriptor map its notes into a MIDI file you can open and edit in your favorite music software.</p>
            </header>
            """
        )

        with gr.Row(equal_height=True):
            with gr.Column(scale=7, elem_classes=["panel"]):
                gr.Markdown(
                    "## 🎧 Add your audio\n"
                    "Choose an audio file to start the transcription."
                )
                audio_input = gr.File(
                    label="Drop an audio file or browse",
                    file_types=["audio"],
                    type="filepath",
                    elem_id="audio-upload",
                )
                gr.Markdown("MP3, WAV, FLAC, OGG, and M4A audio files are supported.")
                submit = gr.Button(
                    "✨  Transcribe to MIDI",
                    variant="primary",
                    elem_id="transcribe-button",
                )
            with gr.Column(scale=4, elem_classes=["panel"]):
                gr.Markdown(
                    "## What happens next?\n"
                    "**1 · Analyze**  \nMuScriptor listens for notes and instruments.\n\n"
                    "**2 · Convert**  \nThe transcription becomes a standard MIDI file.\n\n"
                    "**3 · Download**  \nSave it and continue editing in your DAW.\n\n"
                    "*The first run may take longer while the model is prepared.*"
                )

        with gr.Column(elem_id="result-panel"):
            gr.Markdown("### Your transcription")
            status = gr.Textbox(label="Progress", interactive=False, placeholder="Your result will appear here.")
            midi_output = gr.File(label="MIDI file", interactive=False)

        submit.click(
            fn=transcribe_audio,
            inputs=[audio_input],
            outputs=[status, midi_output],
        )


if __name__ == "__main__":
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    demo.queue(default_concurrency_limit=1).launch(
        server_name=os.environ.get(
            "GRADIO_SERVER_NAME", "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"
        ),
        server_port=port,
        theme=APP_THEME,
        css=APP_CSS,
    )
