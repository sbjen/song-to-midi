import os
import tempfile
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import spaces
import gradio as gr
from muscriptor import TranscriptionModel
from muscriptor.utils.download import ModelDownloadError


@lru_cache(maxsize=3)
def load_model(size: str) -> TranscriptionModel:
    """Download a model variant from Hugging Face once and reuse it."""
    return TranscriptionModel.load_model(weights_path=size)


@spaces.GPU(duration=120)
def transcribe_audio(audio_path: str | None, model_size: str, progress=gr.Progress()):
    if not audio_path:
        raise gr.Error("Upload an audio file first.")

    try:
        progress(0, desc=f"Loading the {model_size} model (first run downloads it)")
        model = load_model(model_size)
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


with gr.Blocks(title="Music to MIDI") as demo:
    gr.Markdown(
        "# Music to MIDI\n"
        "Upload an audio file to transcribe it into a downloadable MIDI file. "
        "The selected MuScriptor model is downloaded from Hugging Face on first use."
    )
    with gr.Row():
        audio_input = gr.File(
            label="Audio file",
            file_types=["audio"],
            type="filepath",
        )
        model_size = gr.Dropdown(
            choices=["small", "medium", "large"],
            value=os.environ.get("MUSCRIPTOR_MODEL_SIZE", "small"),
            label="Model size",
            info="Small uses the least memory; larger models may take more time and resources.",
        )
    submit = gr.Button("Transcribe", variant="primary")
    status = gr.Textbox(label="Status", interactive=False)
    midi_output = gr.File(label="Download MIDI")
    submit.click(
        fn=transcribe_audio,
        inputs=[audio_input, model_size],
        outputs=[status, midi_output],
    )


if __name__ == "__main__":
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    demo.queue(default_concurrency_limit=1).launch(
        server_name=os.environ.get(
            "GRADIO_SERVER_NAME", "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"
        ),
        server_port=port,
    )
