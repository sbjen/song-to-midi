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


with gr.Blocks(title="Music to MIDI") as demo:
    gr.Markdown(
        "# Music to MIDI\n"
        "Upload an audio file to transcribe it into a downloadable MIDI file. "
        "Inference uses the MuScriptor Large checkpoint stored in a Hugging Face Bucket."
    )
    audio_input = gr.File(
        label="Audio file",
        file_types=["audio"],
        type="filepath",
    )
    submit = gr.Button("Transcribe", variant="primary")
    status = gr.Textbox(label="Status", interactive=False)
    midi_output = gr.File(label="Download MIDI")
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
    )
