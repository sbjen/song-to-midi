import os
import re
import shutil
import tempfile
import unicodedata
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

import spaces
import gradio as gr
from huggingface_hub import batch_bucket_files, download_bucket_files, list_bucket_tree
from muscriptor import TranscriptionModel
from muscriptor.utils.download import ModelDownloadError
from yt_dlp import YoutubeDL

# The Space reads this private bucket with its HF_TOKEN secret. huggingface_hub
# reads the token from the environment, so it never needs to appear in this file.
BUCKET_ID = os.environ.get("MUSCRIPTOR_BUCKET_ID", "sbjenmac/muscriptor-large-bucket")
# Cache the large checkpoint on local disk so requests do not fetch it repeatedly.
CACHE_DIR = Path(
    os.environ.get(
        "MUSCRIPTOR_CACHE_DIR",
        str(Path.home() / ".cache" / "muscriptor" / "bucket-model"),
    )
)
IS_SPACE = bool(os.environ.get("SPACE_ID"))


@lru_cache(maxsize=1)
def download_checkpoint() -> Path:
    """Fetch the bucket checkpoint once and return its local filesystem path."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Set this Space variable only when the bucket contains multiple checkpoints.
    checkpoint_key = os.environ.get("MUSCRIPTOR_CHECKPOINT_PATH")

    if checkpoint_key:
        checkpoint_key = checkpoint_key.lstrip("/")
    else:
        # Automatically use the sole checkpoint; reject ambiguous buckets so we
        # never silently load a different model than the one intended.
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
    """Load weights into MuScriptor once, on ZeroGPU or the local device."""
    checkpoint_path = download_checkpoint()
    return TranscriptionModel.load_model(
        weights_path=checkpoint_path,
        # ZeroGPU makes CUDA available inside the decorated callback. Locally,
        # MuScriptor picks the available Mac accelerator or CPU automatically.
        device="cuda" if IS_SPACE else None,
    )


# Fetch the file at Space startup, but defer CUDA model initialization until the
# decorated callback runs with a ZeroGPU allocation.
if IS_SPACE:
    download_checkpoint()


def safe_filename_part(value: str, max_length: int = 90) -> str:
    """Make a readable filename component that is safe as a bucket object key."""
    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", ascii_value).strip("-._")
    return (cleaned or "audio")[:max_length]


def download_youtube_audio(url: str) -> tuple[str, str, str]:
    """Download a YouTube video's audio as MP3 and return path, job name, temp dir."""
    parsed_url = urlparse(url.strip())
    allowed_hosts = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be", "www.youtu.be"}
    if parsed_url.scheme not in {"http", "https"} or parsed_url.hostname not in allowed_hosts:
        raise gr.Error("Enter a valid YouTube video URL.")

    work_dir = tempfile.mkdtemp(prefix="music-to-midi-")
    options = {
        "format": "bestaudio/best",
        "outtmpl": str(Path(work_dir) / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
    }
    try:
        with YoutubeDL(options) as downloader:
            info = downloader.extract_info(url.strip(), download=True)
        video_id = safe_filename_part(info.get("id") or uuid4().hex, 40)
        title = safe_filename_part(info.get("title") or "youtube-audio")
        job_stem = f"{title}-{video_id}"
        mp3_path = Path(work_dir) / f"{info.get('id')}.mp3"
        if not mp3_path.exists():
            candidates = list(Path(work_dir).glob("*.mp3"))
            if len(candidates) != 1:
                raise RuntimeError("yt-dlp finished without producing one MP3 file.")
            mp3_path = candidates[0]
        return str(mp3_path), job_stem, work_dir
    except Exception as exc:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise gr.Error(f"Could not download this YouTube audio: {exc}") from exc


def prepare_audio(audio_file: str | None, youtube_url: str | None):
    """Select an uploaded file or download and store a YouTube video's MP3."""
    if audio_file and youtube_url and youtube_url.strip():
        raise gr.Error("Use either an uploaded file or a YouTube link, not both.")
    if not audio_file and not (youtube_url and youtube_url.strip()):
        raise gr.Error("Upload an audio file or paste a YouTube link.")

    if audio_file:
        source_path = Path(audio_file)
        job_stem = f"upload-{safe_filename_part(source_path.stem)}-{uuid4().hex[:8]}"
        return str(source_path), job_stem, None, "Using the uploaded audio file."

    mp3_path, job_stem, work_dir = download_youtube_audio(youtube_url)
    youtube_key = f"YouTube/{job_stem}.mp3"
    try:
        # Save the downloaded source audio so this MIDI can be traced to its video.
        batch_bucket_files(BUCKET_ID, add=[(mp3_path, youtube_key)])
    except Exception as exc:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise gr.Error(f"Downloaded the audio, but could not save it to the bucket: {exc}") from exc
    return mp3_path, job_stem, work_dir, f"Saved YouTube audio to {youtube_key}. Starting transcription."


# Requests a temporary ZeroGPU allocation for this inference callback. The
# decorator is a no-op when the app runs locally.
@spaces.GPU(duration=120)
def transcribe_audio(audio_path: str, job_stem: str, work_dir: str | None, progress=gr.Progress()):
    try:
        # Load the local checkpoint into the allocated GPU, then reuse the model
        # for later requests while this process stays alive.
        progress(0, desc="Loading the model from the Hugging Face Bucket")
        model = load_model()
        progress(0.1, desc="Transcribing audio")
        # MuScriptor handles audio decoding, note inference, tempo handling, and MIDI encoding.
        midi_bytes, _beat_grid = model.transcribe_and_postprocess(
            audio_path,
            detect_tempo="best-effort",
        )
        midi_path = Path(tempfile.gettempdir()) / f"{job_stem}.mid"
        midi_path.write_bytes(midi_bytes)
        midi_key = f"MIDI/{job_stem}.mid"
        # Store every transcription in the bucket, paired by filename with its source.
        batch_bucket_files(BUCKET_ID, add=[(str(midi_path), midi_key)])
    except ModelDownloadError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        raise gr.Error(f"Transcription failed: {exc}") from exc
    finally:
        if work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)

    # Gradio serves the same MIDI file that was saved under MIDI/ in the bucket.
    progress(1, desc="Done")
    return f"Transcription complete. MIDI saved to {midi_key}.", str(midi_path)


with gr.Blocks(title="Music to MIDI") as demo:
    gr.Markdown(
        "# Music to MIDI\n"
        "Upload an audio file or paste a YouTube video link. YouTube audio is saved "
        "under `YouTube/`, and each matching MIDI is saved under `MIDI/` in the bucket."
    )
    audio_input = gr.File(
        label="Audio file",
        file_types=["audio"],
        type="filepath",
    )
    youtube_input = gr.Textbox(
        label="YouTube video link (optional)",
        placeholder="https://www.youtube.com/watch?v=...",
    )
    submit = gr.Button("Transcribe", variant="primary")
    status = gr.Textbox(label="Status", interactive=False)
    midi_output = gr.File(label="Download MIDI")
    prepared_audio = gr.State()
    job_stem = gr.State()
    work_dir = gr.State()
    # Download and store YouTube audio first, then run the GPU transcription step.
    submit.click(
        fn=prepare_audio,
        inputs=[audio_input, youtube_input],
        outputs=[prepared_audio, job_stem, work_dir, status],
    ).then(
        fn=transcribe_audio,
        inputs=[prepared_audio, job_stem, work_dir],
        outputs=[status, midi_output],
    )


if __name__ == "__main__":
    # Spaces needs a public bind address; local runs stay on localhost.
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    demo.queue(default_concurrency_limit=1).launch(
        server_name=os.environ.get(
            "GRADIO_SERVER_NAME", "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"
        ),
        server_port=port,
    )
