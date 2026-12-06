---
title: Music Yt Vid To Midi
emoji: 👁
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: '3.12'
app_file: app.py
pinned: false
short_description: music YouTube video to midi converter
---

## Music to MIDI

Upload an audio file or paste a YouTube video link, then download the generated MIDI.
For YouTube links, the app extracts an MP3 with `yt-dlp`, saves it to the bucket's
`YouTube/` folder, and saves the matching MIDI under `MIDI/` with the same filename
stem. Uploaded files continue to work and their MIDI output is also saved under `MIDI/`.
The MuScriptor Large checkpoint is read from `sbjenmac/muscriptor-large-bucket`.

### Hugging Face Bucket access

For a private bucket, add a token with **read and write access** as the `HF_TOKEN`
secret under **Space Settings → Variables and secrets**. Read access lets the app
load the model; write access lets it store downloaded YouTube audio and MIDI output.
Never put the token in this repository. The app automatically finds the bucket's
only `.safetensors` checkpoint. If the bucket has more than one checkpoint, set the
Space variable `MUSCRIPTOR_CHECKPOINT_PATH` to the checkpoint's path inside the bucket.

For local use, authenticate with `hf auth login`, or set `HF_TOKEN` in the environment.
Install FFmpeg locally as well (`brew install ffmpeg` on macOS) for YouTube-to-MP3
conversion. The optional `MUSCRIPTOR_BUCKET_ID` variable overrides the bucket ID.

### Run locally

```bash
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python app.py
```

The app defaults to `http://127.0.0.1:7860`. If that port is busy, choose another:

```bash
GRADIO_SERVER_PORT=7861 .venv/bin/python app.py
```
