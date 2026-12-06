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

### Try it online

Open the app at [song-to-midi-nine.vercel.app](https://song-to-midi-nine.vercel.app). The app and model run on the [Hugging Face Space](https://huggingface.co/spaces/sbjenmac/music-yt-vid-to-midi).

Upload an audio file and download the generated MIDI. The app reads the MuScriptor
Large checkpoint from the Hugging Face Bucket `sbjenmac/muscriptor-large-bucket`,
caches the checkpoint on the Space, and reuses the loaded model for later requests.

### Hugging Face Bucket access

For a private bucket, add a read token as the `HF_TOKEN` secret under **Space
Settings → Variables and secrets**. Never put the token in this repository. The app
automatically finds the bucket's only `.safetensors` checkpoint. If the bucket has
more than one checkpoint, set the Space variable `MUSCRIPTOR_CHECKPOINT_PATH` to the
checkpoint's path inside the bucket.

For local use, authenticate with `hf auth login`, or set `HF_TOKEN` in the environment.
The optional `MUSCRIPTOR_BUCKET_ID` variable overrides the bucket ID.

### Run locally

```bash
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python app.py
```

The app defaults to `http://127.0.0.1:7860`. If that port is busy, choose another:

```bash
GRADIO_SERVER_PORT=7861 .venv/bin/python app.py
```
