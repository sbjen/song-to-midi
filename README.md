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

Upload an audio file, choose a MuScriptor model size, and download the generated MIDI.
The app downloads model weights from Hugging Face the first time that model size is
used, then reuses the loaded model for later requests while the Space is running.

### Hugging Face model access

The MuScriptor model repositories are gated. Before using the app, visit the selected
model repository (for example, [MuScriptor small](https://huggingface.co/MuScriptor/muscriptor-small))
and accept its terms. For a hosted Space, add a read token as the `HF_TOKEN` secret
under **Settings → Variables and secrets**. Never put the token in this repository.

For local use, authenticate with `hf auth login`, or set `HF_TOKEN` in the environment.

### Run locally

```bash
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python app.py
```

The app defaults to `http://127.0.0.1:7860`. If that port is busy, choose another:

```bash
GRADIO_SERVER_PORT=7861 .venv/bin/python app.py
```
