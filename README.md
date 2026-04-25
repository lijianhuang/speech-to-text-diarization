# Audio Processing Pipeline

This project contains a simple pipeline for converting audio formats, detecting different speakers (diarization), and generating speaker-aware speech-to-text transcripts with Whisper.


## Setup

1. Install the dependencies for the pipeline:
   ```bash
   pip install -r requirements.txt
   ```
2. You also need `ffmpeg` installed on your system for `pydub` (which handles audio format conversion and segment slicing) to work correctly.

3. **Hugging Face Token Setup:**
   The speaker diarization model requires a Hugging Face token. 
   
   - Go to [Hugging Face](https://huggingface.co/) and create an account.
   - Go to the [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) model page and accept the user conditions.
   - Go to [Settings -> Access Tokens](https://huggingface.co/settings/tokens) and create a new token.
   - Copy the `.env.example` file to a new file called `.env`:
     ```bash
     cp .env.example .env
     ```
   - Open `.env` and paste your token: `HF_TOKEN="your_hugging_face_token_here"`

## Scripts

### 1. Audio Conversion (`convert_audio.py`)

Takes an input audio file (like `.ogg`, `.m4a`, maybe from WhatsApp or iphone voice recorder files) and converts it to `.wav`, outputting the final file name.

**Usage:**
```bash
python convert_audio.py path/to/your/audio.ogg
```
This produces `path/to/your/audio.wav`.

### 2. Transcribe & Diarize (`transcribe_diarize.py`)

Takes the `.wav` file, runs speaker diarization using Pyannote, chunks the audio by speaker segments, and transcribes each chunk using Whisper.

**Usage:**
```bash
python transcribe_diarize.py path/to/your/audio.wav --output my_transcript.txt
```

You can also specify the Whisper model size you'd like to use with `--whisper-model`. By default, it uses the highly accurate `large` model, but you can configure it to `tiny`, `base`, `small`, `medium`, `large`, or `turbo`.

**For a faster, but slightly less accurate transcription:**
```bash
python transcribe_diarize.py path/to/your/audio.wav --whisper-model base
```

*Note: The script automatically loads your Hugging Face token from the `.env` file. You can also override it by supplying your own via `--hf-token`.*
