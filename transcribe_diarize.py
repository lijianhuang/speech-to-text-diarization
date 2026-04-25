import os
import argparse
import tempfile
import torch
import whisper
from pyannote.audio import Pipeline
from pydub import AudioSegment
from dotenv import load_dotenv

def transcribe_and_diarize(audio_path, output_txt, hf_token, whisper_model_size="large"):
    if not audio_path.endswith(".wav"):
        raise ValueError("Input audio must be a WAV file. Please convert it first.")

    print("--- Loading diarization pipeline ---")
    diarize_pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    diarize_pipeline.to(device)

    print(f"--- Loading Whisper model ({whisper_model_size}) ---")
    use_fp16 = torch.cuda.is_available()
    asr_model = whisper.load_model(whisper_model_size, device=device)
    print("Using device:", asr_model.device)

    print(f"--- Diarizing {audio_path} ---")
    full_audio = AudioSegment.from_wav(audio_path)
    diarization = diarize_pipeline(audio_path)

    # --- Step 1: Group consecutive segments by same speaker ---
    print("--- Grouping consecutive segments ---")
    merged_segments = []
    last_speaker = None
    current_start = None
    current_end = None

    for turn, _, speaker in diarization.itertracks(yield_label=True):
        if speaker == last_speaker:
            current_end = turn.end  # extend current segment
        else:
            if last_speaker is not None:
                merged_segments.append((last_speaker, current_start, current_end))
            last_speaker = speaker
            current_start = turn.start
            current_end = turn.end

    # Don't forget last segment
    if last_speaker is not None:
        merged_segments.append((last_speaker, current_start, current_end))

    # --- Step 2: Transcribe each merged segment ---
    print("--- Transcribing segments ---")
    transcript_lines = []

    for speaker, start, end in merged_segments:
        start_ms = int(start * 1000)
        end_ms = int(end * 1000)
        audio_chunk = full_audio[start_ms:end_ms]

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            audio_chunk.export(temp_file.name, format="wav")
            temp_filename = temp_file.name

        # Transcribe
        try:
            result = asr_model.transcribe(temp_filename, fp16=use_fp16, language="en")
            text = result["text"].strip()
        except Exception as e:
            text = "[ERROR during transcription]"
            print(f"ASR failed for segment {start:.2f}-{end:.2f}: {e}")

        line = f"{speaker}: {text}"
        print(line)
        transcript_lines.append(line)

        os.remove(temp_filename)

    # --- Step 3: Save to TXT file ---
    with open(output_txt, "w", encoding="utf-8") as f:
        for line in transcript_lines:
            f.write(line + "\n")

    print(f"✅ Transcript saved to {output_txt}")


if __name__ == "__main__":
    load_dotenv()
    hf_token_default = os.getenv("HF_TOKEN")

    parser = argparse.ArgumentParser(description="Transcribe and diarize a WAV audio file.")
    parser.add_argument("input_wav", help="Path to the input WAV audio file")
    parser.add_argument("--output", default="transcript.txt", help="Path to the output text file")
    parser.add_argument("--hf-token", default=hf_token_default, help="HuggingFace auth token for Pyannote")
    parser.add_argument("--whisper-model", default="large", choices=["tiny", "base", "small", "medium", "large", "turbo"], help="Whisper model size to use")
    
    args = parser.parse_args()
    
    if not args.hf_token:
        print("Error: HuggingFace token is missing. Please provide it via --hf-token or set HF_TOKEN in your .env file.")
        exit(1)
        
    transcribe_and_diarize(args.input_wav, args.output, args.hf_token, args.whisper_model)
