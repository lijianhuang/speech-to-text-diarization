import os
import argparse
from pydub import AudioSegment

def convert_to_wav(input_file):
    """
    Converts any audio file to WAV format.
    Returns the paths of the newly created WAV file.
    """
    if not os.path.isfile(input_file):
        raise FileNotFoundError(f"The file {input_file} does not exist.")
        
    base, ext = os.path.splitext(input_file)
    if ext.lower() == '.wav':
        print(f"The file {input_file} is already a WAV file.")
        return input_file

    output_file = f"{base}.wav"
    
    print(f"Loading {input_file}...")
    # Load the audio file (pydub infers format from file content/extension)
    audio = AudioSegment.from_file(input_file)
    
    print(f"Exporting to {output_file}...")
    audio.export(output_file, format='wav')
    print("Conversion complete!")
    return output_file

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert an audio file to WAV format.")
    parser.add_argument("input_file", help="Path to the input audio file (e.g., .ogg, .m4a, .mp3)")
    
    args = parser.parse_args()
    output_name = convert_to_wav(args.input_file)
    print(f"\nFinal Output Name: {output_name}")
