import os
import sys
from pydub import AudioSegment

def convert_audio(input_folder, output_folder):
    # Ensure the output directory exists
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Loop through all files in the input folder
    for filename in os.listdir(input_folder):
        if filename.endswith(".wav"):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)
            
            # Load the audio file
            audio = AudioSegment.from_wav(input_path)
            
            # Convert to mono and set the frame rate to 16kHz
            audio = audio.set_channels(1).set_frame_rate(16000)
            
            # Export the modified audio to the output folder
            audio.export(output_path, format="wav")
            print(f"Converted: {filename}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 convert_audio.py <input_folder> <output_folder>")
        sys.exit(1)

    input_folder = sys.argv[1]
    output_folder = sys.argv[2]
    
    convert_audio(input_folder, output_folder)
