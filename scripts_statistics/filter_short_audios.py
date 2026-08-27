import json
import librosa
import sys
from tqdm import tqdm

input_jsonl = sys.argv[1]
output_jsonl = sys.argv[2]

duration_threshold = 3.0

with open(input_jsonl, "r", encoding="utf-8") as fin, \
     open(output_jsonl, "w", encoding="utf-8") as fout:

    for line in tqdm(fin):
        data = json.loads(line)
        audio_path = data.get("audio_filepath")

        if not audio_path:
            continue

        try:
            duration = librosa.get_duration(path=audio_path)
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            continue

        # Keep only entries longer than threshold
        if duration >= duration_threshold:
            fout.write(json.dumps(data, ensure_ascii=False) + "\n")

print(f"Finished. Filtered dataset saved to: {output_jsonl}")
