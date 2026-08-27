import json
import librosa
import sys
from tqdm import tqdm

jsonl_path = sys.argv[1]
short_files = []

duration_th = 0.0
number_of_words = 4
fa_th = 0.0

with open(jsonl_path, "r", encoding="utf-8") as f:
    for i,line in tqdm(enumerate(f)):
        data = json.loads(line)
        audio_path = data.get("audio_filepath")
        words_updated = data['text'].split()
    

            
        if audio_path:
            try:
                duration = librosa.get_duration(path=audio_path)
                
                fa = data.get("forced_alignments", [])
                if fa:
                    total_fa_conf = 0
                    total_fa_count = 0
                    for entry in fa:
                        if len(entry) >= 4:
                            total_fa_conf += float(entry[3])
                            total_fa_count += 1
                    avg_fa_conf = total_fa_conf / total_fa_count
                
                    
                if duration < duration_th or avg_fa_conf < fa_th or len(words_updated) < number_of_words:# or avg_fa_conf < fa_th:
                    short_files.append((i,audio_path))
                    
            except Exception as e:
                print(f"Error loading {audio_path}: {e}")

print(f"Audio files shorter than {duration_th} second:")
for path in short_files:
    print(path)
    
print(len(short_files))
