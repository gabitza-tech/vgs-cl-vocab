import json
import librosa
import sys
from tqdm import tqdm
import os

jsonl_path = sys.argv[1]
output_path = sys.argv[2]
short_files = []
normal_files = []
duration_th = 3


with open(jsonl_path, 'r', encoding='utf-8') as f:
    for i,line in tqdm(enumerate(f)):
        data = json.loads(line)
        audio_path = data.get('audio_filepath')
        if audio_path:
            try:
                duration = librosa.get_duration(path=audio_path)
                if duration < duration_th:
                    print("BAAAAAAAAAAAAAA")
                    short_files.append((i,audio_path))
            except Exception as e:
                print(f'Error loading {audio_path}: {e}')
"""

output_json = {}
with open(jsonl_path, 'r', encoding='utf-8') as f:
    json_data = json.load(f)
    output_json['audio_base_path'] = json_data['audio_base_path']
    output_json['image_base_path'] = json_data['image_base_path']
    output_json['data'] = []
    for i, data in tqdm(enumerate(json_data['data'])):
        audio_path = os.path.join(json_data['audio_base_path'],data.get('wav'))
        if audio_path:
            try:
                duration = librosa.get_duration(path=audio_path)
                if duration < duration_th:
                    short_files.append((i,audio_path))
                else:
                    normal_files.append(i)
                    #output_json['data'].append(data)
            except Exception as e:
                print(f'Error loading {audio_path}: {e}')


for i, data in tqdm(enumerate(json_data['data'])):
    if i in normal_files:
        output_json['data'].append(data)
"""

#with open(output_path, 'w', encoding='utf-8') as f:
#    json.dump(output_json, f, indent=4, ensure_ascii=False)

print(f'Audio files shorter than {duration_th} second:')
#for path in short_files:
#    print(path)
    
print(len(short_files))


