import os
import json
import sys

fa_json = sys.argv[1]
asr_json = sys.argv[2]

with open(fa_json,'r') as f:
    lines = f.readlines()
    
with open(asr_json,'r') as f:
    data_asr = json.load(f)
    
for i,line in enumerate(lines):
    data = json.loads(line.strip())
    
    input_dir = data_asr['audio_base_path']
    list_data = data_asr['data']
    
    filepath = os.path.join(input_dir,list_data[i]['wav'])
    
    if filepath != data['audio_filepath']:
        print(filepath)
        print(data['audio_filepath'])
    
    if list_data[i]['updated_asr_text'] != data['text']:
        print(list_data[i]['updated_asr_text'])
        print(data['text'])
    
    