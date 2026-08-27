import json
import sys
from tqdm import tqdm
import os
import spacy
import sys

input_asr = sys.argv[1]
input_tags = sys.argv[2]

output_json = sys.argv[3]

if __name__ == "__main__":
    # Load the main JSON data
    with open(input_asr, 'r') as file:
        lines = file.readlines()
    
    with open(input_tags,'r') as file:
        data = json.load(file)
        
    # READ tags from tag json
    input_dir = data['audio_base_path']
    tags_dict = {}
    for entry in data['data']:
        filepath = os.path.join(input_dir,entry['wav'])
        tags_dict[filepath] = {}
        for key in entry.keys():
            if "_caption" in key or "+" in key:
                tags_dict[filepath][key] = entry[key]
    
    # Write outputs
    out_list = []        
    for i,line in enumerate(lines):
        data = json.loads(line.strip())
        filepath = data['audio_filepath']
        for key in tags_dict[filepath].keys():
            data[key] = tags_dict[filepath][key]
        
        out_list.append(data)
    
    with open(output_json,'a') as f:
        for entry in out_list:
            json.dump(entry,f)
            f.write('\n')
        