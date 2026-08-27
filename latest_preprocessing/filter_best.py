import os
import sys
import json
from tqdm import tqdm
import random
import numpy as np
from tqdm import tqdm
import librosa

def avg_forced_alignment_confidence(sample):
    fa = sample.get("forced_alignments", [])
    scores = [x[3] for x in fa if len(x) >= 4]
    return float(np.mean(scores)) if scores else 0.0

def check_word_dur(sample, word_dur_th):
    fa = sample.get("forced_alignments", [])
    durations = [(x[2]-x[1]) for x in fa if len(x) >= 4]
    for dur in durations:
        if dur > word_dur_th:
            return True
    
    return False
    

input_json = sys.argv[1]
output_json = os.path.splitext(input_json)[0]+"-max7s.json"

asr_length_th = 5
fa_th = 0.8
word_dur_th = 1
max_duration = 7

with open(input_json, 'r') as f:
    lines = f.readlines()
    
valid_lines = []

for line in tqdm(lines):
    data = json.loads(line.strip())
    avg_score = avg_forced_alignment_confidence(data)
    #if (len(data['romanized_text'].split()) == len(data['romanized_text_lemma'].split())) and len(data['romanized_text'].split())>=asr_length_th:
        #if len(data['tag2text_caption_lemma'])>=3 and len(data['blip2-opt-2.7b_topk_caption_lemma'])>=3 and len(data['git-large-coco_topk_caption_lemma'])>=3:
    #if avg_score > fa_th:
    #    if not check_word_dur(data,word_dur_th):
    #        valid_lines.append(data)
    
    duration = librosa.get_duration(path=data['audio_filepath'])
    if duration < max_duration:
        if not check_word_dur(data,word_dur_th):
            valid_lines.append(data)
        
    
            
print(len(lines))
print(len(valid_lines))


# Helper to write lines to file
def write_jsonl(filename, data):
    with open(filename, "a") as f:
        for item in data:
            json.dump(item,f)
            f.write('\n')

write_jsonl(output_json, valid_lines)