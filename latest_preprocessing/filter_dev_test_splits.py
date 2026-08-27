import os
import sys
import json
from tqdm import tqdm
import random
import numpy as np
from tqdm import tqdm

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
dev_file = os.path.splitext(input_json)[0]+"_dev.json"
test_file = os.path.splitext(input_json)[0]+"_test.json"

asr_length_th = 0
fa_th = 0.0
word_dur_th = 1

with open(input_json, 'r') as f:
    lines = f.readlines()
    
valid_lines = []

for line in tqdm(lines):
    data = json.loads(line.strip())
    avg_score = avg_forced_alignment_confidence(data)
    if (len(data['romanized_text'].split()) == len(data['romanized_text_lemma'].split())) and len(data['romanized_text'].split())>=asr_length_th:
        if avg_score > fa_th:
            if not check_word_dur(data,word_dur_th):
                valid_lines.append(data)
                
print(len(lines))
print(len(valid_lines))
#exit(0)

# Shuffle the list for randomness
random.seed(42)
random.shuffle(valid_lines)

# Split into dev, test, and remaining as train
dev_lines = valid_lines[:10000]
test_lines = valid_lines[10000:20000]

# Helper to write lines to file
def write_jsonl(filename, data):
    with open(filename, "a") as f:
        for item in data:
            json.dump(item,f)
            f.write('\n')

write_jsonl(dev_file, dev_lines)
write_jsonl(test_file, test_lines)

print(f"Wrote {len(dev_lines)} lines to {dev_file}")
print(f"Wrote {len(test_lines)} lines to {test_file}")