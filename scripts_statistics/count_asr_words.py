import os
import json
import sys
from tqdm import tqdm

input_json = sys.argv[1]
number_of_words = 5

with open(input_json,'r') as f:
    lines = json.load(f)
    
count = 0
data = lines['data']
for line in tqdm(data):
    words_updated = line['updated_asr_text'].split()
    
    if len(words_updated) < number_of_words: 
        count += 1

print(count)