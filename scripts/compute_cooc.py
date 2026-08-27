import sys
import json
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import Counter

mode = "tag2text+blip2+coco"

word_list = sorted(list(set(['people', 'man', 'building', 'room', 'stand', 'table', 'sit', 
                            'white', 'field', 'woman', 'water', 'tree', 'black', 'chair', 
                            'mountain', 'large', 'kitchen', 'bridge', 'train', 'red', 'park', 
                            'snow', 'group', 'bed', 'walk', 'road', 'street', 'garden', 'house', 
                            'car', 'track', 'wooden', 'blue', 'boat', 'city', 'church', 'desk', 
                            'wall', 'baseball', 'flower', 'tower', 'store', 'pool', 'golf', 'river', 
                            'station', 'horse', 'sign', 'play', 'beach', 'food', 'green', 'plant', 
                            'sky', 'window', 'rock', 'body', 'ride', 'tall', 'fountain', 'desert', 
                            'truck', 'person', 'young', 'restaurant', 'boy', 'bus', 'yellow', 'hold', 
                            'castle', 'door', 'fish', 'ice', 'ring', 'book', 'small', 'brick', 'child', 
                            'forest', 'bathroom', 'ocean', 'hallway', 'tent', 'girl', 'statue', 'wind', 
                            'clock', 'cockpit', 'windmill', 'construction', 'hill', 'shoe', 'alley', 
                            'cabinet', 'dining', 'fence', 'sink', 'closet', 'coral', 'dog'])))

input_json = sys.argv[1]
with open(input_json, 'r') as f:
    rows = f.readlines()

cooc_dict = {}
all_cooc_asr = []
all_cooc_cap = []

for word in tqdm(word_list):
    cooc_dict[word] = {'count_caps':0,'caps': [], 'cooc_caps': Counter(),'count_asr':0, 'asr': [], 'cooc_asr': Counter()}
    
    for row in rows:
        data = json.loads(row.strip())
        if mode == "tag2text+blip2+coco":
            current_cap = data['tag2text+blip2+coco']
            current_asr = data['text_lemma']
        
            if word in current_cap:
                cooc_dict[word]['count_caps'] += 1
                cooc_dict[word]['caps'].append(list(set(current_cap)))
                cooc_dict[word]['cooc_caps'].update(list(set(current_cap)))

            if word in current_asr:
                cooc_dict[word]['count_asr'] += 1
                cooc_dict[word]['asr'].append(list(set(current_asr)))
                cooc_dict[word]['cooc_asr'].update(list(set(current_asr)))

    all_cooc_cap.extend(cooc_dict[word]['cooc_caps'].most_common(4)[1:])
    all_cooc_asr.extend(cooc_dict[word]['cooc_asr'].most_common(4)[1:])

# Get unique co-occurring words
unique_cooc_words_cap = list(set([word[0] for word in all_cooc_cap]))
unique_cooc_words_asr = list(set([word[0] for word in all_cooc_asr]))

print(unique_cooc_words_cap)
print(len(unique_cooc_words_cap))
print(unique_cooc_words_asr)
print(len(unique_cooc_words_asr))

#print("ASR")
#print("Search word/search word count/Co-oc list")
#for word in sorted(word_list):
#    cooc = cooc_dict[word]["cooc_asr"].most_common(4)[1:]
#    count = cooc_dict[word]['count_asr']
#    print(f"{word}/{count}/{cooc}")
    
#print("CAPTIONS")
#print("Search word/search word count/Co-oc list")
#for word in sorted(word_list):
#    cooc = cooc_dict[word]["cooc_caps"].most_common(4)[1:]
#    count = cooc_dict[word]['count_caps']
#    print(f"{word}/{count}/{cooc}")

print("ASR")
print("search_word,search_word_count,1st,1st,2nd,2nd,3rd,3rd")
print("-,-,Word,Percent,Word,Percent,Word,Percent")
for word in sorted(word_list):
    count = cooc_dict[word]['count_asr']
    cooc = cooc_dict[word]["cooc_asr"].most_common(4)[1:]  # Get top co-occurring words (excluding self)
    
    cooc_info = []
    for co_word, co_count in cooc:
        fraction = round(co_count / count, 4) if count > 0 else 0  # Compute fraction
        cooc_info.extend([co_word, fraction])

    # Ensure exactly three pairs of (word, fraction), padding if necessary
    while len(cooc_info) < 6:
        cooc_info.extend(["-", "-"])

    print(f"{word},{count},{','.join(map(str, cooc_info))}")

print(f"\nCAPTIONS {mode}")
print("search_word,search_word_count,1st,1st,2nd,2nd,3rd,3rd")
print("-,-,Word,Percent,Word,Percent,Word,Percent")

for word in sorted(word_list):
    count = cooc_dict[word]['count_caps']
    cooc = cooc_dict[word]["cooc_caps"].most_common(4)[1:]  


    cooc_info = []
    for co_word, co_count in cooc:
        fraction = round(co_count / count, 4) if count > 0 else 0
        cooc_info.extend([co_word, fraction])

    while len(cooc_info) < 6:
        cooc_info.extend(["-", "-"])

    print(f"{word},{count},{','.join(map(str, cooc_info))}")


print(cooc_dict['alley']["cooc_asr"].most_common(4))
