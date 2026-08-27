import json
import os

with open('/home/gpirlogeanu/git_repos/multilingual_aligner/dataset/places205_manifests/english_test_seen_updated.json','r') as f:
    rows = f.readlines()

words_wanted = ['man','dog','ball','tree','mountain','water','beach','pool','road','building']

words_dict = {}
for word in words_wanted:
    if word not in words_dict.keys():
        words_dict[word] = 0

for row in rows:
    data = json.loads(row.strip())
    words_sample = data['text'].split()
    for word in words_wanted:
        if word in words_sample:
            words_dict[word] += 1
            
for key in words_dict:
    print(f"The word {key} has {words_dict[key]} appearances.")
    