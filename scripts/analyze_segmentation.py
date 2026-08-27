import os
import json
import sys
from utils.metrics import calculate_delta, calculate_iou
import matplotlib.pyplot as plt
import numpy as np

input_file = sys.argv[1]
with open(input_file,'r') as f:
    rows = f.readlines()

iou_list = []
delta_start_list = []
delta_end_list = []
delta_list = []
detected_list = []
word_duration_list = []

words = {}
count_ref_words = 0
for row in rows:
    data = json.loads(row.strip())
    
    gt_dict = {item[0]: item[1:3] for item in data['gt_alignments']}
    fa_dict = {item[0]: item[1:4] for item in data['forced_alignments']}
    
    count_ref_words += len(gt_dict.keys())
    # Should process some words from fa_dict to be compound if consecutive (should look on keywords list)
    # .....
    
    # Find common words
    common_words = set(gt_dict.keys()).intersection(fa_dict.keys())
        
    # Calculate IoU for each common word
    iou_results = {}
    for word in common_words:
        if word not in words.keys():
            words[word] = {}
            words[word]['iou'] = []
            words[word]['delta_start'] = []
            words[word]['delta_end'] = []
            words[word]['delta'] = []
            words[word]['detected'] = []
        
        
        #print(word)
        gt_start, gt_end = gt_dict[word]
        fa_start, fa_end, score = fa_dict[word]
        
        iou = calculate_iou(gt_start, gt_end, fa_start, fa_end)
        delta_start, delta_end, delta = calculate_delta(gt_start, gt_end, fa_start, fa_end)
        
        real_duration = gt_end-gt_start
        if delta < 0.04:
            detected = 1
        else: 
            detected = 0
        
        iou_list.append(iou)
        delta_start_list.append(delta_start)
        delta_end_list.append(delta_end)
        delta_list.append(delta)
        detected_list.append(detected)
        word_duration_list.append(real_duration)
        
        words[word]['iou'].append(iou)
        words[word]['delta_start'].append(delta_start)
        words[word]['delta_end'].append(delta_end)
        words[word]['delta'].append(delta)
        words[word]['detected'].append(detected)
        
iou_avg = sum(iou_list)/len(iou_list)
delta_start_avg = sum(delta_start_list)/len(delta_start_list)
delta_end_avg = sum(delta_end_list)/len(delta_end_list)
delta_avg = sum(delta_list)/len(delta_list)
detected_avg = sum(detected_list)/len(detected_list)
duration_avg = sum(word_duration_list)/len(word_duration_list)

print(f"IoU Average: {iou_avg}")
print(f"Delta Start Average: {delta_start_avg}s")
print(f"Delta End Average: {delta_end_avg}s")
print(f"Delta Average: {delta_avg}s")
print(f"Number of unique words: {len(words.keys())}")
print(f"Min Delta: {min(delta_list)}s")
print(f"Number of total words with ref alignments: {count_ref_words}")
print(f"Accuracy over all words:{detected_avg}")
print(f"Average word duration:{duration_avg}")

out = {}
for key in words.keys():
    out[key]={}
    out[key]['appearances'] = len(words[key]['iou'])
    out[key]['iou_avg'] = sum(words[key]['iou'])/len(words[key]['iou'])
    out[key]['delta_start_avg'] = sum(words[key]['delta_start'])/len(words[key]['delta_start'])
    out[key]['delta_end_avg'] = sum(words[key]['delta_end'])/len(words[key]['delta_end'])
    out[key]['delta_avg'] = sum(words[key]['delta'])/len(words[key]['delta'])
    out[key]['acc'] = sum(words[key]['detected'])/len(words[key]['detected'])
    out[key]['min_iou'] = min(words[key]['iou'])
    out[key]['min_delta_start'] = min(words[key]['delta_start'])
    out[key]['min_delta_end'] = min(words[key]['delta_end'])
    out[key]['min_delta'] = min(words[key]['delta'])
    out[key]['max_delta'] = max(words[key]['delta'])

with open('results_analysis.json','w') as f:
    json.dump(out,f,indent=4)
    
iou_avg = [out[word]["iou_avg"] for word in words.keys()]
delta_avg = [out[word]["delta_avg"] for word in words.keys()]

# Plotting the histograms
x = np.arange(len(words))  # the label locations
width = 0.35  # the width of the bars

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

# Histogram for IoU
ax1.bar(words.keys(), iou_avg, color='skyblue')
ax1.set_title('Mean IoU by Word')
ax1.set_xlabel('Word')
ax1.set_ylabel('Mean IoU')

# Histogram for Delta
ax2.bar(words.keys(), delta_avg, color='lightcoral')
ax2.set_title('Mean Delta by Word')
ax2.set_xlabel('Word')
ax2.set_ylabel('Mean Delta')

# Adjust layout
fig.tight_layout()

plt.savefig('out_histograms.png')
