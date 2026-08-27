import os
import json
import sys
from utils.metrics import calculate_delta, calculate_iou
import matplotlib.pyplot as plt
import numpy as np

input_file = sys.argv[1]
with open(input_file,'r') as f:
    rows = f.readlines()
    
alignments = []
for row in rows:
    data = json.loads(row.strip())
    for word in data['forced_alignments']:
        score = word[3]
        alignments.append(score)
    
mean_score = sum(alignments)/len(alignments)
print(len(alignments))
print(mean_score)