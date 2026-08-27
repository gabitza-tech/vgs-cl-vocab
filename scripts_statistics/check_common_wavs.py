import json
import os
import sys

input1 = sys.argv[1]
input2 = sys.argv[2]

with open(input1, 'r') as f:
    lines1 = f.readlines()

with open(input2, 'r') as f:
    lines2 = f.readlines()

audios1 = []
audios2 = []

for row in lines1:
    data = json.loads(row.strip())
    audios1.append(data['image_filepath'])
    
for row in lines2:
    data = json.loads(row.strip())
    audios2.append(data['image_filepath'])
    
common = set(audios1) & set(audios2)

print("Number of common audio filepaths:", len(common))