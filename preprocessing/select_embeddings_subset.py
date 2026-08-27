import sys
import pickle as pkl
import json
import torch

input_json = sys.argv[1]
input_embs = sys.argv[2]

output_embs = sys.argv[3]

with open(input_json,'r') as f:
    rows =f.readlines()
    
extracted_codes = torch.load(input_embs)

output_codes = {}
for row in rows:
    data = json.loads(row.strip())
    filepath = data['audio_filepath']
    
    output_codes[filepath] = extracted_codes[filepath]
    
print(len(output_codes.keys()))
# Save the dictionary
torch.save(output_codes, output_embs)