import torch, torchaudio
import sys
import json
import os
from scipy.io.wavfile import write
import wave
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from matplotlib.patches import Rectangle
# instantiate the model
from pyannote.audio import Model
from pyannote.audio.pipelines import VoiceActivityDetection
# local imports
from utils.utils import extract_segments_with_mapping, filter_vad, write_pairs_disk

input_json = sys.argv[1]
input_vad = sys.argv[2]
out_embs = sys.argv[3]

"""
Setup MODELS for DUSTED and VAD
"""
hubert, encode = torch.hub.load("bshall/dusted:main", "hubert", language="english", trust_repo=True)
hubert = hubert.cuda()
kmeans, segment = torch.hub.load("bshall/dusted:main", "kmeans", language="english", trust_repo=True)
sim, match = torch.hub.load("bshall/dusted:main", "dusted", trust_repo=True)

# DUSTED related parameters
gamma = 0.2
#Choose if we write the dusted pairs on disk
write_disk = True
# Choose if we use VAD before/after or not at all!
vad_before = True
vad_after = False

with open(input_json,'r') as f:
    #data = json.load(f)
    rows = f.readlines()
    
audios_tagged = []
alignments = []

#input_dir = data['audio_base_path']

for row in rows:
#for entry in data['data']:
    entry = json.loads(row.strip())
    #audio_filepath = os.path.join(input_dir,entry['wav'])#
    audio_filepath = entry['audio_filepath']
    audios_tagged.append(audio_filepath)
 
print(len(audios_tagged))
with open(input_vad,'r') as f:
    vad_dict = json.load(f)
    
codes_dict = {}
# Extract codes for 
for audio in tqdm(audios_tagged):
    codes_dict[audio] = {}
    xwav_orig, _ = torchaudio.load(audio)
    
    try:
        if audio not in vad_dict.keys():
            print('WHATTT')
            print(audio)
            exit(0)
        if vad_before:
            xwav, x_original_mapping = extract_segments_with_mapping(xwav_orig, vad_dict[audio],16000)
        xwav = xwav.unsqueeze(0).cuda()
        x = encode(hubert, xwav).squeeze().cpu().numpy()
    except:
        print(f"ERROR {audio}")
        print(vad_dict[audio])
        continue

    try:
        xcodes, xboundaries = segment(x, kmeans.cluster_centers_, gamma=gamma)
    except: 
        print(f"CODES ERROR {audio}")

    codes_dict[audio]['wav_orig'] = xwav_orig
    codes_dict[audio]['codes'] = xcodes
    codes_dict[audio]['boundaries'] = xboundaries
    codes_dict[audio]['original_mapping'] = x_original_mapping
        
print(len(codes_dict.keys()))
# Save the dictionary
torch.save(codes_dict, out_embs)