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
from utils.utils import extract_segments_with_mapping, remap_boundary_dusted, filter_vad, write_pairs_disk
from utils.graphs import plot_histograms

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
model = Model.from_pretrained(
  "pyannote/segmentation-3.0", 
  use_auth_token="")
pipeline = VoiceActivityDetection(segmentation=model)
HYPER_PARAMETERS = {
  # remove speech regions shorter than that many seconds.
  "min_duration_on": 0.0,
  # fill non-speech regions shorter than that many seconds.
  "min_duration_off": 0.0
}
pipeline.instantiate(HYPER_PARAMETERS)

# DUSTED related parameters
gamma = 0.2
threshold = 4
min_duration = 0.2
gap = 1
#Choose if we write the dusted pairs on disk
write_disk = True
# Choose if we use VAD before/after or not at all!
vad_before = True
vad_after = False

with open(input_json,'r') as f:
    data = json.load(f)
    #rows = f.readlines()
    
audios_tagged = []
alignments = []

#for row in rows:
for entry in data['data']:
    #entry = json.loads(row.strip())
    audio_filepath = entry['wav']#['audio_filepath']
    audios_tagged.append(audio_filepath)
 
print(len(audios_tagged))
with open(input_vad,'r') as f:
    vad_dict = json.load(f)
    
codes_dict = {}
# Extract codes for 
for audio in tqdm(audios_tagged[:10]):
    codes_dict[audio] = {}
    xwav_orig, _ = torchaudio.load(audio)
    
    try:
        if vad_before:
            xwav, x_original_mapping = extract_segments_with_mapping(xwav_orig, vad_dict[audio],16000)
        xwav = xwav.unsqueeze(0).cuda()
        x = encode(hubert, xwav).squeeze().cpu().numpy()
    except:
        continue
    
    xcodes, xboundaries = segment(x, kmeans.cluster_centers_, gamma=gamma)
    
    codes_dict[audio]['wav_orig'] = xwav_orig
    codes_dict[audio]['codes'] = xcodes
    codes_dict[audio]['boundaries'] = xboundaries
    codes_dict[audio]['original_mapping'] = x_original_mapping
        
print(len(codes_dict.keys()))
# Save the dictionary
torch.save(codes_dict, out_embs)
