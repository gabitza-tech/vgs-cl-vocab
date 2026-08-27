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
# Load model directly
from transformers import AutoModel

def filter_vad(x,vad_segs):
    # Create a mask: start with all zeros (False), mark speech frames as True
    mask = np.zeros(x.shape[0], dtype=bool)
    for start, end in vad_segs:
        start = int(start/0.02)#start*16000)
        end = int(end/0.02)#*16000)
        mask[start:end + 1] = True  # Include the 'end' frame
    # Zero out non-speech frames
    x[~mask] = 0
    
    return x

input_json = sys.argv[1]
input_vad = sys.argv[2]
out_embs = sys.argv[3]


#processor = AutoProcessor.from_pretrained("utter-project/mHuBERT-147")
model = AutoModel.from_pretrained("utter-project/mHuBERT-147")
model.eval()
model.cuda()

#Choose if we write the dusted pairs on disk
write_disk = True
# Choose if we use VAD before/after or not at all!
vad = True

with open(input_json,'r') as f:
    #data = json.load(f)
    rows = f.readlines()
    
audios_tagged = []
alignments = []

#input_dir = data['audio_base_path']

for row in rows:
#for entry in data['data']:
    entry = json.loads(row.strip())
    #audio_filepath = os.path.join(input_dir,entry['wav'])#['audio_filepath']
    audio_filepath = entry['audio_filepath']
    audios_tagged.append(audio_filepath)
  
with open(input_vad,'r') as f:
    vad_dict = json.load(f)
    
feats_dict = {}
# Extract codes for 
for audio in tqdm(audios_tagged):
    feats_dict[audio] = {}
    xwav_orig, _ = torchaudio.load(audio)
    xwav_orig = xwav_orig.mean(dim=0)        # mono
    xwav_orig = xwav_orig.unsqueeze(0).cuda()  # [1, T]

    try:
        with torch.no_grad():
            outputs = model(
                xwav_orig,
                output_hidden_states=True,
                return_dict=True
            )
        feats_orig = outputs.hidden_states[8].squeeze(0).detach().cpu().numpy()
        feats = filter_vad(feats_orig.copy(),vad_dict[audio])
        feats_dict[audio]['wav_orig'] = xwav_orig
        feats_dict[audio]['feats_filtered'] = feats

    except Exception as e:
        print(e)
        
        xwav_orig = xwav_orig.cpu()
        model = model.cpu()
        with torch.no_grad():
            outputs = model(
                    xwav_orig,
                    output_hidden_states=True,
                    return_dict=True
                )
        feats_orig = outputs.hidden_states[8].squeeze(0).cpu().numpy()
        feats = filter_vad(feats_orig.copy(),vad_dict[audio])
        model = model.cuda()

        #feats_dict[audio]['wav_orig'] = xwav_orig
        feats_dict[audio]['feats_filtered'] = feats
        
print(len(feats_dict.keys()))
# Save the dictionary
torch.save(feats_dict, out_embs)