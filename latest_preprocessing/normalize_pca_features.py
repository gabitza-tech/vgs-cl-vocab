import torch
import numpy as np
import sys
from sklearn.decomposition import PCA
from tqdm import tqdm
import json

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

input_feats = sys.argv[1]    # input .pt
output_feats = sys.argv[2]   # output .pt
input_vad = sys.argv[3]
pca_dim = 350
eps = 1e-8

with open(input_vad,'r') as f:
    vad_dict = json.load(f)

# ----------------------------
# Load feature dict
# ----------------------------
feats_dict = torch.load(input_feats)

# ----------------------------
# Stack all frames
# ----------------------------
all_feats = []
lengths = {}
order = []

for audio, data in feats_dict.items():
    feats = data["feats_filtered"]  # (T, 768)
    all_feats.append(feats)
    lengths[audio] = feats.shape[0]
    order.append(audio)

all_feats = np.vstack(all_feats)  # (N, 768)
print("Total frames:", all_feats.shape[0])

# ----------------------------
# Global mean / variance
# ----------------------------
global_mean = all_feats.mean(axis=0, keepdims=True)
global_std = all_feats.std(axis=0, keepdims=True)

all_feats_norm = (all_feats - global_mean) / (global_std + eps)

# ----------------------------
# Global PCA
# ----------------------------
pca = PCA(n_components=pca_dim, svd_solver="auto", random_state=0)
all_feats_pca = pca.fit_transform(all_feats_norm)  # (N, 350)

print("PCA done. Explained variance:",
      pca.explained_variance_ratio_.sum())

# ----------------------------
# Split back per file
# ----------------------------
out_dict = {}
idx = 0

for audio in tqdm(order):
    T = lengths[audio]
    wav_orig = feats_dict[audio]["wav_orig"]
    feats_pca_filtered = filter_vad(all_feats_pca[idx:idx + T].copy(),vad_dict[audio])
    out_dict[audio] = {
        "wav_orig": wav_orig,
        "feats_filtered": feats_pca_filtered
    }
    idx += T

# ----------------------------
# Save output
# ----------------------------
torch.save(out_dict, output_feats)
print("Saved:", output_feats)
