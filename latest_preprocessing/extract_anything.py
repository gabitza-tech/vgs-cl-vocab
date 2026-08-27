import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F
import torchaudio

from transformers import AutoModel, Wav2Vec2FeatureExtractor
import torch, torchaudio
import sys
import json
import os
import numpy as np
from tqdm import tqdm
from utils.utils import CL2N_extracted_feats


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

def load_audio(audio_path, preprocess = False):
    wav, sr = torchaudio.load(str(audio_path))
    if preprocess:
        wav = F.layer_norm(wav, wav.shape)
        pad_total = 400 - 320
        wav = F.pad(wav, (pad_total // 2, pad_total // 2))
    return wav, sr

model_paths = {
    "wavlm_large": "microsoft/wavlm-large",
    "wavlm_base": "microsoft/wavlm-base",
    "wavlm_base_plus": "microsoft/wavlm-base-plus",
    "wavlm_large_plus": "microsoft/wavlm-large-plus",
    "hubert_en_base": "facebook/hubert-base-ls960",
    "hubert_en_large": "facebook/hubert-large-ls960-ft",
    "hubert_en_large_ssl": "facebook/hubert-large-ll60k",
    "mhubert": "utter-project/mHuBERT-147",
    "Chinese-HuBERT-base": "TencentGameMate/chinese-hubert-base",
    "Chinese-HuBERT-large": "TencentGameMate/chinese-hubert-large"
}
    
def extract_with_transformers(input_json, model_name, input_vad, layer, out_dir):
    
    if "_dev" in input_json:
        split = "dev"
    else:
        split = "test"
    
    if "PlacesHindi" in input_json:
        lang = "hindi"
    else:
        lang = "en"

    with open(input_json,'r') as f:
        rows = f.readlines()
        
    # LOAD DATASET 
    audios_tagged = []
    for row in rows:
        entry = json.loads(row.strip())
        audio_filepath = entry['audio_filepath']
        audios_tagged.append(audio_filepath)
    
    with open(input_vad,'r') as f:
        vad_dict = json.load(f)
    
    out_embs = os.path.join(out_dir,f"{model_name}_{layer}_feats-{lang}_{split}.pkl")
    print(out_embs)
    
    # LOAD MODEL
    model_path = model_paths.get(model_name, model_name)
    if model_path == model_name:
        raise ValueError(f"Model name {model_name} not recognized and no path provided.")
    
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_path)
    wavlm_model = AutoModel.from_pretrained(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wavlm_model.to(device)

    feats_dict = {}
    for audio in tqdm(audios_tagged):
        feats_dict[audio] = {}
        
        wav, sr = load_audio(audio, preprocess=False)
        
        inputs = feature_extractor(wav.squeeze(0).cpu().numpy(), sampling_rate=sr, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(device)
        with torch.inference_mode():
            outputs = wavlm_model(input_values, output_hidden_states=True)
            hidden_states = outputs.hidden_states
        
        encoding = hidden_states[layer].squeeze(0).cpu().numpy()
        
        #feats_dict[audio]['wav_orig'] = wav
        feats_dict[audio]['feats_filtered'] = encoding
    
    print("NORMALIZE.")
    # Step 2: Normalize globally across all audios
    normalized_feats_dict = CL2N_extracted_feats(
        {k: {'feats_filtered': feats_dict[k]['feats_filtered']} for k in feats_dict},  # feed raw embeddings
        use_mean=True,
        use_std=False,
        device=torch.device('cpu')
    )

    print("VAD FILTER")
    # Step 3: Apply VAD filtering after normalization
    for audio in feats_dict:
        normalized_feats = normalized_feats_dict[audio]  # Tensor
        feats_filtered = filter_vad(normalized_feats.cpu().numpy(), vad_dict[audio])
        
        feats_dict[audio]['feats_filtered'] = feats_filtered  # store final filtered feats    
        
    torch.save(feats_dict,out_embs)


if __name__ == "__main__":
    input_json = sys.argv[1]
    model_name = sys.argv[2]
    input_vad = sys.argv[3]
    layer = int(sys.argv[4])
    out_dir = sys.argv[5]
    
    extract_with_transformers(input_json, model_name, input_vad, layer, out_dir)

