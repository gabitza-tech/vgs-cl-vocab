import argparse
import json
import os
from pathlib import Path

import torch
import torchaudio
import numpy as np
from tqdm import tqdm

from nemo.collections.asr.models.ssl_models import SpeechEncDecSelfSupervisedModel

def load_audio(audio_path):
    wav, sr = torchaudio.load(str(audio_path))
    if sr != 16000:
        wav = torchaudio.transforms.Resample(sr, 16000)(wav)
    return wav

def filter_vad(x, vad_segs, hop=0.04):
    """
    Zero out frames not in speech (VAD segments in seconds).
    Each frame corresponds to approx hop seconds after encoder downsampling.
    """
    mask = np.zeros(x.shape[0], dtype=bool)
    for start, end in vad_segs:
        start_idx = int(start / hop)
        end_idx   = int(end   / hop)
        mask[start_idx:end_idx + 1] = True
    x[~mask] = 0
    return x

def main(input_json, vad_json, out_dir):

    # Determine dataset split + language from filename
    split = "dev" if "_dev" in input_json else "test"
    lang  = "hindi" if "PlacesHindi" in input_json else "en"

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load NeMo SSL model
    model_path = "models/ssl_conformer_large_e178.nemo"
    print(f"Loading SSL model from: {model_path}")
    ssl_model = SpeechEncDecSelfSupervisedModel.restore_from(restore_path=model_path)
    ssl_model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ssl_model.to(device)

    # Read input manifest
    with open(input_json, "r") as f:
        rows = [json.loads(line.strip()) for line in f]

    # Read VAD segments JSON
    with open(vad_json, "r") as f:
        vad_info = json.load(f)

    all_feats = {}
    model_stem = Path(model_path).stem

    for entry in tqdm(rows):
        audio_path = entry["audio_filepath"]
        audio_name = Path(audio_path).stem

        # Load audio
        wav = load_audio(audio_path).to(device)

        # Forward pass through SSL model
        with torch.no_grad():
            _,_,feat,feat_len = ssl_model.forward(
                input_signal=wav,
                input_signal_length=torch.tensor([wav.shape[-1]]).to(device)
            )
            
        # Squeeze and convert to numpy
        feat = feat.squeeze(0).cpu().numpy().T  # (frames, dims)
        
        # L2 normalize each frame vector
        norms = np.linalg.norm(feat, ord=2, axis=1, keepdims=True) + 1e-12
        feat_norm = feat# / norms

        # Filter with VAD
        vad_segments = vad_info.get(audio_path, [])
        feat_filtered = filter_vad(feat_norm.copy(), vad_segments)

        # Store
        all_feats[audio_path] = {
            "feats_filtered": feat_filtered,
            #"wav_orig": wav
        }

    # Save all features as a single pickle
    out_name = f"{model_stem}_encoder_feats-{lang}_{split}.pkl"
    out_file = out_dir / out_name
    torch.save(all_feats, out_file)

    print(f"\nSaved summary file: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_json", type=str, help="JSON manifest with audio file paths")
    parser.add_argument("vad_json", type=str, help="JSON containing VAD segments for each audio")
    parser.add_argument("out_dir", type=str, help="Directory to save output features")
    args = parser.parse_args()

    main(args.input_json, args.vad_json, args.out_dir)
