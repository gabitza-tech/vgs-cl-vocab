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

def filter_vad(x, vad_segs):
    """
    Zero out frames not in speech
    (VAD segments list: [(start_sec, end_sec), ...]).
    """
    # Frame hop after SSL encoder subsampling ~ 20ms
    hop = 0.04
    mask = np.zeros(x.shape[0], dtype=bool)
    for start, end in vad_segs:
        start_idx = int(start / hop)
        end_idx   = int(end   / hop)
        mask[start_idx:end_idx + 1] = True
    x[~mask] = 0
    return x

def main(input_json, vad_json, layer_idx, out_dir):
    
    if "_dev" in input_json:
        split = "dev"
    else:
        split = "test"
    
    if "PlacesHindi" in input_json:
        lang = "hindi"
    else:
        lang = "en"
    
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load NeMo SSL model
    ssl_model = SpeechEncDecSelfSupervisedModel.restore_from(restore_path="models/ssl_conformer_large_e178.nemo")
    ssl_model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ssl_model = ssl_model.to(device)

    # Prepare for hooking a specific layer
    layer_features = {}
    def hook_layer(name):
        def hook(module, inp, outp):
            # Save output: (1, frames, dim)
            layer_features[name] = outp.detach().cpu().squeeze(0).numpy()
        return hook

    # Only hook the requested layer
    hook_name = f"layers.{layer_idx}"
    for name, module in ssl_model.encoder.named_modules():
        if name == hook_name:
            module.register_forward_hook(hook_layer(name))
            break
    else:
        raise ValueError(f"Layer {hook_name} not found in model encoder")

    # Read inputs
    with open(input_json, "r") as f:
        rows = f.readlines()
    with open(vad_json, "r") as f:
        vad_info = json.load(f)

    feats_dict = {}
    for row in tqdm(rows):
        
        entry = json.loads(row.strip())
        audio_path = entry["audio_filepath"]
        audio_name = Path(audio_path).stem
        feats_dict[audio_path] = {}

        wav = load_audio(audio_path).to(device)

        with torch.no_grad():
            ssl_model.forward(input_signal=wav, input_signal_length=torch.tensor([wav.shape[-1]]).to(device))

        if hook_name not in layer_features:
            raise RuntimeError(f"No features for {hook_name}")

        feat = layer_features[hook_name]
        
        # L2 normalize each frame vector
        #norms = np.linalg.norm(feat, ord=2, axis=1, keepdims=True) + 1e-12
        feat_l2 = feat #/ norms

        # Filter with VAD
        vad_segments = vad_info.get(audio_path, [])
        feat_filt = filter_vad(feat_l2.copy(), vad_segments)

        # Save in memory and to disk
        #feats_dict[audio_path]['wav_orig'] = wav
        feats_dict[audio_path]['feats_filtered'] = feat_filt

    # Also save a full dict if needed
    dict_out = os.path.join(out_dir,f"conformer_ssl_{layer_idx}_feats-{lang}_{split}.pkl")
    torch.save(feats_dict, dict_out)
    print(f"\nSaved summary file: {dict_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_json", type=str)
    parser.add_argument("vad_json", type=str)
    parser.add_argument("layer", type=int)
    parser.add_argument("out_dir", type=str)
    args = parser.parse_args()

    main(
        args.input_json,
        args.vad_json,
        args.layer,
        args.out_dir
    )
