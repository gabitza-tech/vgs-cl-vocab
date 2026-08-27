import torch, torchaudio
import sys
import json
import os
import numpy as np
from tqdm import tqdm

from transformers import AutoModel, AutoProcessor


# ─────────────────────────────────────────────
# VAD FILTER
# ─────────────────────────────────────────────

def filter_vad(x, vad_segs, frame_shift=0.02):

    mask = np.zeros(x.shape[0], dtype=bool)

    if vad_segs is None:
        return x

    for start, end in vad_segs:
        s = int(start / frame_shift)
        e = int(end / frame_shift)
        mask[s:e + 1] = True

    x[~mask] = 0
    return x


# ─────────────────────────────────────────────
# ARGS
# ─────────────────────────────────────────────

input_json = sys.argv[1]
input_vad = sys.argv[2]
out_embs = sys.argv[3]
model_name = sys.argv[4]
layer = int(sys.argv[5]) if len(sys.argv) > 5 else 8


# ─────────────────────────────────────────────
# LOAD MODEL + PROCESSOR
# ─────────────────────────────────────────────

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"[info] loading model: {model_name}")

model = AutoModel.from_pretrained(model_name)

model.eval()
model.to(device)

try:
    processor = AutoProcessor.from_pretrained(model_name)
    print("[info] processor loaded")
except:
    processor = None
    print("[info] no processor needed")


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────

with open(input_json, 'r') as f:
    rows = [json.loads(line.strip()) for line in f if line.strip()]

audios_tagged = [r["audio_filepath"] for r in rows]

with open(input_vad, 'r') as f:
    vad_dict = json.load(f)


# ─────────────────────────────────────────────
# FEATURE STORAGE
# ─────────────────────────────────────────────

feats_dict = {}


# ─────────────────────────────────────────────
# EXTRACTION LOOP
# ─────────────────────────────────────────────

for audio in tqdm(audios_tagged):

    feats_dict[audio] = {}

    wav, sr = torchaudio.load(audio)
    wav = wav.mean(dim=0)  # mono

    wav = wav.unsqueeze(0).to(device)  # [1, T]

    try:
        with torch.no_grad():

            # ── processor path (most HF models) ──
            if processor is not None:
                inputs = processor(
                    wav.squeeze().cpu().numpy(),
                    sampling_rate=16000,
                    return_tensors="pt",
                    padding=True
                )
                input_values = inputs.input_values.to(device)
            else:
                input_values = wav

            outputs = model(
                input_values,
                output_hidden_states=True,
                return_dict=True
            )

        feats_layer = outputs.hidden_states[layer].squeeze(0).detach().cpu().numpy()

    except Exception as e:

        print(f"[warn] GPU failed for {audio}: {e}")

        # fallback CPU
        wav_cpu = wav.cpu()
        model = model.cpu()

        with torch.no_grad():
            outputs = model(
                wav_cpu,
                output_hidden_states=True,
                return_dict=True
            )

        feats_layer = outputs.hidden_states[layer].squeeze(0).cpu().numpy()

        model = model.to(device)

    # ── APPLY VAD ──
    vad_segs = vad_dict.get(audio, None)
    feats_filtered = filter_vad(feats_layer.copy(), vad_segs)

    # ── STORE ──
    feats_dict[audio]["feats_filtered"] = feats_filtered


# ─────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────

print(f"[info] saving {len(feats_dict)} embeddings → {out_embs}")

torch.save(feats_dict, out_embs)

print("[done]")