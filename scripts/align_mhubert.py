"""
align_hf_speech_models_all_layers_vad.py

- Works with HuggingFace speech models:
    * utter-project/mHuBERT-147
    * facebook/hubert-base-ls960
    * facebook/wav2vec2-base-960h
    * etc.
- Extracts ALL hidden layers
- Applies VAD per layer
- Computes cosine similarity
- Uses JSON forced_alignments
"""

import os
import json
import argparse
from pathlib import Path

import numpy as np
import torch
import torchaudio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from transformers import AutoModel, AutoProcessor


TARGET_SR = 16000
FRAME_SHIFT = 0.02


# ─────────────────────────────────────────────
# AUDIO
# ─────────────────────────────────────────────

def load_audio(path):
    wav, sr = torchaudio.load(path)

    if sr != TARGET_SR:
        wav = torchaudio.functional.resample(wav, sr, TARGET_SR)

    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    return wav


# ─────────────────────────────────────────────
# VAD
# ─────────────────────────────────────────────

def filter_vad(x, vad_segs):
    if vad_segs is None:
        return x

    mask = np.zeros(x.shape[0], dtype=bool)

    for start, end in vad_segs:
        s = int(start / FRAME_SHIFT)
        e = int(end / FRAME_SHIFT)
        mask[s:e + 1] = True

    x[~mask] = 0
    return x


# ─────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────

def extract_all_layers(model, processor, wav, vad, device):

    wav = wav.squeeze().cpu().numpy()

    # Some models need processor, some don't
    if processor is not None:
        inputs = processor(
            wav,
            sampling_rate=TARGET_SR,
            return_tensors="pt",
            padding=True
        )
        input_values = inputs.input_values.to(device)
    else:
        input_values = torch.tensor(wav).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(
            input_values,
            output_hidden_states=True,
            return_dict=True
        )

    hidden_states = outputs.hidden_states

    feats_all = []

    for i, h in enumerate(hidden_states):
        x = h.squeeze(0).detach().cpu().numpy()
        x = filter_vad(x.copy(), vad)
        feats_all.append(x)

    return feats_all


# ─────────────────────────────────────────────
# COSINE
# ─────────────────────────────────────────────

def cosine_sim(A, B):
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    return A @ B.T


# ─────────────────────────────────────────────
# ALIGNMENTS
# ─────────────────────────────────────────────

def get_frame_range(alignment):
    return [
        (w, int(s / FRAME_SHIFT), int(e / FRAME_SHIFT))
        for w, s, e, *_ in alignment
    ]


# ─────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────

def plot(sim, r1, r2, title, out_file):

    fig_w = max(8, len(r2) * 0.8)
    fig_h = max(6, len(r1) * 0.65)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sns.heatmap(sim, cmap="jet", vmin=-1, vmax=1, ax=ax)

    if r2:
        ax.set_xticks([s + (e - s) / 2 for _, s, e in r2])
        ax.set_xticklabels([w for w, _, _ in r2], rotation=90, fontsize=7)

    if r1:
        ax.set_yticks([s + (e - s) / 2 for _, s, e in r1])
        ax.set_yticklabels([w for w, _, _ in r1], fontsize=7)

    ax.set_title(title)

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("audio1")
    p.add_argument("audio2")

    p.add_argument("--model", required=True,
                   help="HF model name or local path")
    p.add_argument("--json", required=True)
    p.add_argument("--vad", required=True)
    p.add_argument("--outdir", default="plots")

    return p.parse_args()


def stem(p):
    return Path(p).stem


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[info] device:", device)

    # JSON
    index = {}
    with open(args.json) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                index[row["audio_filepath"]] = row

    # VAD
    with open(args.vad) as f:
        vad_dict = json.load(f)

    r1 = get_frame_range(index[args.audio1]["forced_alignments"])
    r2 = get_frame_range(index[args.audio2]["forced_alignments"])

    vad1 = vad_dict.get(args.audio1)
    vad2 = vad_dict.get(args.audio2)

    # MODEL
    print(f"[info] loading model: {args.model}")
    model = AutoModel.from_pretrained(args.model)
    model.to(device).eval()

    # Try processor (optional)
    try:
        processor = AutoProcessor.from_pretrained(args.model)
        print("[info] processor loaded")
    except:
        processor = None
        print("[info] no processor needed")

    # AUDIO
    wav1 = load_audio(args.audio1)
    wav2 = load_audio(args.audio2)

    # FEATURES
    feats1_all = extract_all_layers(model, processor, wav1, vad1, device)
    feats2_all = extract_all_layers(model, processor, wav2, vad2, device)

    print("[info] layers:", len(feats1_all))

    base1 = stem(args.audio1)
    base2 = stem(args.audio2)

    for i in range(len(feats1_all)):

        sim = cosine_sim(feats1_all[i], feats2_all[i])

        out_file = os.path.join(
            args.outdir,
            f"{args.model.replace('/', '_')}_layer{i}_{base1}_{base2}.png"
        )

        plot(sim, r1, r2, f"{args.model} | layer {i}", out_file)

        print(f"[saved] layer {i}")

    print("[done]")


if __name__ == "__main__":
    main()