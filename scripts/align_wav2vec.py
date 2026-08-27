"""
extract_and_align_wav2vec2_fairseq_all_layers.py

- Works with CLSRIL / Fairseq wav2vec2 .pt models
- Extracts ALL encoder layers via forward hooks
- Computes cosine similarity per layer
- Uses JSON forced alignments for word-level axes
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

import fairseq


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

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
# MODEL
# ─────────────────────────────────────────────

def load_model(path, device):
    models, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task([path])
    model = models[0]

    model.to(device)
    model.eval()

    return model


# ─────────────────────────────────────────────
# FEATURE EXTRACTION (FIXED VIA HOOKS)
# ─────────────────────────────────────────────

def extract_all_layers(model, wav, device):

    wav = wav.to(device)

    encoder_layers = model.encoder.layers
    n_layers = len(encoder_layers)

    captured = {}

    def make_hook(i):
        def hook(module, inp, out):
            x = out[0] if isinstance(out, (tuple, list)) else out
            captured[i] = x.detach().cpu()
        return hook

    handles = []

    for i in range(n_layers):
        handles.append(encoder_layers[i].register_forward_hook(make_hook(i)))

    with torch.no_grad():
        model(wav, padding_mask=None, mask=False)

    for h in handles:
        h.remove()

    feats = []

    for i in range(n_layers):
        x = captured[i]

        # (T, B, D) → (T, D)
        if x.dim() == 3:
            x = x[:, 0, :]

        feats.append(x.numpy())

    return feats


# ─────────────────────────────────────────────
# COSINE SIM
# ─────────────────────────────────────────────

def cosine_sim(A, B):
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    return A @ B.T


# ─────────────────────────────────────────────
# JSON ALIGNMENTS
# ─────────────────────────────────────────────

def get_frame_range(alignment):
    if not alignment:
        return []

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

    sns.heatmap(
        sim,
        cmap="jet",
        vmin=-1,
        vmax=1,
        ax=ax,
        cbar_kws={"label": "cosine similarity"}
    )

    if r2:
        ax.set_xticks([s + (e - s) / 2 for _, s, e in r2])
        ax.set_xticklabels([w for w, _, _ in r2], rotation=90, fontsize=7)

    if r1:
        ax.set_yticks([s + (e - s) / 2 for _, s, e in r1])
        ax.set_yticklabels([w for w, _, _ in r1], fontsize=7)

    for _, s, _ in r2:
        ax.axvline(s, color="white", linewidth=0.3, alpha=0.5)

    for _, s, _ in r1:
        ax.axhline(s, color="white", linewidth=0.3, alpha=0.5)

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
    p.add_argument("--model", required=True)
    p.add_argument("--json", required=True)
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

    # ── load JSON ─────────────────────────────
    index = {}
    with open(args.json) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                index[row["audio_filepath"]] = row

    if args.audio1 not in index or args.audio2 not in index:
        raise ValueError("Audio not found in JSON")

    r1 = get_frame_range(index[args.audio1].get("forced_alignments", []))
    r2 = get_frame_range(index[args.audio2].get("forced_alignments", []))

    # ── model ─────────────────────────────
    print("[info] loading model")
    model = load_model(args.model, device)

    # ── audio ─────────────────────────────
    wav1 = load_audio(args.audio1)
    wav2 = load_audio(args.audio2)

    # ── extract layers ─────────────────────
    feats1_all = extract_all_layers(model, wav1, device)
    feats2_all = extract_all_layers(model, wav2, device)

    print("[info] layers:", len(feats1_all))

    base1 = stem(args.audio1)
    base2 = stem(args.audio2)

    # ── per layer ─────────────────────────
    for i in range(len(feats1_all)):

        f1 = feats1_all[i]
        f2 = feats2_all[i]

        sim = cosine_sim(f1, f2)

        T1, T2 = f1.shape[0], f2.shape[0]

        r1c = [(w, min(s, T1-1), min(e, T1)) for w, s, e in r1]
        r2c = [(w, min(s, T2-1), min(e, T2)) for w, s, e in r2]

        out_file = os.path.join(
            args.outdir,
            f"att_layer{i}_{base1}_{base2}.png"
        )

        plot(sim, r1c, r2c, f"Layer {i}", out_file)

        print(f"[saved] layer {i}")

    print("[done]")


if __name__ == "__main__":
    main()