"""
extract_and_align_all_layers.py

For two audio files:
  1. Load both audio files
  2. Extract features from ALL NeMo Conformer encoder layers
  3. Compute cosine-similarity matrix per layer
  4. Plot a word-annotated heatmap using forced_alignments

Usage
-----
    python extract_and_align_all_layers.py \
        audio1.wav audio2.wav \
        --json dataset.json \
        --model ssl_conformer_large_e178.nemo \
        --outdir plots/

Requirements
------------
    pip install 'nemo_toolkit[asr]' torch torchaudio numpy matplotlib seaborn
"""

import os
import sys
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

try:
    import nemo.collections.asr as nemo_asr
except ImportError:
    sys.exit("NeMo not installed. Run: pip install 'nemo_toolkit[asr]'")


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

TARGET_SR   = 16_000
FRAME_SHIFT = 0.04


# ─────────────────────────────────────────────────────────────────────────────
# Audio helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_audio(path: str) -> torch.Tensor:
    wav, sr = torchaudio.load(path)
    if sr != TARGET_SR:
        wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    return wav


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_features(model, waveform: torch.Tensor, layer_idx: int,
                     device: torch.device) -> np.ndarray:

    layers   = model.encoder.layers
    n_layers = len(layers)

    if layer_idx < 0:
        layer_idx = n_layers + layer_idx
    if not (0 <= layer_idx < n_layers):
        raise ValueError(f"layer_idx {layer_idx} out of range")

    captured = {}

    def _hook(module, inp, out):
        tensor = out[0] if isinstance(out, (tuple, list)) else out
        captured["feat"] = tensor.detach().cpu()

    handle = layers[layer_idx].register_forward_hook(_hook)

    try:
        waveform  = waveform.to(device)
        audio_len = torch.tensor([waveform.shape[-1]], dtype=torch.long, device=device)

        model.eval()
        with torch.no_grad():
            proc_sig, proc_len = model.preprocessor(
                input_signal=waveform, length=audio_len
            )
            model.encoder(audio_signal=proc_sig, length=proc_len)
    finally:
        handle.remove()

    return captured["feat"].squeeze(0).numpy()


# ─────────────────────────────────────────────────────────────────────────────
# Similarity
# ─────────────────────────────────────────────────────────────────────────────

def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    return A @ B.T


# ─────────────────────────────────────────────────────────────────────────────
# Alignment helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_frame_range(word_alignment, frame_shift=FRAME_SHIFT):
    return [
        (word, int(start / frame_shift), int(end / frame_shift))
        for word, start, end, _ in word_alignment
    ]


def plot_frame_level_heatmap(
    similarity_matrix,
    tokens1,
    tokens2,
    ranges1,
    ranges2,
    title="",
    out_file="att.png",
):
    fig_w = max(8, len(ranges2) * 0.8)
    fig_h = max(6, len(ranges1) * 0.65)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sns.heatmap(
        similarity_matrix,
        cmap="jet",
        vmin=-1.0, vmax=1.0,
        ax=ax,
        cbar_kws={"label": "Cosine similarity"},
        xticklabels=False,
        yticklabels=False,
    )

    x_ticks  = [s + (e - s) / 2 for _, s, e in ranges2]
    x_labels = [w for w, _, _ in ranges2]
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, rotation=90, fontsize=7)

    y_ticks  = [s + (e - s) / 2 for _, s, e in ranges1]
    y_labels = [w for w, _, _ in ranges1]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=7)

    for _, s, _ in ranges2:
        ax.axvline(x=s, color="white", linewidth=0.4, alpha=0.5)
    for _, s, _ in ranges1:
        ax.axhline(y=s, color="white", linewidth=0.4, alpha=0.5)

    ax.set_xlabel("Audio 2")
    ax.set_ylabel("Audio 1")
    ax.set_title(title, fontsize=9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    plt.savefig(out_file, dpi=150)
    plt.close(fig)

    print(f"[plot] saved → {out_file}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("audio1")
    p.add_argument("audio2")
    p.add_argument("--json", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--outdir", default="plots")
    p.add_argument("--alignment-key", default="forced_alignments")
    return p.parse_args()


def stem(filepath: str) -> str:
    return Path(filepath).stem


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device: {device}")

    # Load JSON index
    index = {}
    with open(args.json) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                index[row["audio_filepath"]] = row

    if args.audio1 not in index or args.audio2 not in index:
        sys.exit("Audio not found in JSON")

    align1 = index[args.audio1][args.alignment_key]
    align2 = index[args.audio2][args.alignment_key]

    # Load model
    print("[info] Loading model...")
    model = nemo_asr.models.EncDecCTCModelBPE.restore_from(
        restore_path=args.model,
        map_location=device,
    )
    model.to(device).eval()

    n_layers = len(model.encoder.layers)
    print(f"[info] Total layers: {n_layers}")

    # Load audio
    wav1 = load_audio(args.audio1)
    wav2 = load_audio(args.audio2)

    ranges1 = get_frame_range(align1)
    ranges2 = get_frame_range(align2)

    filename1 = stem(args.audio1)
    filename2 = stem(args.audio2)

    # ── LOOP OVER ALL LAYERS ────────────────────────────────────────────────
    for layer_idx in range(n_layers):
        print(f"\n[info] Layer {layer_idx}")

        feats1 = extract_features(model, wav1, layer_idx, device)
        feats2 = extract_features(model, wav2, layer_idx, device)

        sim_matrix = cosine_sim_matrix(feats1, feats2)

        T1, T2 = feats1.shape[0], feats2.shape[0]

        r1 = [(w, min(s, T1-1), min(e, T1)) for w, s, e in ranges1]
        r2 = [(w, min(s, T2-1), min(e, T2)) for w, s, e in ranges2]

        out_file = os.path.join(
            args.outdir,
            f"att_layer{layer_idx}_{filename1}_{filename2}.png"
        )

        plot_frame_level_heatmap(
            sim_matrix,
            [r[0] for r in r1],
            [r[0] for r in r2],
            r1,
            r2,
            title=f"Layer {layer_idx}",
            out_file=out_file,
        )

    print(f"\n[done] Saved all layers to {args.outdir}")


if __name__ == "__main__":
    main()