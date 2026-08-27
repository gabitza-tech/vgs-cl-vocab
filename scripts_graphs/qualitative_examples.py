"""
SCRIPT TO CREATE QUALITATIVE EXAMPLES FIGURES
Plots:
    - image
    - waveform
    - histogram / CFA scores

Compares:
    1. WITHOUT Negative Mining (NM=False)
    2. WITH Negative Mining (NM=True)

Adapted from the old English qualitative plotting script
to work with the new CFA pipeline and multilingual setup
(Hindi / Yoruba / English).

USAGE:
python qualitative_examples.py \
    dataset.jsonl \
    cfa_dir_without_nm \
    cfa_dir_with_nm \
    vocab.tsv \
    hindi \
    output_dir \
    word

Example:
python qualitative_examples.py \
    dev.jsonl \
    outputs/no_nm \
    outputs/with_nm \
    hindi_vocab.tsv \
    hindi \
    qualitative_figures \
    किताब
"""

import os
import sys
import json
import pickle
import numpy as np

# local imports
from utils.utils import (
    get_filtered_segments_cfa_neg_mining,
    get_groundtruth_force_aligns,
    get_groundtruth_force_aligns_hindi,
    get_groundtruth_force_aligns_yoruba,
    write_seg_disk,
    compute_histogram_cfa_neg_mining
)

from utils.metrics import evaluate

from utils.graphs import plot_histogram_with_waveform_image

def plot_histogram_with_waveform_image_dual(
    utterance_paths,
    utterance_segments,
    image_path,
    word,
    states,
    input_dataset,
    json_data,
    bin_size=0.02,
    fig_width=15,
    fig_height=22,
    histogram_dir="output",
    th_local=0.7,
    th_global=0.6,
    min_duration_local=0.2,
    min_duration_global=0.2,
    left_collar=1,
    right_collar=1,
):
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import matplotlib.image as mpimg
    from scipy.io import wavfile

    audio_path_no_nm, audio_path_nm = utterance_paths
    
    sr, audio_no_nm = wavfile.read(audio_path_no_nm)
    duration_no_nm = len(audio_no_nm) / sr
    
    sr, audio_nm = wavfile.read(audio_path_nm)
    duration_nm = len(audio_nm) / sr

    seg_no_nm, seg_nm = utterance_segments
    
    interval_no_nm = [max(seg_no_nm[0] - left_collar,0), min(seg_no_nm[1] + right_collar,duration_no_nm)]
    interval_nm = [max(seg_nm[0] - left_collar,0), min(seg_nm[1] + right_collar,duration_nm)]
    
    state_no_nm, state_nm = states

    # -------------------------
    # HISTOGRAMS
    # -------------------------
    hist_no_nm = compute_histogram_cfa_neg_mining(
        json_data,
        input_dataset,
        th_local=th_local,
        th_global=th_global,
        min_dur_local=min_duration_local,
        min_dur_global=min_duration_global,
        neg_mining=False,
    ).get(audio_path_no_nm)

    hist_nm = compute_histogram_cfa_neg_mining(
        json_data,
        input_dataset,
        th_local=th_local,
        th_global=th_global,
        min_dur_local=min_duration_local,
        min_dur_global=min_duration_global,
        neg_mining=True,
    ).get(audio_path_nm)

    if hist_no_nm is None or hist_nm is None:
        print("Missing histograms")
        return

    # -------------------------
    # AUDIO LOADER
    # -------------------------
    def load_audio(path, seg):
        sr, audio = wavfile.read(path)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        s, e = seg
        start = int(s * sr)
        end = int(e * sr)

        audio_seg = audio[start:end]
        time = np.linspace(s, e, len(audio_seg))
        return audio_seg, time, sr

    # -------------------------
    # WAVEFORM
    # -------------------------
    def plot_wave(ax, audio, time, seg, highlight, color):
        s, e = seg
        hs, he = highlight

        mask_l = time < hs
        mask_m = (time >= hs) & (time <= he)
        mask_r = time > he

        ax.plot(time[mask_l], audio[mask_l], color="gray", linewidth=7)
        ax.plot(time[mask_m], audio[mask_m], color=color, linewidth=10)
        ax.plot(time[mask_r], audio[mask_r], color="gray", linewidth=7)

        ax.set_xlim(s, e)
        ax.axis("off")

    # -------------------------
    # HISTOGRAM (FIXED TEXT ALIGNMENT)
    # -------------------------
    def plot_hist(ax, hist, seg, highlight, color):

        vals = hist["list"]
        aligns = hist["alignments"]

        s, e = seg
        hs, he = highlight

        start_bin = int(s / bin_size)
        end_bin = int(e / bin_size)

        n_bins = len(vals)

        safe_start = max(0, min(start_bin, n_bins - 1))
        safe_end = max(safe_start + 1, min(end_bin, n_bins))

        y_vals = vals[safe_start:safe_end]
        x_vals = np.linspace(s, e, len(y_vals))

        ax.plot(x_vals, y_vals, color="gray", linewidth=7)

        # highlight segment
        hs_bin = int(hs / bin_size)
        he_bin = int(he / bin_size)

        hs_bin = max(safe_start, min(hs_bin, n_bins - 1))
        he_bin = max(hs_bin + 1, min(he_bin, n_bins))

        if he_bin > hs_bin:
            ax.plot(
                np.linspace(hs, he, he_bin - hs_bin),
                vals[hs_bin:he_bin],
                color=color,
                linewidth= 15,
            )

        ymax = max(y_vals) if len(y_vals) > 0 else 1

        # -------------------------
        # ALIGNMENTS (FIXED TEXT POSITIONING)
        # -------------------------
        for w, st, en, _ in aligns:
            if st < s or en > e:
                continue

            ax.axvline(st, color="gray", linestyle="--", linewidth=4)
            ax.axvline(en, color="gray", linestyle="--", linewidth=4)

            ax.text(
                (st + en) / 2,
                0.5,  # 🔥 fixed vertical position
                w.upper(),
                transform=ax.get_xaxis_transform(),  # 🔥 prevents floating/out-of-bounds
                ha="center",
                va="center",
                fontsize=38,
                rotation=90,
            )

        ax.set_xlim(s, e)
        ax.set_ylim(0, ymax + 4)

    # -------------------------
    # LOAD AUDIO
    # -------------------------
    audio_no, time_no, _ = load_audio(audio_path_no_nm, interval_no_nm)
    audio_nm, time_nm, _ = load_audio(audio_path_nm, interval_nm)

    highlight_no = (
        seg_no_nm[0] - 0.01,#interval_no_nm[0] + left_collar - 0.02,
        seg_no_nm[1] - 0.07#interval_no_nm[1] - right_collar - 0.06,
    )

    highlight_nm = (
        seg_nm[0] - 0.01,#interval_nm[0] + left_collar - 0.02,
        seg_nm[1] - 0.07#interval_nm[1] - right_collar - 0.06,
    )

    # -------------------------
    # FIGURE
    # -------------------------
    fig = plt.figure(figsize=(fig_width, fig_height))

    gs = gridspec.GridSpec(
        8,
        1,
        height_ratios=[0.5, 
                       3.4, 
                       0.5, 
                       1.2, 
                       2.4, 
                       0.9, 
                       1.2, 
                       2.4],
    )

    plt.subplots_adjust(hspace=0.15)

    # -------------------------
    # TITLE
    # -------------------------
    ax0 = fig.add_subplot(gs[0])
    ax0.axis("off")
    ax0.text(0.5, 0.5, f"Query: {word}", fontsize=46, fontweight="bold", ha="center")

    # -------------------------
    # IMAGE
    # -------------------------
    ax1 = fig.add_subplot(gs[1])
    ax1.axis("off")
    ax1.imshow(mpimg.imread(image_path))

    # -------------------------
    # POSITIVE HEADER (BLACK + RED X)
    # -------------------------
    ax2 = fig.add_subplot(gs[2])
    ax2.axis("off")

    ax2.text(
        0.5,
        0.5,
        "Positive Mining",
        fontsize=42,
        color="black",
        ha="center",
        va="center",
        fontweight="bold",
    )

    if state_no_nm:
        ax2.text(
            0.5 + 0.19,
            0.2,
            "✓",
            fontsize=70,
            color="green",
            ha="left",
            va="center",
            fontweight="bold",
        )
    else:
        ax2.text(
            0.5 + 0.19,   # small offset to the right of center text
            0.5,
            "✗",
            fontsize=70,
            color="red",
            ha="left",
            va="center",
            fontweight="bold",
        )
        

    # POS
    ax3 = fig.add_subplot(gs[3])
    ax4 = fig.add_subplot(gs[4])

    if state_no_nm:
        plot_wave(ax3, audio_no, time_no, interval_no_nm, highlight_no, "green")
        plot_hist(ax4, hist_no_nm, interval_no_nm, highlight_no, "green")
    else:
        plot_wave(ax3, audio_no, time_no, interval_no_nm, highlight_no, "red")
        plot_hist(ax4, hist_no_nm, interval_no_nm, highlight_no, "red")

    # -------------------------
    # NEGATIVE HEADER (BLACK + GREEN V)
    # -------------------------
    ax5 = fig.add_subplot(gs[5])
    ax5.axis("off")

    ax5.text(
        0.5,
        0.2,
        "Negative Mining",
        fontsize=42,
        color="black",
        ha="center",
        va="center",
        fontweight="bold",
    )
    
    if state_nm:
        ax5.text(
            0.5 + 0.19,
            0.2,
            "✓",
            fontsize=70,
            color="green",
            ha="left",
            va="center",
            fontweight="bold",
        )
    else:
        ax5.text(
            0.5 + 0.19,   # small offset to the right of center text
            0.5,
            "✗",
            fontsize=70,
            color="red",
            ha="left",
            va="center",
            fontweight="bold",
        )
        

    # NEG
    ax6 = fig.add_subplot(gs[6])
    ax7 = fig.add_subplot(gs[7])

    if state_nm:
        plot_wave(ax6, audio_nm, time_nm, interval_nm, highlight_nm, "green")
        plot_hist(ax7, hist_nm, interval_nm, highlight_nm, "green")
    else:
        plot_wave(ax6, audio_nm, time_nm, interval_nm, highlight_nm, "red")
        plot_hist(ax7, hist_nm, interval_nm, highlight_nm, "red")

    # -------------------------
    # SAVE
    # -------------------------
    plt.tight_layout()

    os.makedirs(histogram_dir, exist_ok=True)

    outfile = os.path.join(
        histogram_dir,
        os.path.splitext(os.path.basename(audio_path_no_nm))[0]
        + "_dual2.jpg",
    )

    plt.savefig(outfile, dpi=300)
    plt.close()

    print("Saved:", outfile)

# -------------------------------------------------------
# INPUTS
# -------------------------------------------------------

input_dataset = sys.argv[1]

input_dir = sys.argv[2]

input_vocab = sys.argv[3]
lang = sys.argv[4]

out_dir = sys.argv[5]
word = sys.argv[6]

os.makedirs(out_dir, exist_ok=True)

# -------------------------------------------------------
# CONFIG
# -------------------------------------------------------

# Post-processing params
th_local = 0.7
th_global = 0.6

min_duration_local = 0.2
min_duration_global = 0.2

onset = 0.0
offset = 0.1

bin_size = 0.02

# Evaluation
top_n = 10
th_iou = 0.5

# Plotting collars
left_collar = 1.0
right_collar = 0.5

# -------------------------------------------------------
# LOAD DATASET
# -------------------------------------------------------

with open(input_dataset, "r") as f:
    falign_list = f.readlines()

alignments_dict = {}

for line in falign_list:
    data = json.loads(line.strip())
    alignments_dict[data["audio_filepath"]] = data

# -------------------------------------------------------
# LOAD VOCAB TRANSLATIONS
# -------------------------------------------------------

translated = {}

with open(input_vocab, "r") as f:
    for row in f.readlines():
        parts = row.strip().split("\t")
        translated[parts[0]] = [
            tr.strip() for tr in parts[2].split(",")
        ]

# -------------------------------------------------------
# LOAD ALIGNMENTS
# -------------------------------------------------------

pkl = f"{input_dir}/cfa_pairs_{word}.pkl"


with open(pkl, "rb") as f:
    align_dict = pickle.load(f)

# -------------------------------------------------------
# GET PREDICTIONS
# -------------------------------------------------------

print("Filtering WITHOUT negative mining...")

pred_segments_no_nm = get_filtered_segments_cfa_neg_mining(
    align_dict,
    input_dataset,
    th_local,
    th_global,
    min_duration_local,
    min_duration_global,
    onset,
    offset,
    False,          # NEGATIVE MINING OFF
    bin_size
)

print("Filtering WITH negative mining...")

pred_segments_nm = get_filtered_segments_cfa_neg_mining(
    align_dict,
    input_dataset,
    th_local,
    th_global,
    min_duration_local,
    min_duration_global,
    onset,
    offset,
    True,           # NEGATIVE MINING ON
    bin_size
)

# -------------------------------------------------------
# GROUND TRUTH
# -------------------------------------------------------

def get_gt(pred_segments):

    if lang == "en":
        return get_groundtruth_force_aligns(
            pred_segments[:top_n],
            alignments_dict,
            word
        )

    elif lang == "yoruba":
        return get_groundtruth_force_aligns_yoruba(
            pred_segments[:top_n],
            alignments_dict,
            word,
            translated
        )

    else:
        return get_groundtruth_force_aligns_hindi(
            pred_segments[:top_n],
            alignments_dict,
            word,
            translated
        )


true_segments_no_nm = get_gt(pred_segments_no_nm)
true_segments_nm = get_gt(pred_segments_nm)

# -------------------------------------------------------
# EVALUATE
# -------------------------------------------------------

acc_no_nm, results_no_nm = evaluate(
    true_segments_no_nm,
    pred_segments_no_nm[:top_n],
    n=top_n,
    thresh=th_iou
)

acc_nm, results_nm = evaluate(
    true_segments_nm,
    pred_segments_nm[:top_n],
    n=top_n,
    thresh=th_iou
)

print(f"\nWITHOUT NM P@{top_n}: {acc_no_nm}")
print(f"WITH NM    P@{top_n}: {acc_nm}")


# -------------------------------------------------------
# PLOTTING FUNCTION
# -------------------------------------------------------

for i, segs in enumerate(zip(pred_segments_no_nm[:top_n],pred_segments_nm[:top_n])):
    seg_no_nm, seg_nm = segs
    
    result_no_nm = results_no_nm[i]
    result_nm = results_nm[i]
    
    state_no_nm = bool(result_no_nm["is-correct"])
    state_nm = bool(result_nm["is-correct"])


    audio_path_no_nm, audio_path_nm = seg_no_nm["name"], seg_nm["name"]

    # -------------------------------------------
    # FIND IMAGE
    # -------------------------------------------

    image_path = None

    data_no_nm, data_nm = alignments_dict[audio_path_no_nm],alignments_dict[audio_path_nm]

    if "image_filepath" in data:
        image_path = data_no_nm["image_filepath"]

    # -------------------------------------------
    # INTERVAL
    # -------------------------------------------

    segments = (
        seg_no_nm["segment"],
        seg_nm["segment"]
    )
    
    
    plot_histogram_with_waveform_image_dual(
            (audio_path_no_nm,audio_path_nm),
            segments,
            image_path,
            word,
            (state_no_nm,state_nm),
            input_dataset=input_dataset,
            json_data=align_dict,
            histogram_dir=out_dir,
            th_local=th_local,
            th_global=th_global,
            min_duration_global=min_duration_global,
            min_duration_local=min_duration_local,
            #onset=onset,
            #offset=offset,
            left_collar=left_collar,
            right_collar=right_collar,
        )
