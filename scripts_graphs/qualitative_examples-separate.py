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
from scipy.io import wavfile


# local imports
from utils.utils import (
    get_filtered_segments_cfa_neg_mining,
    get_groundtruth_force_aligns,
    get_groundtruth_force_aligns_hindi,
    get_groundtruth_force_aligns_yoruba,
    write_seg_disk,
)

from utils.metrics import evaluate

from utils.graphs import plot_histogram_with_waveform_image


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
left_collar = 1.5
right_collar = 1.0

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

print(pred_segments_nm[:top_n])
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
# OUTPUT DIRS
# -------------------------------------------------------

out_dir_no_nm = os.path.join(out_dir, f"{word}_without_nm")
out_dir_nm = os.path.join(out_dir, f"{word}_with_nm")

os.makedirs(out_dir_no_nm, exist_ok=True)
os.makedirs(out_dir_nm, exist_ok=True)

# -------------------------------------------------------
# PLOTTING FUNCTION
# -------------------------------------------------------

def plot_examples(
    pred_segments,
    results,
    align_dict,
    save_dir,
    input_dataset,
    neg_mining
):

    for i, seg in enumerate(pred_segments[:top_n]):

        print(seg)

        state = bool(results[i]["is-correct"])

        audio_path = seg["name"]


        # -------------------------------------------
        # FIND IMAGE
        # -------------------------------------------

        image_path = None

        data = alignments_dict[audio_path]

        if "image_filepath" in data:
            image_path = data["image_filepath"]

        # -------------------------------------------
        # INTERVAL
        # -------------------------------------------
        
        segments = seg["segment"]

        
        # -------------------------------------------
        # PLOT
        # -------------------------------------------

        plot_histogram_with_waveform_image(
            audio_path,
            segments,
            image_path,
            word,
            state,
            input_dataset=input_dataset,
            json_data=align_dict,
            neg_mining=neg_mining,
            histogram_dir=save_dir,
            th_local=th_local,
            th_global=th_global,
            min_duration_global=min_duration_global,
            min_duration_local=min_duration_local,
            onset=onset,
            offset=offset,
            left_collar=left_collar,
            right_collar=right_collar,
        )

        # -------------------------------------------
        # SAVE SEGMENT
        # -------------------------------------------

        write_seg_disk(
            audio_path,
            seg["segment"],
            results,
            save_dir
        )

# -------------------------------------------------------
# RUN PLOTTING
# -------------------------------------------------------

print("\nPlotting WITHOUT NM...")
plot_examples(
    pred_segments_no_nm,
    results_no_nm,
    align_dict,
    out_dir_no_nm,
    input_dataset,
    False
    
)

print("\nPlotting WITH NM...")
plot_examples(
    pred_segments_nm,
    results_nm,
    align_dict,
    out_dir_nm,
    input_dataset,
    True
)

print("\nDone.")