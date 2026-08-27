import torch
import sys
import json
import os
import wave
import time
from tqdm import tqdm
import pickle


# dfa
sim, match = torch.hub.load("bshall/dusted:main", "dusted", trust_repo=True)

# local imports
from utils.utils import (
    create_alignment_dataset,
    remap_boundary_dfa,
    filter_vad,
    write_pairs_disk,
    create_directories
)
from utils.graphs import plot_histograms
import numpy as np

start = time.time()

# ===========================
# Arguments (mirror continuous script)
# ===========================

input_json = sys.argv[1]
input_pickle = sys.argv[2]     # extracted discrete codes
input_vocab = sys.argv[3]
mode = sys.argv[4]
lang = sys.argv[5]
results_dir = sys.argv[6] if len(sys.argv) > 6 else None

th_dusted = 3
gamma = 0.2
gap = 1
frame_step = 0.02

plot_histo = False
write_disk = False

vad_before = True
vad_after = False

# ===========================
# Create output directories (same style as continuous script)
# ===========================

results_dir, mode_dir, histogram_dir,pair_dir = create_directories(
    results_dir, input_pickle, mode, lang, plot_histo, align_mode="dfa"
)

# ===========================
# Load vocabulary + translations
# ===========================

words = []
translated = {}

with open(input_vocab, 'r') as f:
    rows = f.readlines()

    for row in rows:
        parts = row.strip().split('\t')
        words.append(parts[0])
        translated[parts[0]] = []
        for tr in parts[2].split(','):
            translated[parts[0]].append(tr.strip())

translated_sets = {tag: set(translated[tag]) for tag in words}


# ===========================
# Load VAD (same logic as continuous)
# ===========================

if lang == "hindi":
    vad_file = "dataset_multiling/preprocessed/vad_hindi_100k.json"
else:
    vad_file = "dataset_multiling/preprocessed/vad_english.json"

with open(vad_file, 'r') as f:
    vad_dict = json.load(f)


# ===========================
# Load extracted discrete codes
# ===========================

extracted_codes = torch.load(input_pickle)

# ===========================
# Build dataset per word (SAME as continuous script)
# ===========================

all_tag_audios, all_alignments = create_alignment_dataset(
    input_json,
    translated_sets,
    words,
    mode,
    lang
)

setup_time = time.time() - start
print(f"Time taken to setup: {setup_time} seconds")


# ===========================
# Iterate over FULL vocabulary
# ===========================

for tag in words:

    print(f"\nProcessing word: {tag}")

    outfile = os.path.join(mode_dir, f"dfa_pairs_{tag}.pkl")

    tag_audios = all_tag_audios[tag]
    tag_alignments = all_alignments[tag]

    output_dict = {}
    pair = 0

    start_time_tag = time.time()

    for i in tqdm(range(0, len(tag_audios) - 1)):
        subdir_name1 = os.path.splitext(os.path.basename(tag_audios[i]))[0]
        if not os.path.exists(os.path.join(pair_dir,subdir_name1)) and write_disk:
            os.mkdir(os.path.join(pair_dir,subdir_name1))

        for j in range(i + 1, len(tag_audios)):
            subdir_name2 = os.path.splitext(os.path.basename(tag_audios[j]))[0]
            if not os.path.exists(os.path.join(pair_dir,subdir_name2)) and write_disk:
                os.mkdir(os.path.join(pair_dir,subdir_name2))

            audio1 = tag_audios[i]
            audio2 = tag_audios[j]

            # Skip if codes missing
            if audio1 not in extracted_codes or audio2 not in extracted_codes:
                continue

            if not extracted_codes[audio1] or not extracted_codes[audio2]:
                continue

            # Initialize output structure
            for audio in [audio1, audio2]:
                if audio not in output_dict:
                    output_dict[audio] = {}
                    output_dict[audio]['dfa'] = {}

                    with wave.open(audio, 'rb') as wav_file:
                        num_samples = wav_file.getnframes()
                    output_dict[audio]['total_dur'] = num_samples / 16000
                    

            if audio2 not in output_dict[audio1]['dfa']:
                output_dict[audio1]['dfa'][audio2] = []
            if audio1 not in output_dict[audio2]['dfa']:
                output_dict[audio2]['dfa'][audio1] = []

            # Load discrete representations
            #xwav_orig = extracted_codes[audio1]['wav_orig']
            xcodes = extracted_codes[audio1]['codes']
            xboundaries = extracted_codes[audio1]['boundaries']
            x_original_mapping = extracted_codes[audio1]['original_mapping']

            #ywav_orig = extracted_codes[audio2]['wav_orig']
            ycodes = extracted_codes[audio2]['codes']
            yboundaries = extracted_codes[audio2]['boundaries']
            y_original_mapping = extracted_codes[audio2]['original_mapping']

            # ===========================
            # dfa matching
            # ===========================

            for path, a, b, similarity in match(
                xcodes, ycodes, sim, gap=gap, threshold=th_dusted
            ):

                a0, b0 = path[0]
                an, bn = path[-1]

                if vad_before:
                    a_intervals = remap_boundary_dfa(
                        a0 - 1, an, xboundaries, x_original_mapping
                    )
                    b_intervals = remap_boundary_dfa(
                        b0 - 1, bn, yboundaries, y_original_mapping
                    )

                    for (start_a1, end_a1), (start_a2, end_a2) in zip(
                        a_intervals, b_intervals
                    ):

                        output_dict[audio1]['dfa'][audio2].append((start_a1, end_a1))
                        output_dict[audio2]['dfa'][audio1].append((start_a2, end_a2))
                    
                        
                        pair+=1
                

                elif vad_after:
                    try:
                        start_a1, end_a1 = filter_vad(
                            vad_dict[audio1],
                            round(xboundaries[a0 - 1] * 0.02, 2),
                            round(xboundaries[an] * 0.02, 2),
                        )

                        start_a2, end_a2 = filter_vad(
                            vad_dict[audio2],
                            round(yboundaries[b0 - 1] * 0.02, 2),
                            round(yboundaries[bn] * 0.02, 2),
                        )

                        output_dict[audio1]['dfa'][audio2].append((start_a1,end_a1))
                        output_dict[audio2]['dfa'][audio1].append((start_a2,end_a2))
                        
                        pair+=1

                    except:
                        continue

                else:
                    start_a1 = round(xboundaries[a0 - 1] * 0.02, 2)
                    end_a1 = round(xboundaries[an] * 0.02, 2)
                    start_a2 = round(yboundaries[b0 - 1] * 0.02, 2)
                    end_a2 = round(yboundaries[bn] * 0.02, 2)
                    
                    output_dict[audio1]['dfa'][audio2].append((start_a1,end_a1))
                    output_dict[audio2]['dfa'][audio1].append((start_a2,end_a2))
                     
                    pair+=1
                        
    # Save per-word results (mirrors continuous script)
    #with open(outfile, 'w') as f:
    #    json.dump(output_dict, f, indent=1)
    with open(outfile, "wb") as f:
        pickle.dump(output_dict, f)

    duration = time.time() - start_time_tag
    print(f"Time taken for word {tag} was {duration} seconds")

    if plot_histo:
        plot_histograms(output_dict,
                        input_json,
                        histogram_dir=histogram_dir,
                        vad_dict=vad_dict,
                        align_mode='dfa')
