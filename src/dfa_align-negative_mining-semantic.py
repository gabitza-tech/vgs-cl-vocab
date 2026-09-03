import torch
import sys
import json
import os
import wave
import time
from tqdm import tqdm
import pickle
import random

# dfa
sim, match = torch.hub.load("bshall/dusted:main", "dusted", trust_repo=True)

# local imports
from utils.utils import (
    create_alignment_dataset,
    remap_boundary_dfa,
    filter_vad,
    create_directories
)
from utils.graphs import plot_histograms
import numpy as np

start = time.time()

# ===========================
# Arguments (mirror continuous script)
# ===========================
start = time.time()
# Dataset on which we search
input_json = sys.argv[1]
# Already extracted hubert features
input_pickle = sys.argv[2]
# File with vocabulary we want
input_vocab = sys.argv[3]
# Choose based on what to extract audios: asr, tags, captions
mode = sys.argv[4]
# Language: hindi or en
lang = sys.argv[5]
# Enable negative mining
negative_mining = sys.argv[6] if len(sys.argv) > 6 else None
# Output directory
results_dir = sys.argv[7] if len(sys.argv) > 7 else None
# To plot histograms or not
plot_histo = False

# DUSTED Parameters
if lang == "hindi": 
    th_dusted = 3
else:
    th_dusted = 4
    
gamma = 0.2
gap = 1
frame_step = 0.02


vad_before = True
vad_after = False

# ===========================
# Create output directories (same style as continuous script)
# ===========================

results_dir, mode_dir, histogram_dir,pair_dir = create_directories(
    results_dir, input_pickle, mode, lang, plot_histo, negative_mining, align_mode="dfa"
)

# ===========================
# Load vocabulary + translationss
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

if "dev" in input_vocab:
    input_cooc = "dataset_multiling/final/dev_co-oc.txt"
else:
    input_cooc = "dataset_multiling/final/test_co-oc.txt"
cooc_dict = {}
with open(input_cooc,'r') as f:
    rows = f.readlines()
    
    for row in rows:
        parts = row.strip().split('\t')
        cooc_dict[parts[0]] = parts[1:]
        
words_and_cooc = set(words.copy())
for key in cooc_dict:
    words_and_cooc.update(list(cooc_dict[key]))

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
    words_and_cooc,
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

    if negative_mining == "semantic":
        # tags that co-occur with current tag
        cooc_tags = cooc_dict.get(tag, [])
        negative_pool = set()
        
        # collect audios from co-occurring tags
        for cooc_tag in cooc_tags:
            if cooc_tag in all_tag_audios:
                negative_pool.update(all_tag_audios[cooc_tag])

        # remove positives
        positive_set = set(tag_audios)
        negative_pool = list(negative_pool - positive_set)

        num_pos = max(len(tag_audios), 50)

        negative_samples = random.sample(
            negative_pool,
            min(num_pos, len(negative_pool))
        )
    else:
        all_dataset_audios = list(extracted_codes.keys())
        
        # remove positives
        positive_set = set(tag_audios)
        negative_pool = list(set(all_dataset_audios) - positive_set)

        num_pos = max(len(tag_audios),50)
        negative_samples = random.sample(
            negative_pool,
            min(num_pos, len(negative_pool))
        )
    
    print(f"{len(tag_audios)} samples for word {tag}.")  
    print(f"{len(negative_samples)} negative samples for word {tag}.")
    
    output_dict = {}
    pair = 0

    start_time_tag = time.time()
    
    # print(tag_audios)
    # print(negative_samples)


    for i in tqdm(range(0, len(tag_audios) - 1)):
        
        # ==========================
        # 🔥 POSITIVE MINING
        # ==========================
        audio1 = tag_audios[i]
        try:
            if not extracted_codes[audio1]:
                continue
        except:
            continue
        
        for j in range(i + 1, len(tag_audios)):
            
            audio2 = tag_audios[j]
            try:
                if not extracted_codes[audio2]:
                    continue
            except:
                continue

            # Initialize output structure
            for audio in [audio1, audio2]:
                if audio not in output_dict:
                    output_dict[audio] = {}
                    output_dict[audio]['dfa'] = {}
                    if negative_mining:
                        output_dict[audio]['negative_dfa'] = {}

                    with wave.open(audio, 'rb') as wav_file:
                        num_samples = wav_file.getnframes()
                    output_dict[audio]['total_dur'] = num_samples / 16000
                    

            if audio2 not in output_dict[audio1]['dfa']:
                output_dict[audio1]['dfa'][audio2] = []
            if audio1 not in output_dict[audio2]['dfa']:
                output_dict[audio2]['dfa'][audio1] = []

            # Load discrete representations
            xcodes = extracted_codes[audio1]['codes']
            xboundaries = extracted_codes[audio1]['boundaries']
            x_original_mapping = extracted_codes[audio1]['original_mapping']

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

        # ==========================
        # 🔥 NEGATIVE MINING
        # ==========================
        if not negative_mining:
            continue
        
        for neg_audio in negative_samples:
            
            if neg_audio == audio1:
                continue
    
            try:
                if not extracted_codes[neg_audio]:
                    continue
            except:
                continue

            if neg_audio not in output_dict[audio1]['negative_dfa']:
                output_dict[audio1]['negative_dfa'][neg_audio] = []

            # Load discrete representations
            xcodes = extracted_codes[audio1]['codes']
            xboundaries = extracted_codes[audio1]['boundaries']
            x_original_mapping = extracted_codes[audio1]['original_mapping']

            #ywav_orig = extracted_codes[audio2]['wav_orig']
            ycodes = extracted_codes[neg_audio]['codes']
            yboundaries = extracted_codes[neg_audio]['boundaries']
            y_original_mapping = extracted_codes[neg_audio]['original_mapping']
            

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

                        output_dict[audio1]['negative_dfa'][neg_audio].append((start_a1, end_a1))
                        
                        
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

                        output_dict[audio1]['negative_dfa'][neg_audio].append((start_a1,end_a1))
                        
                        pair+=1

                    except:
                        continue

                else:
                    start_a1 = round(xboundaries[a0 - 1] * 0.02, 2)
                    end_a1 = round(xboundaries[an] * 0.02, 2)
                    start_a2 = round(yboundaries[b0 - 1] * 0.02, 2)
                    end_a2 = round(yboundaries[bn] * 0.02, 2)
                    
                    output_dict[audio1]['negative_dfa'][neg_audio].append((start_a1,end_a1))
                     
                    pair+=1
                        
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
