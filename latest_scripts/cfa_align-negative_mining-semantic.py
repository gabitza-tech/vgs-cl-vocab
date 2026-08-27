import torch, torchaudio
import sys
import json
import os
import wave
import numpy as np
from tqdm import tqdm
# local imports
from utils.utils import compute_similarity_matrix, create_directories, create_alignment_dataset, CL2N_extracted_feats
from utils.graphs import plot_histograms, get_frame_range, plot_frame_level_heatmap
import pickle
import time
import random

start = time.time()
# Dataset on which we search
input_json = sys.argv[1]
# Already extracted hubert features
input_embs = sys.argv[2]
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

# Create output directories
results_dir, mode_dir, histogram_dir = create_directories(
    results_dir, input_embs, mode, lang,  plot_histo, negative_mining, 'cfa'
    )

print(results_dir)
print(mode_dir)
print(histogram_dir)

# Read vocabulary and hindi translations
words = []
translated = {}
with open(input_vocab,'r') as f:
    rows = f.readlines()
    
    for row in rows:
        parts = row.strip().split('\t')
        words.append(parts[0])
        translated[parts[0]] = []
        for tr in parts[2].split(','):
            translated[parts[0]].append(tr.strip())
    
    # Precompute translated sets for faster lookup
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
        

# Read and Load VAD alignments
if lang == "hindi":
    vad_file = f"dataset_multiling/preprocessed/vad_hindi_100k.json" 
else: 
    vad_file = f"dataset_multiling/preprocessed/vad_english.json"
    
with open(vad_file,'r') as f:
    vad_dict = json.load(f)

# Load pre-extracted features
extracted_feats = torch.load(input_embs, map_location="cpu", mmap=True)
all_feats = {}
for key in extracted_feats:
    #print(extracted_feats[key]['feats_filtered'])
    all_feats[key] = torch.tensor(extracted_feats[key]['feats_filtered'], dtype=torch.float32, device=torch.device("cuda"))    

# Load alignment files for each word in the vocabulary
all_tag_audios, all_alignments = create_alignment_dataset(input_json, translated_sets, words_and_cooc, mode, lang)

duration = time.time() - start
print(f"Time taken to setup: {duration} seconds")

for tag in words:
    outfile = os.path.join(mode_dir, f"cfa_pairs_{tag}.pkl")
    tag_audios = all_tag_audios[tag]
    tag_alignments = all_alignments[tag]     
    
    if negative_mining=="semantic":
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
        all_dataset_audios = list(extracted_feats.keys())
        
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
    # Iterate over each pair in the dataset with DUSTED
    for i in tqdm(range(0,len(tag_audios)-1)):

        # ==========================
        # 🔥 POSITIVE MINING
        # ==========================
        
        audio1 = tag_audios[i]
        # Verify if we have features for these audios first!
        try:
            if not extracted_feats[audio1]:
                continue
        except:
            continue
        
        for j in range(i+1,len(tag_audios)):
            
            audio2 = tag_audios[j]
            try:
                if not extracted_feats[audio2]:
                    continue
            except:
                continue
            
            filename1 = os.path.splitext(os.path.basename(audio1))[0]
            filename2 = os.path.splitext(os.path.basename(audio2))[0]
            
            if audio1 not in output_dict.keys():
                output_dict[audio1] = {}
                output_dict[audio1]['cfa'] = {}
                if negative_mining:
                    output_dict[audio1]['negative_cfa'] = {}
                with wave.open(audio1, 'rb') as wav_file:
                    # Get the number of frames (samples)
                    num_samples = wav_file.getnframes()
                output_dict[audio1]['total_dur'] = num_samples / 16000
            
            if audio2 not in output_dict.keys():
                output_dict[audio2] = {}
                output_dict[audio2]['cfa'] = {}
                if negative_mining:
                    output_dict[audio2]['negative_cfa'] = {}
                with wave.open(audio2, 'rb') as wav_file:
                    # Get the number of frames (samples)
                    num_samples = wav_file.getnframes()
                output_dict[audio2]['total_dur'] = num_samples / 16000
            
            x_feats = all_feats[audio1]
            y_feats = all_feats[audio2]

            sim_matrix = compute_similarity_matrix(x_feats, y_feats, method="cosine").nan_to_num_(nan=0.0)
            audio1_max_sim = sim_matrix.max(dim=1).values.half().cpu().numpy()
            audio2_max_sim = sim_matrix.max(dim=0).values.half().cpu().numpy()
            
            output_dict[audio1]['cfa'][audio2] = audio1_max_sim
            output_dict[audio2]['cfa'][audio1] = audio2_max_sim
        
            """
            # Plot sim matrix
            if plot_histo:
                if "nemo" in input_embs:
                    frame_shift=0.04
                else:
                    frame_shift=0.02
                    
                ranges1 = get_frame_range(tag_alignments[audio1],frame_shift=frame_shift)
                ranges2 = get_frame_range(tag_alignments[audio2],frame_shift=frame_shift)

                out_file_att = os.path.join(histogram_dir,f"att_{filename1}_{filename2}.png")
                plot_frame_level_heatmap(sim_matrix.cpu().numpy(), [r[0] for r in ranges1], [r[0] for r in ranges2], ranges1, ranges2,pair,
                                out_file=out_file_att) 
            """
        
        # ==========================
        # 🔥 NEGATIVE MINING
        # ==========================
        if not negative_mining:
            continue

        for neg_audio in negative_samples:

            if neg_audio == audio1:
                continue

            try:
                if not extracted_feats[neg_audio]:
                    continue
            except:
                continue

            y_feats = all_feats[neg_audio]

            sim_matrix = compute_similarity_matrix(
                x_feats, y_feats, method="cosine"
            ).nan_to_num_(nan=0.0)

            audio1_max_sim = sim_matrix.max(dim=1).values.half().cpu().numpy()
            output_dict[audio1]['negative_cfa'][neg_audio] = audio1_max_sim

    # Save alignments for current word
    with open(outfile, "wb") as f:
        pickle.dump(output_dict, f)
    
    duration = time.time() - start_time_tag
    print(f"Time taken for word {tag} was {duration} seconds")
    
    if plot_histo:
        plot_histograms(output_dict,
                        input_json,
                        histogram_dir=histogram_dir,
                        th_cfa=0, 
                        threshold_factor=0,
                        vad_dict=vad_dict)
