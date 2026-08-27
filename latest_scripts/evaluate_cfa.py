import sys
import json
import os
import numpy as np
from tqdm import tqdm
# local imports
from utils.utils import get_filtered_segments_cfa, get_groundtruth_force_aligns, get_groundtruth_force_aligns_hindi, write_seg_disk
from utils.metrics import evaluate
import pickle
import time

threshold_factor_histograms = [0.2]
threshold_ious = [0.5]
top_n = 10
filter_method = 'local'
thresholds_cfa = [0.8]

input_dataset = sys.argv[1]
input_dir = sys.argv[2]
input_vocab = sys.argv[3]
lang = sys.argv[4]
out_dir = sys.argv[5]

with open(input_dataset,'r') as f:
    falign_list = f.readlines()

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

if not os.path.exists(out_dir):
    os.mkdir(out_dir)
    
for word in words:
    print(word)
    out_file = f"{out_dir}/results_{word}.txt"
    input_pkl = f"{input_dir}/cfa_pairs_{word}.pkl"
    with open(input_pkl,'rb') as f_read:
        cfa_dict = pickle.load(f_read)
    
    with open(out_file,'a') as f:
        f.write(f"filter_method,th_histo,th_cfa,th_iou,P\@{top_n}\n")
        for threshold_iou in threshold_ious:
            for th_cfa in thresholds_cfa:
                for threshold_factor_histogram in threshold_factor_histograms:
                    print(f"{filter_method} {threshold_factor_histogram} {th_cfa} {threshold_iou} {top_n} ")
                    # Get output segments from dusted filtered by threshold_factor and sorted by average score
                    start_time = time.time()
                    pred_segments = get_filtered_segments_cfa(cfa_dict, input_dataset, th_cfa, threshold_factor_histogram, filter_method)
                    duration = time.time() - start_time
                    print(duration)

                    # Get forced alignments groundtruth segs for the wanted word based on the top_n predictions and their associated name files
                    if lang =="en":
                        true_segments = get_groundtruth_force_aligns(pred_segments[:top_n], falign_list, word)
                    else:
                        true_segments = get_groundtruth_force_aligns_hindi(pred_segments[:top_n], falign_list, word, translated)
                    
                    duration = time.time() - start_time
                    print(duration)
                    
                    acc, results = evaluate(true_segments, pred_segments[:top_n], n=top_n, thresh=threshold_iou)
                    duration = time.time() - start_time
                    print(duration)
                    
                    """
                    out_dir_config = os.path.join(out_dir,f"out_{word}_{filter_method}_{threshold_factor_histogram}_{th_cfa}_{threshold_iou}_{top_n}") 
                    if not os.path.exists(out_dir_config):
                        os.mkdir(out_dir_config)
                    
                    # Save predictions to disk with {out_dir}/{audio_filename}-{start}-{end}-{is_correct}.wav
                    if top_n==10:
                        for seg in pred_segments[:top_n]:
                            write_seg_disk(seg['name'], seg['segment'], results, out_dir_config)        
                    """
                    
                    print(f"{filter_method},{threshold_factor_histogram},{th_cfa},{threshold_iou},{acc}\n")
                    f.write(f"{filter_method},{threshold_factor_histogram},{th_cfa},{threshold_iou},{acc}\n")