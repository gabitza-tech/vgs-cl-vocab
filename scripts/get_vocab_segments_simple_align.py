import torch, torchaudio
import sys
import json
import os
from scipy.io.wavfile import write
import wave
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from matplotlib.patches import Rectangle
# local imports
from utils.utils import extract_segments_with_mapping, remap_boundary_dusted, filter_vad, write_pairs_disk, write_seg_disk
from utils.utils import compute_histogram, get_filtered_segments_simple_align, get_groundtruth_force_aligns
from scipy.io.wavfile import write
from utils.metrics import evaluate
import pickle

threshold_factor_histograms = [0.3]
threshold_ious = [0.5]
top_ns = [5,10,20]
filter_methods = ['local']
thresholds_simple_align = [0.7]

input_json_forced_align = sys.argv[1]
input_dir = sys.argv[2]
out_dir = sys.argv[3]
word = sys.argv[4]

if not os.path.exists(out_dir):
    os.mkdir(out_dir)
out_file = f"{out_dir}/results_{word}.txt"


with open(input_json_forced_align,'r') as f:
    falign_list = f.readlines()

print(word)
with open(out_file,'a') as f:
    f.write("filter_method,th_histo,th_simple_align,th_iou,P\@5,P\@10,P\@20\n") 
    input_json_dusted = f'{input_dir}/simple_align_pairs_train_10k_english_full_{word}_VAD.pkl'#'dusted_pairs_train_10k_english_950people_VADbefore_th4.json'
    print(input_json_dusted)
    with open(input_json_dusted,'rb') as f_read:
        simplealign_dict = pickle.load(f_read)
    
    for threshold_iou in threshold_ious:
        for th_simple_align in thresholds_simple_align:
            for filter_method in filter_methods:
                    for threshold_factor_histogram in threshold_factor_histograms:
                        acc = []
                        for top_n in top_ns:
                            print(f"{filter_method} {threshold_factor_histogram} {th_simple_align} {threshold_iou} {top_n} ")
                            # Get output segments from dusted filtered by threshold_factor and sorted by average score
                            pred_segments = get_filtered_segments_simple_align(simplealign_dict, th_simple_align, threshold_factor_histogram, filter_method)

                            # Get forced alignments groundtruth segs for the wanted word based on the top_n predictions and their associated name files
                            true_segments = get_groundtruth_force_aligns(pred_segments[:top_n], falign_list, word)

                            accuracy, results = evaluate(true_segments, pred_segments[:top_n], n=top_n, thresh=threshold_iou)
                            acc.append(accuracy)

                            out_dir_config = os.path.join(out_dir,f"out_{word}_{filter_method}_{threshold_factor_histogram}_{th_simple_align}_{threshold_iou}_{top_n}") 
                            if not os.path.exists(out_dir_config):
                                os.mkdir(out_dir_config)
                                
                            # Save predictions to disk with {out_dir}/{audio_filename}-{start}-{end}-{is_correct}.wav
                            #for seg in pred_segments[:top_n]:
                            #    write_seg_disk(seg['name'], seg['segment'], results, out_dir_config)
                        
                        f.write(f"{filter_method},{threshold_factor_histogram},{th_simple_align},{threshold_iou},{acc[0]},{acc[1]},{acc[2]}\n")