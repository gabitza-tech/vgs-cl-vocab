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
from utils.utils import write_seg_disk
from utils.utils import get_filtered_segments, get_groundtruth_force_aligns, get_groundtruth_force_aligns_hindi
from scipy.io.wavfile import write
from utils.metrics import evaluate

threshold_factor_histograms = [0.4]
threshold_ious = [0.5]
top_ns = [10]
bin_sizes = [0.02]
filter_methods = ['local']
thresholds_dusted = [4]

input_json_forced_align = sys.argv[1]
input_dir = sys.argv[2]
out_dir = sys.argv[3]
lang = sys.argv[4]
if not os.path.exists(out_dir):
    os.mkdir(out_dir)



with open(input_json_forced_align,'r') as f:
    falign_list = f.readlines()
    
input_vocab = "dataset_multiling/final/dev_vocab-max7s.txt"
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

for word in words:
    print(word)
    out_file = f"{out_dir}/results_{word}.txt"
    with open(out_file,'a') as f:
        f.write("filter_method,bin_size,th_histo,th_dusted,th_iou,P\@10\n") 
        for th_dusted in thresholds_dusted:
            
            input_json_dusted = f'{input_dir}/dusted_pairs_{lang}_10k_dev_{word}_VADbefore_th{th_dusted}.json'#'dusted_pairs_train_10k_english_950people_VADbefore_th4.json'
            with open(input_json_dusted,'r') as f_read:
                dusted_dict = json.load(f_read)
            
            for threshold_iou in threshold_ious:
                for filter_method in filter_methods:
                    for bin_size in bin_sizes:
                        for threshold_factor_histogram in threshold_factor_histograms:
                            acc = []
                            for top_n in top_ns:
                                print(f"{filter_method} {bin_size} {threshold_factor_histogram} {th_dusted} {threshold_iou} {top_n} ")
                                
                                # Get output segments from dusted filtered by threshold_factor and sorted by average score
                                pred_segments = get_filtered_segments(dusted_dict, 
                                                                      bin_size, 
                                                                      threshold_factor_histogram)
                                
                                # Get forced alignments groundtruth segs for the wanted word based on the top_n predictions and their associated name files
                                if lang == "eng":
                                    true_segments = get_groundtruth_force_aligns(pred_segments[:top_n], falign_list, word)
                                else:
                                    true_segments = get_groundtruth_force_aligns_hindi(pred_segments[:top_n], falign_list, word, translated)
                                
                                accuracy, results = evaluate(true_segments, pred_segments[:top_n], n=top_n, thresh=threshold_iou)
                                acc.append(accuracy)
                                
                                out_dir_config = os.path.join(out_dir,f"out_{word}_{filter_method}_{bin_size}_{threshold_factor_histogram}_{th_dusted}_{threshold_iou}_{top_n}") 
                                if not os.path.exists(out_dir_config):
                                    os.mkdir(out_dir_config)
                                    
                                # Save predictions to disk with {out_dir}/{audio_filename}-{start}-{end}-{is_correct}.wav
                                #if top_n==10:
                                #    for seg in pred_segments[:top_n]:
                                #        write_seg_disk(seg['name'],seg['segment'], results, out_dir_config)
                            
                            f.write(f"{filter_method},{bin_size},{threshold_factor_histogram},{th_dusted},{threshold_iou},{acc[0]}\n")
