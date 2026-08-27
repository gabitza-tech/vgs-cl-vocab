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
from utils.utils import get_filtered_segments, get_filtered_segments_simple_align
from scipy.io.wavfile import write
from utils.metrics import evaluate
import pickle 

input_json = "dataset_paper/processed_data/english_10k_final_test.json"

def evaluate_kws(forced_alignments, preds, word, n=10):
    num_pos = 0 
    
    for pred in preds:
        searched_file = pred['name']
        if word in forced_alignments[searched_file]:
            num_pos += 1
            
    acc = num_pos / n
    
    return acc

with open(input_json, 'r') as f:
    lines = f.readlines()
    forced_alignments = {}
    for line in lines:
        data = json.loads(line.strip())
        words = [word[0] for word in data['forced_alignments_lemma']]
        forced_alignments[data['audio_filepath']] = words

# CFA: 0.3,0.7 DUSTED: 0.4,4
threshold_factor_histograms = [0.4]
bin_sizes = [0.02]
filter_methods = ['local']
thresholds_dusted = [4]
top_ns = [5,10,20]

input_json_forced_align = sys.argv[1]
input_dir = sys.argv[2]
out_dir = sys.argv[3]
word = sys.argv[4]

if not os.path.exists(out_dir):
    os.mkdir(out_dir)
out_file = f"{out_dir}/results_{word}.txt"

print(word)
with open(out_file,'a') as f:
    f.write("filter_method,bin_size,th_histo,th_dusted,th_iou,P\@5,P\@10,P\@20\n") 
    for th_dusted in thresholds_dusted:
        # DUSTED
        input_json_dusted = f'{input_dir}/dusted_pairs_train_10k_english_full_{word}_VADbefore_th{th_dusted}.json'#'dusted_pairs_train_10k_english_950people_VADbefore_th4.json'
        with open(input_json_dusted,'r') as f_read:
            dusted_dict = json.load(f_read)
        
        # CFA
        #input_json_dusted = f'{input_dir}/simple_align_pairs_train_10k_english_full_{word}_VAD.pkl'#'dusted_pairs_train_10k_english_950people_VADbefore_th4.json'
        #with open(input_json_dusted,'rb') as f_read:
        #    dusted_dict = pickle.load(f_read)
        
        for filter_method in filter_methods:
            for bin_size in bin_sizes:
                for threshold_factor_histogram in threshold_factor_histograms:
                    acc = []
                    for top_n in top_ns:
                        print(f"{filter_method} {bin_size} {threshold_factor_histogram} {th_dusted} {top_n} ")
                        # Get output segments from dusted filtered by threshold_factor and sorted by average score
                        pred_segments = get_filtered_segments(dusted_dict, bin_size, threshold_factor_histogram, filter_method)
                        #pred_segments = get_filtered_segments_simple_align(dusted_dict, bin_size, threshold_factor_histogram, filter_method)

                        accuracy = evaluate_kws(forced_alignments, pred_segments[:top_n], word, n=top_n)
                        acc.append(accuracy)
                        
                    f.write(f"{filter_method},{bin_size},{threshold_factor_histogram},{th_dusted},-1,{acc[0]},{acc[1]},{acc[2]}\n")