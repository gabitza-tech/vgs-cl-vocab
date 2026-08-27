"""
SCRIPT TO CREATE QUALITATIVE EXAMPLES FIGURE
IT HAS THE PLOT_hISTOGRAM_WITH_WAVEFORM 
THIS OLDER VERSION NEEDS TO BE UPDATED FOR HINDI
"""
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
from utils.utils import extract_segments_with_mapping, filter_vad, write_pairs_disk, write_seg_disk
from utils.utils import get_filtered_segments, get_groundtruth_force_aligns
from utils.metrics import evaluate
from utils.graphs import plot_histogram_utterance,plot_histograms,plot_histogram_with_waveform_image

threshold_factor_histograms = [0.4]
threshold_ious = [0.75]
top_ns = [5]
bin_sizes = [0.02]
filter_methods = ['local']
thresholds_dusted = [4]

input_json_forced_align = sys.argv[1]
input_dir = sys.argv[2]
out_dir = sys.argv[3]
word = sys.argv[4]

if not os.path.exists(out_dir):
    os.mkdir(out_dir)
out_file = f"{out_dir}/results_{word}.txt"


with open(input_json_forced_align,'r') as f:
    falign_list = f.readlines()

with open('dataset_paper/vad_dict_25k.json','r') as f:
    vad_dict = json.load(f)

print(word)
with open(out_file,'a') as f:
    f.write("filter_method,bin_size,th_histo,th_dusted,th_iou,P\@5,P\@10,P\@20\n") 
    for th_dusted in thresholds_dusted:
        input_json_dusted = f'{input_dir}/dusted_pairs_train_10k_english_full_{word}_VADbefore_th{th_dusted}.json'#'dusted_pairs_train_10k_english_950people_VADbefore_th4.json'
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
                            pred_segments = get_filtered_segments(dusted_dict, bin_size, threshold_factor_histogram, filter_method)

                            # Get forced alignments groundtruth segs for the wanted word based on the top_n predictions and their associated name files
                            true_segments = get_groundtruth_force_aligns(pred_segments[:top_n], falign_list, word)
                            
                            accuracy, results = evaluate(true_segments, pred_segments[:top_n], n=top_n, thresh=threshold_iou)
                            acc.append(accuracy)
                            
                            out_dir_config = os.path.join(out_dir,f"out_{word}_{filter_method}_{bin_size}_{threshold_factor_histogram}_{th_dusted}_{threshold_iou}_{top_n}") 
                            if not os.path.exists(out_dir_config):
                                os.mkdir(out_dir_config)
                                
                            
                            # Save predictions to disk with {out_dir}/{audio_filename}-{start}-{end}-{is_correct}.wav
                            print(results)
                            
                            left_collar = 1.5
                            right_collar = 1

                            for i,seg in enumerate(pred_segments[:top_n]):
                                print(seg)
                                state = bool(results[i]['is-correct'])
                                for line in falign_list:
                                    data = json.loads(line.strip())
                                    if seg['name'] != data['audio_filepath']:
                                        continue
                                    image_path = data['image_filepath']
                                interval = (seg['segment'][0]-left_collar,seg['segment'][1]+right_collar)
                                plot_histogram_with_waveform_image(seg['name'],interval,image_path, word, state, dusted_dict,histogram_dir=out_dir_config,vad_dict=vad_dict,threshold_factor=threshold_factor_histogram,left_collar=left_collar,right_collar=right_collar)
                                write_seg_disk(seg['name'],seg['segment'], results, out_dir_config)
                        
                        