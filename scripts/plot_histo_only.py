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
# instantiate the model
from pyannote.audio import Model
from pyannote.audio.pipelines import VoiceActivityDetection
# local imports
from utils.utils import extract_segments_with_mapping, remap_boundary_dusted, filter_vad, write_pairs_disk
from utils.graphs import plot_histograms,plot_histograms_simple_align
import pickle

th_simple_align=0.7
threshold_histo = 0.4

histogram_dir = f"histograms_dir/forest_0.7_th"
#with open('/home/gpirlogeanu/git_repos/multilingual_aligner/asru_results_test/results_dusted_tag2text+blip2+coco/dusted_pairs_train_10k_english_full_forest_VADbefore_th4.json','r') as f:
#    out_dict = json.load(f)
 
with open('asru_results_test/results_simple_align_tag2text+blip2+coco/simple_align_pairs_train_10k_english_full_forest_VAD.pkl','rb') as f_read:
    out_dict = pickle.load(f_read)
    
with open('dataset_paper/vad_dict_25k.json','r') as f:
    vad_dict = json.load(f)

print(len(out_dict.keys()))
plot_histograms_simple_align(out_dict,histogram_dir=histogram_dir, vad_dict=vad_dict, th_simple_align=th_simple_align,threshold_factor=threshold_histo)