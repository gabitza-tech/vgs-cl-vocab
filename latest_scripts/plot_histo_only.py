import sys
import json
# local imports
from utils.graphs import plot_histograms_cfa
import pickle

input_pkl_results = sys.argv[1]
 
dataset_json = sys.argv[3]
th_cfa= sys.argv[4]
threshold_histo = sys.argv[5]

histogram_dir = sys.argv[2] + "_" + str(threshold_histo) + "_" + str(th_cfa) 
vad_file = "dataset_multiling/preprocessed/vad_hindi_100k.json"

with open(input_pkl_results,'rb') as f_read:
    out_dict = pickle.load(f_read)
    
with open(vad_file,'r') as f:
    vad_dict = json.load(f)

print(len(out_dict.keys()))
plot_histograms_cfa(out_dict,
                    dataset_json,
                    histogram_dir=histogram_dir, 
                    vad_dict=vad_dict, 
                    th_cfa=th_cfa,
                    threshold_factor=threshold_histo)