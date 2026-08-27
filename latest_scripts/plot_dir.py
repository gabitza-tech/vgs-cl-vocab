import sys
import json
import os
import pickle
from utils.graphs import plot_histograms


input_folder = sys.argv[1]      # folder containing cfa_pairs_{word}.pkl files

dataset_json = sys.argv[3]

threshold_histo = float(sys.argv[4])
th_cfa= float(sys.argv[5])

histogram_dir = sys.argv[2] + "_" + str(threshold_histo) + "_" + str(th_cfa) 
align_mode = sys.argv[6]
vad_file = "dataset_multiling/preprocessed/vad_hindi_100k.json"

# Load VAD dict
with open(vad_file, 'r') as f:
    vad_dict = json.load(f)

# Make sure histogram_dir exists
os.makedirs(histogram_dir, exist_ok=True)

# Loop through all PKL files in the input folder
for filename in os.listdir(input_folder):
    if filename.startswith(f"{align_mode}_pairs_") and filename.endswith(".pkl"):
        word = filename[len(f"{align_mode}_pairs_"):-len(".pkl")]
        input_pkl_path = os.path.join(input_folder, filename)

        # Load the pickle file
        with open(input_pkl_path, 'rb') as f_read:
            out_dict = pickle.load(f_read)

        print(f"Processing '{filename}' with {len(out_dict.keys())} entries")

        # Create subdir for this word
        word_plot_dir = os.path.join(histogram_dir, f"plots_{word}")
        os.makedirs(word_plot_dir, exist_ok=True)

        # Call the plotting function
        plot_histograms(
            out_dict,
            dataset_json,
            histogram_dir=word_plot_dir,
            vad_dict=vad_dict,
            th_cfa=th_cfa,
            threshold_factor=threshold_histo,
            align_mode=align_mode
        )

        print(f"Saved plots to '{word_plot_dir}'\n")
