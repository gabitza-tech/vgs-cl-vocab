import sys
import json
import os
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
# local imports
from utils.utils import (
    get_filtered_segments_cfa_neg_mining,
    get_groundtruth_force_aligns,
    get_groundtruth_force_aligns_hindi,
    get_groundtruth_force_aligns_yoruba,
    write_seg_disk
)
from utils.metrics import evaluate, evaluate_kws
import pickle
import time


# ---------------------------------------
input_dataset = sys.argv[1]
input_dir = sys.argv[2]
input_vocab = sys.argv[3]
lang = sys.argv[4]
neg_mining = sys.argv[5].lower() == "true"
out_dir = sys.argv[6]
# ---------------- CONFIG ----------------
# Postprocessing Hyper-params

th_local_list = [0.6,0.7]#[0.6,0.7,0.8] # Filter the alignment between 2 audios with CFA
th_global_list = [0.5,0.6,0.7]#[0.3,0.4,0.5,0.6] # Filter the aggregated histogram for an audio
min_duration_local_list = [0.2]#[0.0,0.2]
min_duration_global_list = [0.2]#[0.0,0.2]
onset_list = [0.0]#[0.0,0.1]
offset_list = [0.0,0.1]#[0.0,0.1]
bin_size = 0.02

# Evaluation 
th_iou_list = [0.5] # IoU ths
top_n = 10 # Top N retrieved segments
save_disk = False # Decide if segments predicted should be saved on disk

# ---------- Load global resources ----------
with open(input_dataset, 'r') as f:
    falign_list = f.readlines()
    
    utterance_words = {}
    alignments_dict = {}
    for line in falign_list:
        data = json.loads(line.strip())
        if lang == "yoruba":
            words_fa = [word[0] for word in data['gt_alignments']]
        else:
            words_fa = [word[0] for word in data['forced_alignments_lemma']]
        utterance_words[data['audio_filepath']] = words_fa
        alignments_dict[data['audio_filepath']] = data

words = []
translated = {}
with open(input_vocab, 'r') as f:
    for row in f.readlines():
        parts = row.strip().split('\t')
        words.append(parts[0])
        translated[parts[0]] = [tr.strip() for tr in parts[2].split(',')]

os.makedirs(out_dir, exist_ok=True)

# ---------- Worker function ----------
def process_word(word):
    print(f"[PID {os.getpid()}] Processing {word}")

    out_file = f"{out_dir}/results_{word}.txt"
    
    try:
        input_pkl = f"{input_dir}/cfa_pairs_{word}.pkl"
        with open(input_pkl, 'rb') as f_read:
            align_dict = pickle.load(f_read)
    except Exception as err:
        print(err)
        input_pkl =  f'{input_dir}/cfa_pairs_dev_10k_{lang}_{word}_VAD.pkl'
        with open(input_pkl, 'rb') as f_read:
            align_dict = pickle.load(f_read)

    
    with open(out_file, 'w') as f:
        f.write(f"th_local,th_global,min_dur_local,min_dur_global,onset,offset,th_iou,P@{top_n}\n")

        for onset in onset_list:
            for offset in offset_list:
                for min_dur_local in min_duration_local_list:
                    for min_dur_global in min_duration_global_list:
                        for th_local in th_local_list:
                            for th_global in th_global_list:
                                
                                pred_segments = get_filtered_segments_cfa_neg_mining(
                                    align_dict,
                                    input_dataset,
                                    th_local,
                                    th_global,
                                    min_dur_local,
                                    min_dur_global,
                                    onset,
                                    offset,
                                    neg_mining,
                                    bin_size
                                )
                                
                                for th_iou in th_iou_list:  
                                        
                                    if th_iou == -1: # KWS case
                                        acc = evaluate_kws(utterance_words, 
                                                           pred_segments[:top_n], 
                                                           word, 
                                                           top_n, 
                                                           translated, 
                                                           lang)
                                    else:
                                        if lang == "en":
                                            true_segments = get_groundtruth_force_aligns(
                                                pred_segments[:top_n],
                                                alignments_dict,
                                                word
                                            )
                                        elif lang == "yoruba":
                                            true_segments = get_groundtruth_force_aligns_yoruba(
                                                pred_segments[:top_n],
                                                alignments_dict,
                                                word,
                                                translated
                                            )
                                        else:
                                            true_segments = get_groundtruth_force_aligns_hindi(
                                                pred_segments[:top_n],
                                                alignments_dict,
                                                word,
                                                translated
                                            )

                                        acc, results = evaluate(
                                            true_segments,
                                            pred_segments[:top_n],
                                            n=top_n,
                                            thresh=th_iou
                                        )
                                    
                                    f.write(
                                        f"{th_local},{th_global},{min_dur_local},{min_dur_global},{onset},{offset},{th_iou},{acc}\n"
                                    )
                                    
                                    if th_iou == -1 or not save_disk:
                                        continue
                                    else:
                                        out_dir_config = os.path.join(out_dir,f"out_{word}_{th_global}_{th_local}_{min_dur_local}_{min_dur_global}_{onset}_{offset}_{th_iou}_{top_n}") 
                                        if not os.path.exists(out_dir_config):
                                            os.mkdir(out_dir_config)
                                                
                                        # Save predictions to disk with {out_dir}/{audio_filename}-{start}-{end}-{is_correct}.wav
                                        for seg in pred_segments[:top_n]:
                                                write_seg_disk(seg['name'], seg['segment'], results, out_dir_config)

    return word

if __name__ == "__main__":
    #n_workers = min(cpu_count(), len(words))  # don’t overspawn
    n_workers = 20
    print(f"Running with {n_workers} workers")

    with Pool(processes=n_workers) as pool:
        list(tqdm(pool.imap_unordered(process_word, words), total=len(words)))
