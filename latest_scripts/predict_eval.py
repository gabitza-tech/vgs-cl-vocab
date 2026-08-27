import os
import sys
import yaml
import json
import pickle
import pandas as pd
from tqdm import tqdm
from multiprocessing import Pool

# local imports
from utils.utils import (
    get_filtered_segments_cfa_neg_mining,
    get_filtered_segments_dfa_neg_mining,
    get_groundtruth_force_aligns,
    get_groundtruth_force_aligns_hindi,
)
from utils.metrics import evaluate, evaluate_kws

# -----------------------------
# Load config
# -----------------------------
def load_config(config_path, method):
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    cfg_method = cfg[method]
    # Ensure scalar values
    for k, v in cfg_method.items():
        if isinstance(v, list) and len(v) == 1:
            cfg_method[k] = v[0]
    return cfg_method

# -----------------------------
# Detect metadata from path
# -----------------------------
def parse_experiment(root_dir, neg_mining_input):
    base = os.path.basename(root_dir)
    tagger = base.split("_hubert")[0]
    if neg_mining_input:
        print(base)
        if "semantic" in root_dir:
            variant = "neg_mining_semantic"
        else:
            variant = "neg_mining"
        neg_mining = True
    else:
        variant = "normal"
        neg_mining = False
    method = "dfa" if "dfa" in root_dir else "cfa"
    return method, tagger, variant, neg_mining

# ----------------------------- 
# Worker
# -----------------------------
def process_word(args):
    word, cfg, translated, paths, meta = args
    input_dir, dataset_path, vocab, lang, utterance_words = paths
    method, tagger, variant, neg_mining, alignments_dict = meta

    # Load correct pickle depending on method
    try:
        if method == "cfa":
            pkl_path = f"{input_dir}/cfa_pairs_{word}.pkl"
        else:  # DFA
            pkl_path = f"{input_dir}/dfa_pairs_{word}.pkl"

        with open(pkl_path, 'rb') as f:
            align_dict = pickle.load(f)

    except Exception as e:
        print(f"Failed loading {word} ({method}): {e}")
        return None

    results = []

    # Extract params
    th_local = cfg.get("th_local")
    th_global = cfg.get("th_global")
    min_dur_local = cfg.get("min_duration_local", 0)
    min_dur_global = cfg.get("min_duration_global", 0)
    onset = cfg.get("onset", 0)
    offset = cfg.get("offset", 0)
    bin_size = cfg.get("bin_size", 0.02)
    th_iou = cfg.get("th_iou", 0.5)
    top_n = cfg.get("top_n", 10)

    # Call the correct filtering function
    if method == "cfa":
        pred_segments = get_filtered_segments_cfa_neg_mining(
            align_dict,
            dataset_path,
            th_local,
            th_global,
            min_dur_local,
            min_dur_global,
            onset,
            offset,
            neg_mining,
            bin_size
        )
    else:  # DFA
        pred_segments = get_filtered_segments_dfa_neg_mining(
            word_data=align_dict,
            input_dataset=dataset_path,
            th_global=th_global,
            min_dur_local=min_dur_local,
            min_dur_global=min_dur_global,
            onset=onset,
            offset=offset,
            neg_mining=neg_mining,
            bin_size=bin_size
        )

    # Evaluate
    if th_iou == -1:
        acc = evaluate_kws(utterance_words, pred_segments[:top_n], word, top_n, translated, lang)
    else:
        if lang == "en":
            true_segments = get_groundtruth_force_aligns(pred_segments[:top_n], alignments_dict, word)
        else:
            true_segments = get_groundtruth_force_aligns_hindi(pred_segments[:top_n], alignments_dict, word, translated)

        acc, _ = evaluate(true_segments, pred_segments[:top_n], n=top_n, thresh=th_iou)
    
    # -----------------------------
    # ✨ WRITE RESULTS FILE
    # -----------------------------
    
    if variant == "normal":
        output_dir = input_dir+"-pred-hindi"
    elif variant == "neg_mining":
        output_dir = input_dir+"-pred-hindi-nm"
    else:
        output_dir = input_dir+"-pred-hindi-nms"

    os.makedirs(output_dir, exist_ok=True)

    out_file = os.path.join(output_dir, f"results_{word}.txt")

    write_header = not os.path.exists(out_file)

    with open(out_file, "a") as f:
        if write_header:
            if method == "cfa":
                f.write("th_local,th_global,min_dur_local,min_dur_global,onset,offset,th_iou,P@10\n")
            else:
                f.write("th_global,min_dur_local,min_dur_global,onset,offset,th_iou,P@10\n")
            
        if method == "cfa":
            f.write(
                    f"{th_local},{th_global},{min_dur_local},{min_dur_global},{onset},{offset},{th_iou},{acc}\n"
                )
        else:
            f.write(
                    f"{th_global},{min_dur_local},{min_dur_global},{onset},{offset},{th_iou},{acc}\n"
                )
                
    
    results.append(acc)
    return results[0] if results else None
# -----------------------------
# Main pipeline
# -----------------------------
def run_pipeline(root_dir, dataset_path, vocab_path, lang, config_path, neg_mining_input=False):
    
    num_workers = 20
    
    # load dataset
    with open(dataset_path, 'r') as f:
        falign_list = f.readlines()

    alignments_dict = {}  # exactly like the original script
    utterance_words = {}
    for line in falign_list:
        data = json.loads(line.strip())
        utterance_words[data['audio_filepath']] = [w[0] for w in data['forced_alignments_lemma']]
        alignments_dict[data['audio_filepath']] = data

    input_dirs = [os.path.join(root_dir, d) for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]

    for input_dir in input_dirs:
        if "-pred" in input_dir:
            continue
        if "asr" not in input_dir:
            continue
        method, tagger, variant, neg_mining = parse_experiment(input_dir, neg_mining_input)
        cfg = load_config(config_path, method)

        print(f"\nRunning: {method} | {lang} | {tagger} | {variant}")

        
        words = []
        translated = {}
        with open(vocab_path, 'r') as f:
            for row in f.readlines():
                parts = row.strip().split('\t')
                words.append(parts[0])
                translated[parts[0]] = [tr.strip() for tr in parts[2].split(',')]
                
        args = [
            (w, cfg, translated, (input_dir, dataset_path, vocab_path, lang, utterance_words), (method, tagger, variant, neg_mining, alignments_dict))
            for w in words
        ]

        with Pool(processes=cfg.get("workers", num_workers)) as pool:
            scores = list(tqdm(pool.imap(process_word, args), total=len(args)))

        # Filter out None scores
        scores = [s for s in scores if s is not None]
        avg_score = sum(scores) / len(scores) if scores else 0

        # Print intermediate average for this folder
        print(f"Intermediate avg score for {method} | {lang} | {tagger} | {variant}: {avg_score:.4f}")

        # CSV path depends on variant
        final_csv_path = f"final_results_{method}_{variant}.csv"
        # Create file with headers if it doesn't exist
        if not os.path.exists(final_csv_path):
            pd.DataFrame(columns=["method","lang","tagger","variant","avg_score"]).to_csv(final_csv_path, index=False)

        # Append results
        df_row = pd.DataFrame([{
            "method": method,
            "lang": lang,
            "tagger": tagger,
            "variant": variant,
            "avg_score": avg_score
        }])
        df_row.to_csv(final_csv_path, mode='a', index=False, header=False)
        
# -----------------------------
# Entry
# -----------------------------
if __name__ == "__main__":
    root_dir = sys.argv[1]
    dataset_path = sys.argv[2]
    vocab_path = sys.argv[3]
    lang = sys.argv[4]
    config_path = sys.argv[5]
    neg_mining_input = sys.argv[6].lower() == "true" if len(sys.argv) > 6 else False

    run_pipeline(root_dir, dataset_path, vocab_path, lang, config_path, neg_mining_input)