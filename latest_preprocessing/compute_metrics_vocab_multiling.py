#!/usr/bin/env python3

import json
import argparse
import pandas as pd
from collections import defaultdict
from pathlib import Path

def load_vocab(vocab_txt_path, mode="english"):
    """
    Load vocab.
    - english mode: returns list of English words (first column)
    - hindi_vocab mode: returns list of English words + dict[word] = list of Hindi synonyms (from 3rd column)
    """
    english_words = []
    synonyms_dict = {}
    with open(vocab_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            cols = line.strip().split("\t")
            eng = cols[0].strip()
            english_words.append(eng)
            if mode == "hindi_vocab":
                if len(cols) >= 3:
                    syns = [s.strip() for s in cols[2].split(",")]
                    synonyms_dict[eng] = syns
                else:
                    synonyms_dict[eng] = []
    if mode == "hindi_vocab":
        return english_words, synonyms_dict
    return english_words

def normalize_text(x):
    """Convert string or list to set"""
    if x is None:
        return set()
    if isinstance(x, list):
        return set(x)
    if isinstance(x, str):
        return set(x.split())
    raise ValueError(f"Unsupported type: {type(x)}")

def main(args):
    mode = args.mode.lower()
    print(args.mode)
    if mode not in ["english", "hindi_translation", "hindi_vocab"]:
        raise ValueError(f"Unknown mode {args.mode}")

    if mode == "hindi_vocab" or "hindi_text_lemma" in args.pred_keys:
        vocab, synonyms_dict = load_vocab(args.vocab, mode="hindi_vocab")
    else:
        vocab = load_vocab(args.vocab, mode="english")

    all_pred_keys = ["asr"] + args.pred_keys

    # Initialize counts
    counts = {
        pk: {
            "TP": defaultdict(int),
            "FP": defaultdict(int),
            "FN": defaultdict(int),
            "TOTAL": defaultdict(int),
        }
        for pk in all_pred_keys
    }

    num_samples = 0
    with open(args.jsonl, "r", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            num_samples += 1

            # Ground truth words
            if mode == "english":
                gt_words = normalize_text(sample.get("text_lemma"))
            elif mode == "hindi_translation":
                gt_words = normalize_text(sample.get("translation_lemma"))
            elif mode == "hindi_vocab":
                try:
                    gt_words = normalize_text(sample.get("romanized_text"))
                except:
                    gt_words = normalize_text(sample.get("romanized_text"))    
            for pk in all_pred_keys:
                # Prediction words
                if pk == "asr":
                    if mode == "hindi_translation":
                        pred_words = normalize_text(sample.get("translation_lemma"))
                    elif mode == "hindi_vocab":
                        try:
                            gt_words = normalize_text(sample.get("romanized_text"))
                        except:
                            gt_words = normalize_text(sample.get("romanized_text"))   
                    else:
                        pred_words = gt_words
                else:
                    pred_words = normalize_text(sample.get(pk))

                if mode in ["english", "hindi_translation"]:
                    for word in vocab:
                        gt_has = word in gt_words
                        if pk == "hindi_text_lemma":
                            synonyms = synonyms_dict.get(word, [])
                            pred_has = any(s in pred_words for s in synonyms)
                        else:
                            pred_has = word in pred_words

                        counts[pk]["TOTAL"][word] += int(pred_has)

                        if gt_has and pred_has:
                            counts[pk]["TP"][word] += 1
                        elif not gt_has and pred_has:
                            counts[pk]["FP"][word] += 1
                        elif gt_has and not pred_has:
                            counts[pk]["FN"][word] += 1

                elif mode == "hindi_vocab":
                    
                    for eng_word in vocab:
                        synonyms = synonyms_dict.get(eng_word, [])

                        # Ground truth: any Hindi synonym appears in romanized_text_lemma
                        gt_has_word = any(s in gt_words for s in synonyms)
                            
                        # Prediction: English word appears in captions (prediction)'=
                        if pk == "asr":
                            pred_has_word = gt_has_word
                        else:
                            pred_has_word = eng_word in pred_words


                        counts[pk]["TOTAL"][eng_word] += int(pred_has_word)

                        if gt_has_word and pred_has_word:
                            counts[pk]["TP"][eng_word] += 1
                        elif not gt_has_word and pred_has_word:
                            counts[pk]["FP"][eng_word] += 1
                        elif gt_has_word and not pred_has_word:
                            counts[pk]["FN"][eng_word] += 1
                            

    def make_df(metric):
        df = pd.DataFrame(
            {
                pk: [counts[pk][metric][w] for w in vocab]
                for pk in all_pred_keys
            },
            index=vocab
        ).T
        avg = df.mean(axis=1)
        df = df.astype(int)
        df.insert(0, "AVG", avg)
        return df

    # Count tables
    tables = {
        "TOTAL": make_df("TOTAL"),
        "TP": make_df("TP"),
        "FP": make_df("FP"),
        "FN": make_df("FN"),
    }

    # Compute precision/recall/f1
    precision, recall, f1 = {}, {}, {}
    for pk in all_pred_keys:
        p_vals, r_vals, f_vals = [], [], []

        for w in vocab:
            tp = counts[pk]["TP"][w]
            fp = counts[pk]["FP"][w]
            fn = counts[pk]["FN"][w]

            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

            p_vals.append(p)
            r_vals.append(r)
            f_vals.append(f)

        precision[pk] = p_vals
        recall[pk] = r_vals
        f1[pk] = f_vals

    def metric_df(metric_dict):
        df = pd.DataFrame(metric_dict, index=vocab).T
        df.insert(0, "AVG", df.mean(axis=1))
        return df

    tables["PRECISION"] = metric_df(precision)
    tables["RECALL"] = metric_df(recall)
    tables["F1_score"] = metric_df(f1)

    # Write all metrics to a single CSV
    out_path = Path(args.out_csv)
    with open(out_path, "w", encoding="utf-8") as f:
        for metric_name, df in tables.items():
            header = [metric_name, "AVG"] + vocab
            f.write(",".join(header) + "\n")
            df.to_csv(f, header=False)
            f.write("\n\n\n")  # 3 empty lines

    print(f"✔ Evaluation complete")
    print(f"✔ Samples processed: {num_samples}")
    print(f"✔ Output written to: {out_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", required=True, help="Path to JSONL file")
    parser.add_argument("--vocab", required=True, help="Vocabulary .txt file")
    parser.add_argument(
        "--pred_keys",
        nargs="+",
        default=[
            "tag2text_caption_lemma",
            "blip2-opt-2.7b_topk_caption_lemma",
            "git-large-coco_topk_caption_lemma",
            "tag2text+blip2",
            "tag2text+coco",
            "blip2+coco",
            "tag2text+blip2+coco",
            "english_text_lemma"
        ],
        help="Prediction keys to evaluate"
    )
    parser.add_argument(
        "--out_csv",
        default="evaluation.csv",
        help="Output CSV file"
    )
    parser.add_argument(
        "--mode",
        choices=["english", "hindi_translation", "hindi_vocab"],
        default="english",
        help="Evaluation mode"
    )

    main(parser.parse_args())
