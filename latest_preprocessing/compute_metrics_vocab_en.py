#!/usr/bin/env python3

import json
import argparse
import pandas as pd
from collections import defaultdict
from pathlib import Path


def load_vocab(vocab_txt_path):
    vocab = []
    with open(vocab_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                vocab.append(line.split("\t")[0].strip())
    return vocab


def normalize_text(x):
    if x is None:
        return set()
    if isinstance(x, list):
        return set(x)
    if isinstance(x, str):
        return set(x.split())
    raise ValueError(f"Unsupported type: {type(x)}")


def main(args):
    vocab = load_vocab(args.vocab)

    all_pred_keys = ["asr"] + args.pred_keys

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

            gt_words = normalize_text(sample.get("text_lemma"))

            for pk in all_pred_keys:
                pred_words = gt_words if pk == "asr" else normalize_text(sample.get(pk))

                for word in vocab:
                    gt_has = word in gt_words
                    pred_has = word in pred_words

                    counts[pk]["TOTAL"][word] += int(pred_has)

                    if gt_has and pred_has:
                        counts[pk]["TP"][word] += 1
                    elif not gt_has and pred_has:
                        counts[pk]["FP"][word] += 1
                    elif gt_has and not pred_has:
                        counts[pk]["FN"][word] += 1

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

    tables = {
        "TOTAL": make_df("TOTAL"),
        "TP": make_df("TP"),
        "FP": make_df("FP"),
        "FN": make_df("FN"),
    }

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

    # 🔽 WRITE SINGLE CSV
    out_path = Path(args.out_csv)

    with open(out_path, "w", encoding="utf-8") as f:
        for metric_name, df in tables.items():
            # Custom header
            header = [metric_name, "AVG"] + vocab
            f.write(",".join(header) + "\n")

            df.to_csv(f, header=False)

            # 3 empty lines between metrics
            f.write("\n\n\n")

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
        ],
        help="Prediction keys to evaluate"
    )
    parser.add_argument(
        "--out_csv",
        default="evaluation.csv",
        help="Output CSV file"
    )

    main(parser.parse_args())
