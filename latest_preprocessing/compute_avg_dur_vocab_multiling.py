#!/usr/bin/env python3

import json
import argparse
import pandas as pd
import soundfile as sf
from collections import defaultdict
from pathlib import Path


# ---------- Utilities ----------

def load_vocab(vocab_txt_path, mode="english"):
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
                    synonyms_dict[eng] = [s.strip() for s in cols[2].split(",") if s.strip()]
                else:
                    synonyms_dict[eng] = []
    if mode == "hindi_vocab":
        return english_words, synonyms_dict
    return english_words, None


def normalize_text(x):
    if x is None:
        return set()
    if isinstance(x, list):
        return set(x)
    if isinstance(x, str):
        return set(x.split())
    raise ValueError(f"Unsupported type: {type(x)}")


def get_audio_duration(audio_path):
    with sf.SoundFile(audio_path) as f:
        return len(f) / f.samplerate


def get_gt_and_pred_has(mode, pk, word, gt_words, pred_words, synonyms_dict=None):
    if mode in ["english", "hindi_translation"]:
        gt_has = word in gt_words
        if pk == "hindi_text_lemma":
            synonyms = synonyms_dict.get(word, [])
            pred_has = any(s in pred_words for s in synonyms)
        else:
            pred_has = word in pred_words
        
        return gt_has, pred_has

    # hindi_vocab
    synonyms = synonyms_dict.get(word, [])
    gt_has = any(s in gt_words for s in synonyms)
    pred_has = gt_has if pk == "asr" else word in pred_words
    return gt_has, pred_has


# ---------- Main ----------

def main(args):
    mode = args.mode.lower()
    if mode not in ["english", "hindi_translation", "hindi_vocab"]:
        raise ValueError(f"Unknown mode: {mode}")

    if mode == "hindi_vocab":
        vocab, synonyms_dict = load_vocab(args.vocab, mode="hindi_vocab")
    else:
        vocab, synonyms_dict = load_vocab(args.vocab, mode="english")

    all_pred_keys = ["asr"] + args.pred_keys

    # Initialize accumulators
    duration_sum = {pk: defaultdict(float) for pk in all_pred_keys}
    count = {pk: defaultdict(int) for pk in all_pred_keys}

    total_audio_duration = 0.0
    num_samples = 0

    with open(args.jsonl, "r", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            num_samples += 1

            audio_path = sample["audio_filepath"]
            audio_duration = get_audio_duration(audio_path)
            total_audio_duration += audio_duration

            # Ground truth
            if mode == "english":
                gt_words = normalize_text(sample.get("text_lemma"))
            elif mode == "hindi_translation":
                gt_words = normalize_text(sample.get("translation_lemma"))
            elif mode == "hindi_vocab":
                gt_words = normalize_text(sample.get("romanized_text_lemma"))

            for pk in all_pred_keys:
                if pk == "asr":
                    if mode == "hindi_translation":
                        pred_words = normalize_text(sample.get("translation_lemma"))
                    elif mode == "hindi_vocab":
                        pred_words = normalize_text(sample.get("romanized_text_lemma"))
                    else:
                        pred_words = gt_words
                else:
                    pred_words = normalize_text(sample.get(pk))

                # Check each vocab word
                for word in sorted(vocab):
                    _, pred_has = get_gt_and_pred_has(
                        mode=mode,
                        pk=pk,
                        word=word,
                        gt_words=gt_words,
                        pred_words=pred_words,
                        synonyms_dict=synonyms_dict
                    )
                    if pred_has:
                        count[pk][word] += 1
                        duration_sum[pk][word] += audio_duration  # full sample duration

    # Build per-word average duration table
    df = pd.DataFrame(
        {
            pk: [
                (duration_sum[pk][w] / count[pk][w]) if count[pk][w] > 0 else 0.0
                for w in sorted(vocab)
            ]
            for pk in sorted(all_pred_keys)
        },
        index=vocab
    ).T

    df.insert(0, "AVG", df.mean(axis=1))

    avg_dataset_audio_duration = total_audio_duration / num_samples if num_samples > 0 else 0.0

    out_path = Path(args.out_csv)
    with open(out_path, "w", encoding="utf-8") as f:
        header = ["AVG_DURATION_PER_WORD", "AVG"] + sorted(vocab)
        f.write(",".join(header) + "\n")
        df.to_csv(f, header=False)
        f.write("\n\nDATASET_AVERAGES\n")
        f.write(f"AVG_AUDIO_DURATION,{avg_dataset_audio_duration}\n")

    print("✔ Duration evaluation complete")
    print(f"✔ Samples processed: {num_samples}")
    print(f"✔ Avg audio duration: {avg_dataset_audio_duration:.3f}s")
    print(f"✔ Output written to: {out_path.resolve()}")


# ---------- CLI ----------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", required=True)
    parser.add_argument("--vocab", required=True)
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
        ]
    )
    parser.add_argument("--out_csv", default="average_duration.csv")
    parser.add_argument(
        "--mode",
        choices=["english", "hindi_translation", "hindi_vocab"],
        default="english"
    )
    main(parser.parse_args())
