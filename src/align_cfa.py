"""
Cross-modal Forced Alignment (CFA) pair generation pipeline.

For each word in a target vocabulary, this script:
  1. Finds every audio clip aligned to that word (+ its translations).
  2. Computes frame-level cosine-similarity "positive" pairs between all
     of those clips using pre-extracted HuBERT features.
  3. Optionally mines "negative" pairs (via `nm` or `snm` strategies) so
     downstream training/eval has hard/random negatives too.
  4. Saves one pickle per word with everything needed for CFA scoring.

Usage:
    python cfa_pipeline.py config.yaml
"""

import json
import os
import pickle
import random
import sys
import time
import wave

import torch
import yaml
from tqdm import tqdm

from utils.utils import compute_similarity_matrix, create_directories, create_alignment_dataset
from utils.graphs import plot_histograms, get_frame_range, plot_frame_level_heatmap

SAMPLE_RATE = 16_000
MIN_NEGATIVE_SAMPLES = 50


# --------------------------------------------------------------------------- #
# Config & directories
# --------------------------------------------------------------------------- #
def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def setup_output_dirs(config):
    results_dir, mode_dir, histogram_dir = create_directories(
        config.get("results_dir"),
        config["input_embs"],
        config["mode"],
        config["lang"],
        config.get("plot_histo", False),
        config["filtering"],
        config["method"],
    )
    print(results_dir)
    print(mode_dir)
    print(histogram_dir)
    return results_dir, mode_dir, histogram_dir


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_vocabulary(vocab_path):
    """Read `word <tab> ... <tab> comma-separated translations` per line."""
    words = []
    translated_sets = {}

    with open(vocab_path, "r") as f:
        for row in f:
            parts = row.strip().split("\t")
            word, translations = parts[0], parts[2]
            words.append(word)
            translated_sets[word] = {tr.strip() for tr in translations.split(",")}

    return words, translated_sets


def load_cooccurrence(cooc_path, words):
    """Read `word <tab> cooc1 <tab> cooc2 ...` per line."""
    cooc_dict = {}
    with open(cooc_path, "r") as f:
        for row in f:
            parts = row.strip().split("\t")
            cooc_dict[parts[0]] = parts[1:]

    words_and_cooc = set(words)
    for cooc_words in cooc_dict.values():
        words_and_cooc.update(cooc_words)

    return cooc_dict, words_and_cooc


def load_vad(vad_path):
    with open(vad_path, "r") as f:
        return json.load(f)


def load_features(embs_path, device="cuda"):
    """Load pre-extracted HuBERT features.

    Returns:
        extracted_feats: raw dict as saved on disk (still has 'feats_filtered' etc.)
        all_feats: {audio_path: filtered feature tensor on `device`}
    """
    extracted_feats = torch.load(embs_path, map_location="cpu", mmap=True)
    all_feats = {
        key: torch.tensor(value["feats_filtered"], dtype=torch.float32, device=device)
        for key, value in extracted_feats.items()
    }
    return extracted_feats, all_feats


def has_extracted_features(extracted_feats, audio):
    """True if `audio` has usable (non-empty) pre-extracted features."""
    try:
        return bool(extracted_feats[audio])
    except (KeyError, TypeError):
        return False


def get_audio_duration(audio_path, sample_rate=SAMPLE_RATE):
    with wave.open(audio_path, "rb") as wav_file:
        num_samples = wav_file.getnframes()
    return num_samples / sample_rate


# --------------------------------------------------------------------------- #
# Negative mining
# --------------------------------------------------------------------------- #
def sample_negatives(candidate_pool, positive_set, num_positive, min_samples=MIN_NEGATIVE_SAMPLES):
    """Randomly sample negatives, excluding positives, capped at max(num_positive, min_samples)."""
    pool = list(set(candidate_pool) - positive_set)
    num_samples = min(max(num_positive, min_samples), len(pool))
    return random.sample(pool, num_samples)


def negatives_semantic(tag, cooc_dict, all_tag_audios, positive_set):
    """Semantic Negative Mining (snm): draw from tags that co-occur with `tag`."""
    candidate_pool = set()
    for cooc_tag in cooc_dict.get(tag, []):
        candidate_pool.update(all_tag_audios.get(cooc_tag, []))
    return sample_negatives(candidate_pool, positive_set, len(positive_set))


def negatives_random(all_dataset_audios, positive_set):
    """Negative Mining (nm): draw from the entire dataset."""
    return sample_negatives(all_dataset_audios, positive_set, len(positive_set))


def get_negative_samples(tag, filtering, tag_audios, all_tag_audios, cooc_dict, all_dataset_audios):
    """Dispatch to the configured mining strategy. Returns [] if none applies (e.g. filtering='positive')."""
    positive_set = set(tag_audios)

    if filtering == "snm":
        return negatives_semantic(tag, cooc_dict, all_tag_audios, positive_set)
    if filtering == "nm":
        return negatives_random(all_dataset_audios, positive_set)
    return []


# --------------------------------------------------------------------------- #
# Pair mining for a single word
# --------------------------------------------------------------------------- #
def ensure_audio_entry(output_dict, audio, filtering):
    """Lazily create the output_dict record for `audio` the first time we see it."""
    if audio in output_dict:
        return
    output_dict[audio] = {"cfa": {}, "total_dur": get_audio_duration(audio)}
    if filtering in ("nm", "snm"):
        output_dict[audio]["negative_cfa"] = {}


def similarity_scores(x_feats, y_feats):
    """Cosine similarity between two feature sequences, max-pooled over each axis."""
    sim_matrix = compute_similarity_matrix(x_feats, y_feats, method="cosine").nan_to_num_(nan=0.0)
    x_max_sim = sim_matrix.max(dim=1).values.half().cpu().numpy()
    y_max_sim = sim_matrix.max(dim=0).values.half().cpu().numpy()
    return sim_matrix, x_max_sim, y_max_sim


def mine_positive_pairs(audio1, tag_audios, start_idx, extracted_feats, all_feats, output_dict, filtering):
    """Pair audio1 against every later clip in tag_audios, storing mutual max-similarity scores."""
    x_feats = all_feats[audio1]

    for j in range(start_idx + 1, len(tag_audios)):
        audio2 = tag_audios[j]
        if not has_extracted_features(extracted_feats, audio2):
            continue

        ensure_audio_entry(output_dict, audio1, filtering)
        ensure_audio_entry(output_dict, audio2, filtering)

        y_feats = all_feats[audio2]
        _, audio1_max_sim, audio2_max_sim = similarity_scores(x_feats, y_feats)

        output_dict[audio1]["cfa"][audio2] = audio1_max_sim
        output_dict[audio2]["cfa"][audio1] = audio2_max_sim

    return x_feats


def mine_negative_pairs(audio1, x_feats, negative_samples, extracted_feats, all_feats, output_dict):
    """Pair audio1 against its sampled negatives, storing audio1's max-similarity scores."""
    for neg_audio in negative_samples:
        if neg_audio == audio1 or not has_extracted_features(extracted_feats, neg_audio):
            continue

        y_feats = all_feats[neg_audio]
        _, audio1_max_sim, _ = similarity_scores(x_feats, y_feats)
        output_dict[audio1]["negative_cfa"][neg_audio] = audio1_max_sim


def plot_pair_heatmap(sim_matrix, tag_alignments, audio1, audio2, pair_idx, input_embs, histogram_dir):
    """Optional per-pair attention heatmap (only called when plot_histo is enabled)."""
    frame_shift = 0.04 if "nemo" in input_embs else 0.02
    ranges1 = get_frame_range(tag_alignments[audio1], frame_shift=frame_shift)
    ranges2 = get_frame_range(tag_alignments[audio2], frame_shift=frame_shift)

    filename1 = os.path.splitext(os.path.basename(audio1))[0]
    filename2 = os.path.splitext(os.path.basename(audio2))[0]
    out_file_att = os.path.join(histogram_dir, f"att_{filename1}_{filename2}.png")

    plot_frame_level_heatmap(
        sim_matrix.cpu().numpy(),
        [r[0] for r in ranges1],
        [r[0] for r in ranges2],
        ranges1,
        ranges2,
        pair_idx,
        out_file=out_file_att,
    )


def process_word(tag, mode_dir, all_tag_audios, all_alignments, negative_samples,
                  extracted_feats, all_feats, config):
    """Mine positive (+ optional negative) pairs for one vocabulary word and save the result."""
    filtering = config["filtering"]
    tag_audios = all_tag_audios[tag]
    tag_alignments = all_alignments[tag]

    output_dict = {}
    start_time_tag = time.time()

    for i in tqdm(range(len(tag_audios) - 1)):
        audio1 = tag_audios[i]
        if not has_extracted_features(extracted_feats, audio1):
            continue

        x_feats = mine_positive_pairs(
            audio1, tag_audios, i, extracted_feats, all_feats, output_dict, filtering
        )

        if filtering in ("nm", "snm"):
            mine_negative_pairs(audio1, x_feats, negative_samples, extracted_feats, all_feats, output_dict)

    outfile = os.path.join(mode_dir, f"cfa_pairs_{tag}.pkl")
    with open(outfile, "wb") as f:
        pickle.dump(output_dict, f)

    duration = time.time() - start_time_tag
    print(f"Time taken for word {tag} was {duration} seconds")

    return output_dict, outfile


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def build_pipeline_inputs(config):
    """Load every dataset artifact the pipeline needs, keyed by name."""
    words, translated_sets = load_vocabulary(config["input_vocab"])
    cooc_dict, words_and_cooc = load_cooccurrence(config["input_cooc"], words)
    vad_dict = load_vad(config["vad"])
    extracted_feats, all_feats = load_features(config["input_embs"])
    all_tag_audios, all_alignments = create_alignment_dataset(
        config["input_json"], translated_sets, words_and_cooc, config["mode"], config["lang"]
    )

    return {
        "words": words,
        "cooc_dict": cooc_dict,
        "vad_dict": vad_dict,
        "extracted_feats": extracted_feats,
        "all_feats": all_feats,
        "all_dataset_audios": list(extracted_feats.keys()),
        "all_tag_audios": all_tag_audios,
        "all_alignments": all_alignments,
    }


def main(config_path):
    start = time.time()
    config = load_config(config_path)
    _, mode_dir, histogram_dir = setup_output_dirs(config)

    data = build_pipeline_inputs(config)
    print(f"Time taken to setup: {time.time() - start:.2f} seconds")

    for tag in data["words"]:
        negative_samples = get_negative_samples(
                    tag, 
                    config["filtering"], 
                    data["all_tag_audios"][tag],
                    data["all_tag_audios"], 
                    data["cooc_dict"], 
                    data["all_dataset_audios"],
        )
        print(f"{len(data['all_tag_audios'][tag])} samples for word {tag}.")
        print(f"{len(negative_samples)} negative samples for word {tag}.")

        output_dict, _ = process_word(
            tag, 
            mode_dir, 
            data["all_tag_audios"], 
            data["all_alignments"],
            negative_samples, 
            data["extracted_feats"], 
            data["all_feats"], 
            config,
        )

        if config.get("plot_histo", False):
            plot_histograms(
                output_dict, config["input_json"],
                histogram_dir=histogram_dir, 
                th_cfa=0, 
                threshold_factor=0,
                vad_dict=data["vad_dict"],
            )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python cfa_pipeline.py <config.yaml>")
    main(sys.argv[1])