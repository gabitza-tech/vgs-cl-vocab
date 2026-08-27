import os
import csv
import re
from collections import defaultdict

def parse_root_dir(root_dir):
    """
    Extract method, language, and allowed modes from root dir name.
    """
    name = os.path.basename(root_dir)

    method = "dfa" if "dfa" in name else "cfa"
    lang = "en" if "_en_" in name else "hindi"

    if "neg_mining-semantic" in name:
        allowed_modes = {"nms"}
    elif "neg_mining" in name:
        allowed_modes = {"nm", "positive"}
    else:
        allowed_modes = {"positive"}

    return method, lang, allowed_modes


def parse_subdir(subdir_name):
    """
    Extract tagger and mode from subdir name.
    """
    # Tagger = everything before `_hubert_en`
    tagger = subdir_name.split("_hubert_en")[0]

    if "-pred-nms" in subdir_name:
        mode = "nms"
    elif "-pred-nm" in subdir_name:
        mode = "nm"
    elif "-pred" in subdir_name:
        mode = "positive"
    else:
        mode = "unknown"

    return tagger, mode


def read_p_at_10(file_path):
    """
    Read P@10 value from results file (supports both DFA and CFA).
    """
    with open(file_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            return float(row["P@10"])
    return None


def aggregate(root_dir):
    method, lang, allowed_modes = parse_root_dir(root_dir)

    # mode -> list of rows
    results = defaultdict(list)

    for subdir in os.listdir(root_dir):
        subdir_path = os.path.join(root_dir, subdir)
        if not os.path.isdir(subdir_path):
            continue

        tagger, mode = parse_subdir(subdir)

        if mode not in allowed_modes:
            continue

        word_scores = {}
        for fname in os.listdir(subdir_path):
            if not fname.startswith("results_") or not fname.endswith(".txt"):
                continue

            word = fname[len("results_"):-len(".txt")]
            fpath = os.path.join(subdir_path, fname)

            score = read_p_at_10(fpath)
            if score is not None:
                word_scores[word] = score

        if not word_scores:
            continue

        avg_score = sum(word_scores.values()) / len(word_scores)

        results[mode].append({
            "method": method,
            "lang": lang,
            "tagger": tagger,
            "mode": mode,
            "avg_score": avg_score,
            "words": word_scores
        })

    return results


def write_csvs(root_dir, aggregated):
    method, lang, _ = parse_root_dir(root_dir)

    for mode, rows in aggregated.items():
        if not rows:
            continue

        # Collect all words across rows
        all_words = set()
        for r in rows:
            all_words.update(r["words"].keys())

        all_words = sorted(all_words)

        out_file = f"results_{method}_{lang}_{mode}.csv"

        with open(out_file, "w", newline="") as f:
            writer = csv.writer(f)

            header = ["method", "lang", "tagger", "mode", "avg_score"] + all_words
            writer.writerow(header)

            for r in rows:
                row = [
                    r["method"],
                    r["lang"],
                    r["tagger"],
                    r["mode"],
                    round(r["avg_score"], 4)
                ]

                for w in all_words:
                    row.append(r["words"].get(w, ""))

                writer.writerow(row)

        print(f"Written: {out_file}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("root_dir", help="Path to root directory")
    args = parser.parse_args()

    aggregated = aggregate(args.root_dir)
    write_csvs(args.root_dir, aggregated)