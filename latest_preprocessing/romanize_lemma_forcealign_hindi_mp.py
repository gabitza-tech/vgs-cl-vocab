import json
import sys
from utils.utils import romanize
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import os

file1 = sys.argv[1]
file2 = sys.argv[2]
out_file = sys.argv[3]

# Load the first file (JSON)
with open(file1, "r", encoding="utf-8") as f1:
    file1_data = json.load(f1)

# Load the second file (line-delimited JSON)
file2_data = []
with open(file2, "r", encoding="utf-8") as f2:
    for line in f2:
        file2_data.append(json.loads(line.strip()))

# Build a mapping from audio_filepath or image_filepath to text_lemma
file1_map = {}
for entry in file1_data["data"]:
    audio_path = os.path.join(file1_data["audio_base_path"],entry["wav"])  # adjust path
    image_path = os.path.join(file1_data["image_base_path"],entry["image"])
    file1_map[(audio_path, image_path)] = entry["text_lemma"]

# Prepare data for multiprocessing
tasks = []
for entry in file2_data:
    key = (entry["audio_filepath"], entry["image_filepath"])
    if key in file1_map:
        lemma_text = file1_map[key]
        tasks.append((entry, lemma_text))
    else:
        tasks.append((entry, None))  # entries with no match

def process_entry(task):
    entry, lemma_text = task
    if lemma_text:
        entry["text_lemmatized"] = lemma_text
        entry["romanized_text_lemmatized"] = romanize(lemma_text)

        # Create forced_alignments_lemma
        if "forced_alignments" in entry:
            forced_alignments = entry["forced_alignments"]
            words_from_lemma = entry["romanized_text_lemmatized"].split()
            # Ensure same length
            if len(words_from_lemma) != len(forced_alignments):
                words_from_lemma = words_from_lemma[:len(forced_alignments)]
                while len(words_from_lemma) < len(forced_alignments):
                    words_from_lemma.append("")
            forced_alignments_lemma = [
                [words_from_lemma[i], start, end, score]
                for i, (word, start, end, score) in enumerate(forced_alignments)
            ]
            entry["forced_alignments_lemma"] = forced_alignments_lemma
    return entry

# Run multiprocessing
num_workers = cpu_count()
with Pool(num_workers) as pool:
    results = list(tqdm(pool.imap(process_entry, tasks), total=len(tasks)))

# Write the updated file
with open(out_file, "w", encoding="utf-8") as out_f:
    for entry in results:
        json.dump(entry, out_f, ensure_ascii=False)
        out_f.write("\n")

print(f"{out_file} created successfully!")
