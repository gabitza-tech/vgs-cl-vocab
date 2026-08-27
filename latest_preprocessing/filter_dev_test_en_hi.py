import json
import random
from pathlib import Path
import sys

FILE1 = sys.argv[1]
FILE2 = sys.argv[2]
DEV_SIZE = 10000
TEST_SIZE = 10000
SEED = 42  # for reproducibility; remove if you want fully random

random.seed(SEED)

def load_jsonl(path):
    rows = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            key = obj.get("image_filepath")
            if key is not None and key not in rows:
                rows[key] = obj  # keep ONE row per image
    return rows

# Load and de-duplicate by image_filepath
data1 = load_jsonl(FILE1)
data2 = load_jsonl(FILE2)

# Common image_filepaths
common_keys = list(set(data1.keys()) & set(data2.keys()))
print(len(common_keys))
required = DEV_SIZE + TEST_SIZE
if len(common_keys) < required:
    raise ValueError(
        f"Need {required} common image_filepaths, found {len(common_keys)}"
    )

# Sample image_filepaths
selected = random.sample(common_keys, required)
dev_keys = set(selected[:DEV_SIZE])
test_keys = set(selected[DEV_SIZE:])

print(len(list(test_keys)))

assert dev_keys.isdisjoint(test_keys)

# Collect rows (EXACTLY one row per key)
file1_dev = [data1[k] for k in dev_keys]
file1_test = [data1[k] for k in test_keys]
file2_dev = [data2[k] for k in dev_keys]
file2_test = [data2[k] for k in test_keys]

print(len(file1_dev))
print(len(file2_dev))
print(len(file1_test))
print(len(file2_test))

def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

p1 = Path(FILE1).with_suffix("")
p2 = Path(FILE2).with_suffix("")

write_jsonl(f"{p1}_dev.json", file1_dev)
write_jsonl(f"{p1}_test.json", file1_test)
write_jsonl(f"{p2}_dev.json", file2_dev)
write_jsonl(f"{p2}_test.json", file2_test)

print("DONE")
print("Counts:")
print(len(file1_dev), len(file1_test), len(file2_dev), len(file2_test))
