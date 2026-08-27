import json
import random
import sys
import os

input_file = sys.argv[1]
dev_file = os.path.splitext(input_file)[0]+"_dev.json"
test_file = os.path.splitext(input_file)[0]+"_test.json"

with open(input_file, "r") as f:
    # Keep only entries with non-empty "text" field
    valid_lines = [json.loads(line) for line in f if json.loads(line).get("text", "").strip() != ""]

# Shuffle the list for randomness
random.shuffle(valid_lines)

# Split into dev, test, and remaining as train
dev_lines = valid_lines[:10000]
test_lines = valid_lines[10000:20000]

# Helper to write lines to file
def write_jsonl(filename, data):
    with open(filename, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")

write_jsonl(dev_file, dev_lines)
write_jsonl(test_file, test_lines)

print(f"Wrote {len(dev_lines)} lines to {dev_file}")
print(f"Wrote {len(test_lines)} lines to {test_file}")
