import json
from collections import defaultdict

def is_nonempty(value):
    """Check if a value is non-empty."""
    if value is None:
        return False
    if isinstance(value, str) and value.strip() == "":
        return False
    if isinstance(value, (list, dict)) and len(value) == 0:
        return False
    return True

def count_nonempty_fields(filepath):
    counts = defaultdict(int)
    total_lines = 0

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total_lines += 1
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                print(f"⚠️ Skipping invalid JSON line {total_lines}")
                continue

            for key, value in data.items():
                if is_nonempty(value):
                    counts[key] += 1

    print(f"\nTotal lines: {total_lines}\n")
    print("Non-empty counts per key:\n")
    for key in sorted(counts.keys()):
        print(f"{key:35s} {counts[key]:5d}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python count_nonempty_keys.py <file.jsonl>")
        sys.exit(1)

    count_nonempty_fields(sys.argv[1])

