import json
import sys
from collections import Counter

def main():
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} file1.json file2.json")
        sys.exit(1)

    file1, file2 = sys.argv[1], sys.argv[2]

    # Load JSON files
    with open(file1, "r") as f1:
        data1 = json.load(f1)["data"]

    with open(file2, "r") as f2:
        data2 = json.load(f2)["data"]

    # Count occurrences of "image" values
    counts1 = Counter(item["image"] for item in data1 if "image" in item)
    counts2 = Counter(item["image"] for item in data2 if "image" in item)

    # Find total number of commons
    total_commons = sum(min(counts1[img], counts2[img]) for img in counts1 if img in counts2)

    print(f"Total number of common 'image' occurrences: {total_commons}")

if __name__ == "__main__":
    main()

