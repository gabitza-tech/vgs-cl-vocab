import json
import sys
from collections import Counter

def main():
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} file1.json file2.json")
        sys.exit(1)

    file1, file2 = sys.argv[1], sys.argv[2]

    data1 = []
    # Load JSON files
    with open(file1, "r") as f1:
        for line in f1.readlines():
            data = json.loads(line.strip())
            data1.append(data)
    
    data2 = []
    with open(file2, "r") as f2:
        for line in f2.readlines():
            data = json.loads(line.strip())
            data2.append(data)
            
    # Count occurrences of "image" values
    counts1 = Counter(item["image_filepath"] for item in data1 if "image_filepath" in item)
    counts2 = Counter(item["image_filepath"] for item in data2 if "image_filepath" in item)

    # Find total number of commons
    total_commons = sum(min(counts1[img], counts2[img]) for img in counts1 if img in counts2)

    print(f"Total number of common 'image' occurrences: {total_commons}")

if __name__ == "__main__":
    main()

