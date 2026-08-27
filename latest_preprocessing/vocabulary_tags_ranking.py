import json
from collections import Counter
import sys
import matplotlib.pyplot as plt
from tqdm import tqdm

def analyze_tags(file_path, out_image, mode="tag2text+blip2+coco", gt="asr"):
    n = 150
    # Load JSON data from the file
    with open(file_path, 'r') as file:
        rows = file.readlines()

    # Gather all tags and prepare to analyze ASR text
    all_tags = []
    all_asr = []
    asr_word_count = Counter()
    
    for row in rows:
        entry = json.loads(row.strip())

        if mode == "tag2text+blip2":
            tags = entry["tag2text+blip2"]
        elif mode == "blip2+coco":
            tags = ["blip2+coco"]
        elif mode == "tag2text+coco":
            tags = entry["tag2text+coco"]
        elif mode == "tag2text+blip2+coco":
            tags = entry["tag2text+blip2+coco"]
        elif mode == "tag2text":
            tags = entry["tag2text_caption_lemma"]
        elif mode == "blip2":
            tags = entry["blip2-opt-2.7b_topk_caption_lemma"]
        elif mode == "coco":
            tags = entry["git-large-coco_topk_caption_lemma"]
        
        all_tags.extend(tags)

        # Count the appearances of each word in the updated ASR text
        if gt=="asr":
            asr_words = entry["romanized_text_lemma"]
        # Count the appearances of each word in the updated Translation text
        else:
            asr_words = entry["translation_lemma"]
        
        if not type(asr_words)==list:
            all_asr.extend(asr_words.split())
        else:
            all_asr.extend(asr_words)
            
        asr_word_count.update(asr_words)


    # Count the frequency of each tag
    tag_counts = Counter(all_tags)
    asr_counts = Counter(all_asr)

    # Get the top n most common tags
    top_n_tags = tag_counts.most_common(n)
    top_n_asr = asr_counts.most_common(n)

    # Count the number of unique tags
    unique_tags_count = len(tag_counts)
    unique_asr_count = len(asr_counts)

    vocab_count_tags=0
    # Print results
    print(f"Top {n} most common words in {mode}:")
    for tag, count in top_n_tags:
        vocab_count_tags += count
        print(f"{tag}: {count} occurrences")
    print(f"Total number of unique words in {mode}: {unique_tags_count}\n")

    vocab_count_asr=0
    print(f"Top {n} most common words in {gt}:")
    for tag, count in top_n_asr:
        vocab_count_asr += count
        print(f"{tag}: {count} occurrences")
    print(f"Total number of unique words in {gt}: {unique_asr_count}\n")
    
    
    # Create bar chart for the top n tags
    tags, counts = zip(*top_n_tags)  # Unpack tags and their counts
    plt.figure(figsize=(10, 6))
    plt.bar(tags, counts, color='skyblue')
    plt.xlabel('Words')
    plt.ylabel('Appearances')
    plt.title(f'Top {n} Most Common {mode} Words')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{out_image}_{mode}_{n}.png")

    # Analyze ASR appearances for the top n tags
    top_tags_asr_appearances = [(tag, count, asr_word_count[tag]) for tag, count in top_n_tags]

    # Print ASR appearances for the top n tags
    print(f"\nTop {n} {mode} with their appearances in {gt} text:")
    for tag, tag_count, asr_count in top_tags_asr_appearances:
        print(f"{tag}: {tag_count} in tags, {asr_count} in {gt} text")


    top_n_tags_list = [i[0] for i in top_n_tags]
    print(f"Top {n} {mode} list is: {top_n_tags_list}")
    
    
    # Create comparison bar chart for tags vs ASR appearances
    tags, tag_counts, asr_counts = zip(*top_tags_asr_appearances)
    x = range(len(tags))  # X-axis positions
    plt.figure(figsize=(12, 6))
    plt.bar(x, tag_counts, width=0.4, label='Caption appearances', color='blue', align='center')
    plt.bar([p + 0.4 for p in x], asr_counts, width=0.4, label=f'{gt} appearances', color='orange', align='center')
    plt.xlabel(f'Words')
    plt.ylabel('Appearances')
    plt.title(f'Top {n} Words: Appearances in {mode} vs {gt} text')
    plt.xticks([p + 0.2 for p in x], tags, rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{out_image}_{mode}_vs_{gt}_comparison_{n}.png')

# Example usage
input_json = sys.argv[1]
out_image = sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "tag2text+blip2+coco"
analyze_tags(input_json, out_image, mode)
