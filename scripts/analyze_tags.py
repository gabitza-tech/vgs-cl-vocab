import json
from collections import Counter
import sys
import matplotlib.pyplot as plt

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download necessary resources (only needed once)
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

def preprocess(text):
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    # Tokenize and convert to lowercase
    words = word_tokenize(text.lower())

    # Remove punctuation, stopwords, and lemmatize words
    cleaned_words = [lemmatizer.lemmatize(lemmatizer.lemmatize(word,'n'),'v') for word in words if word.isalnum() and word not in stop_words]
    print(cleaned_words)
    #final_words = [lemmatizer.lemmatize(word,'v') for word in cleaned_words]
    #print(final_words)
    print('---')
    return set(cleaned_words)  # Convert to set for easier intersection


def analyze_tags(file_path, out_image, mode="tag2text+blip2+coco"):
    n = 100
    # Load JSON data from the file
    with open(file_path, 'r') as file:
        rows = file.readlines()

    # Gather all tags and prepare to analyze ASR text
    all_tags = []
    all_asr = []
    asr_word_count = Counter()
    
    for row in rows:
        entry = json.loads(row.strip())
        if mode == "tags":
            tags = entry["tags"].split(",")
        if mode == "coco+blip2":
            tags = ["coco+blip2"]
        if mode == "tag2text+blip2":
            tags = entry["tag2text+blip2"]
        if mode == "tag2text+coco":
            tags = entry["tag2text+coco"]
        elif mode == "tag2text+blip2+coco":
            tags = entry["tag2text+blip2+coco"]
        elif mode == "tag2text":
            tags = entry["tag2text_caption_lemma"]
        elif mode == "coco":
            tags = entry["git-large-coco_topk_caption_lemma"]
        elif mode == "blip2":
            tags = entry["blip2-opt-2.7b_topk_caption_lemma"]
        
        all_tags.extend(tags)

        # Count the appearances of each word in the updated ASR text
        asr_words = entry["text_lemma"]
        all_asr.extend(asr_words)
        #asr_words = entry["text"].split()
        #asr_words = entry["translation"].split()
        asr_word_count.update(asr_words)

    

    # Count the frequency of each tag
    tag_counts = Counter(all_tags)
    asr_counts = Counter(all_asr)

    # Get the top 30 most common tags
    top_n_tags = tag_counts.most_common(n)
    top_n_asr = asr_counts.most_common(n)



    # Count the number of unique tags
    unique_tags_count = len(tag_counts)
    unique_asr_count = len(asr_counts)

    print(unique_asr_count)
    exit(0)

    vocab_count_tags=0
    # Print results
    print(f"Top {n} most common words in {mode}:")
    for tag, count in top_n_tags:
        vocab_count_tags += count
        print(f"{tag}: {count} occurrences")
    #print(f"\nTotal number of unique words in {mode}: {unique_tags_count}")

    vocab_count_asr=0
    for tag, count in top_n_asr:
        vocab_count_asr += count
        print(f"{tag}: {count} occurrences")
    
    print(len(all_asr))
    print(vocab_count_asr)
    exit(0)

    # Create bar chart for the top 30 tags
    tags, counts = zip(*top_n_tags)  # Unpack tags and their counts
    plt.figure(figsize=(10, 6))
    plt.bar(tags, counts, color='skyblue')
    plt.xlabel('Words')
    plt.ylabel('Appearances')
    plt.title(f'Top {n} Most Common {mode} Words')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{out_image}_{mode}_{n}.png")

    # Analyze ASR appearances for the top 60 tags
    top_tags_asr_appearances = [(tag, count, asr_word_count[tag]) for tag, count in top_n_tags]

    # Print ASR appearances for the top 60 tags
    print(f"\nTop {n} {mode} with their appearances in ASR text:")
    for tag, tag_count, asr_count in top_tags_asr_appearances:
        print(f"{tag}: {tag_count} in tags, {asr_count} in ASR text")

    top_n_tags_list = [i[0] for i in top_n_tags]
    print(f"Top {n} {mode} list is: {top_n_tags_list}")
    # Create comparison bar chart for tags vs ASR appearances
    tags, tag_counts, asr_counts = zip(*top_tags_asr_appearances)
    x = range(len(tags))  # X-axis positions
    plt.figure(figsize=(12, 6))
    plt.bar(x, tag_counts, width=0.4, label='Caption appearances', color='blue', align='center')
    plt.bar([p + 0.4 for p in x], asr_counts, width=0.4, label='ASR appearances', color='orange', align='center')
    plt.xlabel(f'Words')
    plt.ylabel('Appearances')
    plt.title(f'Top {n} Words: Appearances in {mode} vs ASR text')
    plt.xticks([p + 0.2 for p in x], tags, rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{out_image}_{mode}_vs_asr_comparison_{n}.png')

# Example usage
analyze_tags(sys.argv[1], sys.argv[2])
