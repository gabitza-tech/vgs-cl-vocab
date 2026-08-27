import torch
import os
import sys
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
import unicodedata
import string
from collections import Counter, defaultdict

# ============================
# Step 1: Plotting Function
# ============================
def plot_tsne(tsne_embeds, labels, title, filename='cluster.png', annotate_labels=None):
    plt.figure(figsize=(10, 8))
    unique_labels = sorted(set(labels))
    palette = sns.color_palette("hsv", len(unique_labels))
    
    # Scatter
    sns.scatterplot(
        x=tsne_embeds[:, 0],
        y=tsne_embeds[:, 1],
        hue=labels,
        palette=palette,
        legend='full',
        s=25,
        alpha=0.8
    )

    # Optional annotation near each point
    if annotate_labels is not None:
        for i, label in enumerate(annotate_labels):
            plt.text(
                tsne_embeds[i, 0],
                tsne_embeds[i, 1],
                str(label),
                fontsize=6,
                alpha=0.8
            )

    plt.title(title)
    plt.xlabel("t-SNE Dim 1")
    plt.ylabel("t-SNE Dim 2")
    plt.legend(loc='best', bbox_to_anchor=(1.05, 1), borderaxespad=0., fontsize=8)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

def filter_text(text):
    text = text.lower()

    # 2. Normalize and remove accents
    text_normalized = unicodedata.normalize('NFKD', text)
    text_ascii = ''.join(c for c in text_normalized if not unicodedata.combining(c))

    # 3. Remove punctuation
    text_no_punct = ''.join(ch for ch in text_ascii if ch not in string.punctuation)

    # 4. Remove stop words
    stop_words = {
        'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd",
        'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers',
        'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
        'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
        'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
        'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
        'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
        'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
        'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
        'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't",
        'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn',
        "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't",
        'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't",
        'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't", "like"
    }

    # Split into words, filter stop words
    filtered_words = [word for word in text_no_punct.split() if word not in stop_words]

    # Join back to string
    result = ' '.join(filtered_words)

    return result

# ============================
# Step 2: Load and Aggregate Data
# ============================
def load_segments(input_dir, max_files=None):
    segments = []
    word_labels = []
    filenames = []
    asr = []
    intervals = []
    multi_labels = []
    text_lemma = []

    files = os.listdir(input_dir)
    #files = ['mountain_top_n_segments.pkl','snow_top_n_segments.pkl','tree_top_n_segments.pkl','sky_top_n_segments.pkl','blue_top_n_segments.pkl']
    if max_files:
        files = files[:max_files]

    for file in tqdm(files):
        word = file.split('_')[0]
        input_path = os.path.join(input_dir, file)
        data = torch.load(input_path)

        for seg in data[word]:
            segments.append(np.mean(seg['feats'], axis=0))  # shape: [n_i, 768]
            word_labels.append(word)
            filenames.append(seg['name'])
            text = filter_text(seg['asr'])
            intervals.append(seg['segment'])
            multi_labels.append(seg['labels'])
            asr.append(text)
            text_lemma.append(seg['text_lemma'])

    return segments, word_labels, filenames, intervals, asr, multi_labels, text_lemma

def map_pred_to_word_label(pred_labels, labels, filenames, asr_labels):
    cluster_to_words = defaultdict(list)
    for p_label, label, filename,asr in zip(pred_labels, labels,filenames,asr_labels):
        cluster_to_words[p_label].append((label,filename,asr))

    cluster_major_word = {}
    for cluster, pairs in cluster_to_words.items():
        words = []
        filenames = []
        asrs = []
        for word, file, asr in pairs:
            words.extend(word)
            filenames.append(file)
            asrs.append(asr)
        if cluster == -1:
            # Optional: skip noise cluster or assign a special label
            cluster_major_word[cluster] = "Noise"
            continue
        most_common_word = Counter(words).most_common(1)[0][0]
        print(f"Cluter id:{cluster} with {len(filenames)} samples.")
        print(Counter(words))
        print(most_common_word)
        print(asrs)
        print('---')
        cluster_major_word[cluster] = most_common_word
        
    return cluster_major_word

# ============================
# Step 3: Main Clustering Pipeline
# ============================
def main(input_dir, n_clusters=60, max_files=20):
    print("Loading segments...")
    segments, word_labels, filenames, intervals, asr_labels, multi_labels, text_lemma = load_segments(input_dir, max_files=max_files)
    print(f"Loaded {len(segments)} segments")

    segments = np.array(segments)
    
    #print(word_labels)
    #print(multi_labels)
    #print(text_lemma)
    
    """
    filtered_segments, filtered_word_labels, filtered_filenames, filtered_intervals, filtered_asr_labels, filtered_multi_labels,filtered_text_lemma = [], [],[],[],[],[],[]
    for i,asr in enumerate(asr_labels):
        word = word_labels[i]
        if asr != '':
            filtered_segments.append(segments[i])
            filtered_word_labels.append(word_labels[i])
            filtered_filenames.append(filenames[i])
            filtered_intervals.append(intervals[i])
            filtered_asr_labels.append(asr_labels[i])
            filtered_multi_labels.append(multi_labels[i])
            filtered_text_lemma.append(text_lemma[i])
            
    segments, word_labels, filenames, intervals, asr_labels, multi_labels, text_lemma = filtered_segments, filtered_word_labels, filtered_filenames, filtered_intervals, filtered_asr_labels, filtered_multi_labels, filtered_text_lemma
    
    if not os.path.exists('silence_dir'):
        os.mkdir('silence_dir')
    if not os.path.exists('speech_dir'):
        os.mkdir('speech_dir')
        
    count_silence = 0
    for i,asr in enumerate(asr_labels):
        word = word_labels[i]
        if asr == '':
            count_silence += 1
            write_seg_disk(filenames[i],intervals[i], word,'silence_dir')
    
    for i,asr in enumerate(asr_labels):
        word = word_labels[i]
        if asr != '':
            count_silence += 1
            write_seg_disk(filenames[i],intervals[i], word,'speech_dir')
    """

    # Normalize
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(segments)
    
    # PCA (optional, before t-SNE)
    print("Reducing with PCA...")
    pca = PCA(n_components=200)
    pca_features = pca.fit_transform(features_scaled)

    # KMeans Clustering
    print("Clustering with KMeans...")
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', n_init=10, random_state=42)
    pred_labels = kmeans.fit_predict(pca_features)

    # Evaluate
    score = silhouette_score(pca_features, pred_labels)
    print(f"Silhouette Score: {score:.4f}")
    print("Unique predicted labels:", set(pred_labels))

    # t-SNE
    print("Running t-SNE...")
    tsne = TSNE(n_components=2, perplexity=30, learning_rate=1000, n_iter=15000, random_state=42)
    tsne_embeds = tsne.fit_transform(pca_features)
    print("t-SNE shape:", tsne_embeds.shape)

    # CAPTIONS
    cluster_to_word = map_pred_to_word_label(pred_labels, multi_labels, filenames, asr_labels)
    # ASR
    #cluster_to_word = map_pred_to_word_label(pred_labels, text_lemma, filenames, asr_labels)

    #for cluster_id, major_word in cluster_to_word.items():
    #   print(f"Cluster {cluster_id}: Most frequent word label is '{major_word}'")

    pred_labels_mapped = []
    for pred in pred_labels:
        pred_labels_mapped.append(cluster_to_word[pred])
        
    combined_labels = []
    count_correct_init = 0
    for label in zip(word_labels,asr_labels):
        label = list(label)
        
        if label[1] == 'statute':
            label[1] = 'statue'
        if label[1] == 'allie':
            label[1] = 'alley'
        if label[1] == 'feel':
            label[1] = 'field'
            
        combined_labels.append(str(label))
        if label[0] in label[1]:
            count_correct_init+=1
    
    acc_init=count_correct_init/len(combined_labels)
    
    combined_labels_pred = []
    count_correct_mapped = 0
    for label in zip(pred_labels_mapped, asr_labels, word_labels):
        label = list(label)
        if label[1] == 'statute':
            label[1] = 'statue'
        if label[1] == 'allie':
            label[1] = 'alley'
        if label[1] == 'feel':
            label[1] = 'field'
        
        if label[0] == 'Noise':
            continue
        
        combined_labels_pred.append(str(label[:2]))
        if label[0] in label[1]:
            count_correct_mapped+=1
        #else:
        #    print(f"Pred:{label[0]}; ASR:{label[1]}; Word label:{label[2]}")
            
    acc_mapped = count_correct_mapped/len(combined_labels_pred)
    
    print(acc_init)
    print(acc_mapped)

    # Plot
    print("Plotting...")
    plot_tsne(tsne_embeds, pred_labels_mapped, "K-Means Clusters", "kmeans_clusters.png", annotate_labels=combined_labels_pred)
    plot_tsne(tsne_embeds, asr_labels, "True Word Labels", "kmeans_true_labels.png", annotate_labels=combined_labels)

    print("Done.")
    
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python cluster_words.py <input_dir>")
        sys.exit(1)

    input_dir = sys.argv[1]
    main(input_dir)
