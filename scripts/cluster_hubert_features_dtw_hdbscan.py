import os
import sys
import torch
import numpy as np
from tqdm import tqdm
import hdbscan
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
from pytorch_metric_learning.distances import SNRDistance
from collections import Counter, defaultdict
import unicodedata
import string

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

# -----------------------------------
# Fast Soft-DTW Approximation using GPU
# -----------------------------------
def compute_softdtw_matrix(sequences, gamma=0.1):
    from pytorch_metric_learning.distances import LpDistance
    from torch.nn.functional import pairwise_distance

    N = len(sequences)
    matrix = np.zeros((N, N))

    print("Computing soft-DTW distance matrix on GPU...")

    for i in tqdm(range(N)):
        x = sequences[i].to(device)  # [n_i, 768]
        for j in range(i + 1, N):
            y = sequences[j].to(device)  # [n_j, 768]

            # Interpolate to same length (simple but fast)
            max_len = max(x.shape[0], y.shape[0])
            x_padded = torch.nn.functional.interpolate(x.unsqueeze(0).transpose(1, 2), size=max_len, mode='linear', align_corners=True).squeeze(0).transpose(0, 1)
            y_padded = torch.nn.functional.interpolate(y.unsqueeze(0).transpose(1, 2), size=max_len, mode='linear', align_corners=True).squeeze(0).transpose(0, 1)

            dist = torch.nn.functional.mse_loss(x_padded, y_padded).item()
            matrix[i, j] = matrix[j, i] = dist

    return matrix

# -----------------------------------
# t-SNE Plot
# -----------------------------------
def plot_tsne(embeds, labels, title, filename, annotate_labels=None):
    plt.figure(figsize=(10, 8))
    palette = sns.color_palette("hsv", len(set(labels)))
    sns.scatterplot(x=embeds[:, 0], y=embeds[:, 1], hue=labels, palette=palette, legend='full', s=30)

    if annotate_labels is not None:
        for i, label in enumerate(annotate_labels):
            plt.text(embeds[i, 0], embeds[i, 1], str(label), fontsize=6, alpha=0.7)

    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

# -----------------------------------
# Main
# -----------------------------------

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
            segments.append(torch.tensor(seg['feats'], dtype=torch.float32))  # shape: [n_i, 768]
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

def main(input_dir, max_files=100):
    print("Loading segments...")
    segments, word_labels, filenames, intervals, asr_labels, multi_labels, text_lemma = load_segments(input_dir, max_files=max_files)
    print(f"Loaded {len(segments)} segments")
    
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

    print("Computing distance matrix (SoftDTW Approx)...")

    # SAVE
    dist_matrix = compute_softdtw_matrix(segments)
    torch.save(dist_matrix, 'dist_matrix_100_samples_caps.pt')

    # LOAD
    #dist_matrix = torch.load('dist_matrix_100_samples_caps.pt')


    print("Clustering with HDBSCAN...")
    clusterer = hdbscan.HDBSCAN(
        metric="euclidean",
        min_cluster_size=3,
        cluster_selection_method='eom'
    )
    pred_labels = clusterer.fit_predict(dist_matrix)
    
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
    for label in zip(pred_labels_mapped,asr_labels, word_labels):
        label = list(label)
        if label[1] == 'statute':
            label[1] = 'statue'
        if label[1] == 'allie':
            label[1] = 'alley'
        if label[1] == 'feel':
            label[1] = 'field'
        
        if label[0] == 'Noise':
            continue
        
        combined_labels_pred.append(str(label[:1]))
        if label[0] in label[1]:
            count_correct_mapped+=1
        #else:
        #    print(f"Pred:{label[0]}; ASR:{label[1]}; Word label:{label[2]}")
            
    acc_mapped = count_correct_mapped/len(combined_labels_pred)
    
    print(acc_init)
    print(acc_mapped)

    print("Plotting...")
    #tsne = TSNE(n_components=2, metric="precomputed", perplexity=30, max_iter=1000, random_state=42, init="random")
    #tsne_embeds = tsne.fit_transform(dist_matrix)
    #plot_tsne(tsne_embeds, pred_labels_mapped, "SoftDTW + HDBSCAN Clusters", "softdtw_hdbscan_clusters.png", annotate_labels=pred_labels_mapped)
    #plot_tsne(tsne_embeds, asr_labels, "True Word Labels", "softdtw_true_labels.png", annotate_labels=asr_labels)

    print("Done.")

# -----------------------------------
# Entry point
# -----------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python cluster_softdtw_gpu.py <input_dir>")
        sys.exit(1)

    input_dir = sys.argv[1]
    main(input_dir)