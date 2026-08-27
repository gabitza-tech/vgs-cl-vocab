import torch
import torch.nn as nn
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
import torchaudio
from scipy.io.wavfile import write

def write_seg_disk(audio_name, interval, word, out_dir):
    start = interval[0]
    end = interval[1]
    print(interval)
    audio1,_ = torchaudio.load(audio_name)
    out_wav = audio1[..., round(start*16000):round(end*16000)].squeeze().cpu().numpy()
    sample_rate = 16000
            
    full_audio_name = os.path.splitext(word + "_" + os.path.basename(audio_name))[0]+"-"+str(round(start,2))+"-"+str(round(end,2))+".wav"
    # Save to disk as a .wav file
    write(os.path.join(out_dir,full_audio_name), sample_rate, out_wav)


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

# ------------------------------
# Transformer Encoder Wrapper
# ------------------------------
class TransformerEncoder(nn.Module):
    def __init__(self, input_dim=768, num_layers=2, nhead=8, dim_feedforward=1024):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x, mask=None):
        return self.encoder(x, src_key_padding_mask=mask)

# ------------------------------
# Padding + Mask Helper
# ------------------------------
def pad_segments(segments, pad_value=0.0):
    lengths = [seg.shape[0] for seg in segments]
    max_len = max(lengths)
    batch_size = len(segments)
    dim = segments[0].shape[1]

    padded = torch.full((batch_size, max_len, dim), pad_value)
    mask = torch.ones(batch_size, max_len, dtype=torch.bool)  # True = pad

    for i, seg in enumerate(segments):
        l = seg.shape[0]
        padded[i, :l] = torch.tensor(seg)
        mask[i, :l] = False  # False = valid

    return padded, mask

# ------------------------------
# t-SNE Plotting
# ------------------------------
def plot_tsne(tsne_embeds, labels, title, filename='tsne.png', annotate_labels=None):
    plt.figure(figsize=(10, 8))
    palette = sns.color_palette("hsv", len(set(labels)))
    sns.scatterplot(x=tsne_embeds[:, 0], y=tsne_embeds[:, 1], hue=labels, palette=palette, legend='full', s=25)

    if annotate_labels is not None:
        for i, label in enumerate(annotate_labels):
            plt.text(tsne_embeds[i, 0], tsne_embeds[i, 1], str(label), fontsize=6, alpha=0.7)

    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

# ------------------------------
# Load Segments
# ------------------------------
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
            segments.append(seg['feats'])  # shape: [n_i, 768]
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

# ------------------------------
# Main Pipeline
# ------------------------------
def main(input_dir, n_clusters=300, max_files=100):
    print("Loading segments...")
    segments, word_labels, filenames, intervals, asr_labels, multi_labels, text_lemma = load_segments(input_dir, max_files=max_files)
    print(f"Loaded {len(segments)} segments")
    
    print(word_labels)
    print(multi_labels)
    print(text_lemma)
    
    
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
    
    print("Padding and masking...")
    padded, mask = pad_segments(segments)  # padded: [B, T, 768], mask: [B, T]

    print("Encoding with Transformer...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    encoder = TransformerEncoder(input_dim=768).to(device)
    padded = padded.to(device)
    mask = mask.to(device)

    with torch.no_grad():
        encoded = encoder(padded, mask)  # [B, T, 768]

    print("Pooling embeddings...")
    mask_float = (~mask).unsqueeze(-1).float()
    pooled = (encoded * mask_float).sum(dim=1) / mask_float.sum(dim=1)  # mean pooling

    features = pooled.cpu().numpy()

    print("Normalizing...")
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    print("Clustering with KMeans...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(features_scaled)
    print("Silhouette score:", silhouette_score(features_scaled, cluster_labels))

    print("Running t-SNE...")
    pca = PCA(n_components=100)
    pca_feats = pca.fit_transform(features_scaled)
    pca_feats = features_scaled.copy()
    tsne = TSNE(n_components=2, perplexity=30, learning_rate=1000, n_iter=1000, random_state=42)
    tsne_embeds = tsne.fit_transform(pca_feats)


    # CAPTIONS
    cluster_to_word = map_pred_to_word_label(cluster_labels, multi_labels, filenames, asr_labels)
    # ASR
    #cluster_to_word = map_pred_to_word_label(cluster_labels, text_lemma, filenames, asr_labels)

    #for cluster_id, major_word in cluster_to_word.items():
    #   print(f"Cluster {cluster_id}: Most frequent word label is '{major_word}'")

    pred_labels_mapped = []
    for pred in cluster_labels:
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
            
        combined_labels_pred.append(str(label[:1]))
        if label[0] in label[1]:
            count_correct_mapped+=1
        #else:
        #    print(f"Pred:{label[0]}; ASR:{label[1]}; Word label:{label[2]}")
            
    acc_mapped = count_correct_mapped/len(combined_labels_pred)
    
    print(acc_init)
    print(acc_mapped)

    print("Plotting...")
    plot_tsne(tsne_embeds, pred_labels_mapped, "t-SNE Clusters", "tsne_clusters.png", annotate_labels=combined_labels_pred)
    plot_tsne(tsne_embeds, asr_labels, "t-SNE Word Labels", "tsne_words.png", annotate_labels=combined_labels)

    print("Done.")

# ------------------------------
# Entry
# ------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python cluster_transformer.py <input_dir>")
        sys.exit(1)

    input_dir = sys.argv[1]
    main(input_dir)
