import os
import glob
import pandas as pd
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

def concatenate_files(folder_path):
    files = glob.glob(os.path.join(folder_path, "results_*.txt"))
    dataframes = []
    
    for file in files:
        word = os.path.basename(file).split("_")[1].split(".")[0]
        df = pd.read_csv(file)
        header_df = pd.DataFrame([[word, '-', '-', '-', '-']], columns=df.columns)
        df = pd.concat([header_df, df], ignore_index=True)
        dataframes.append(df)
    
    result_df = pd.concat(dataframes, axis=1)
    result_df.to_csv("concatenated_results.txt", index=False)
    print("Concatenation completed. File saved as 'concatenated_results.txt'")

# Set the folder path where the files are located
#folder_path = "out_dir_sorted_seg_tags_captions"
#concatenate_files(folder_path)

def extract_p10_values(directory, words, th_histo=0, th_iou=0.5, filter_method='local', bin_size=0.02, th_dusted=4, precision=10):
    results = {}
    
    for word in sorted(words):
        file_path = os.path.join(directory, f"results_{word}.txt")
        if not os.path.exists(file_path):
            print(f"Warning: {file_path} not found!")
            continue
        
        df = pd.read_csv(file_path)
        
        # Filter for required th_histo and th_iou
        filtered_df = df[(df['th_histo'] == th_histo)
                         & (df['th_iou'] == th_iou) 
                         #& (df['filter_method'] == filter_method) 
                         #& (df['bin_size'] == bin_size) 
                         #& (df['th_simple_align'] == th_dusted)
                         #& (df['th_dusted'] == th_dusted)
                         ]
        if not filtered_df.empty:
            results[word] = filtered_df.iloc[0][f'P\@{precision}']
        else:
            results[word] = None  # If no matching row is found
    
    return results

def main_1_result_tables():
    
    save_dir = 'asru_results_kayode'
    #method = 'dusted'
    #method = 'simple_align'
    method = 'kayode'
    """"""
    directories = {
        #'asr': f'{save_dir}/out_dir_{method}_asr',
        #'tag2text_captions': f'{save_dir}/out_dir_{method}_tag2text_captions',
        #'blip2_captions': f'{save_dir}/out_dir_{method}_blip2_captions',
        #'coco_captions': f'{save_dir}/out_dir_{method}_coco_captions',
        #'tag2text+blip2': f'{save_dir}/out_dir_{method}_tag2text+blip2',
        #'tag2text+coco': f'{save_dir}/out_dir_{method}_tag2text+coco',
        #'blip2+coco': f'{save_dir}/out_dir_{method}_blip2+coco',
        'tag2text+blip2+coco': f'{save_dir}/out_dir_{method}_tag2text+blip2+coco_kws',
    }
    
    
    words = []
    for file in sorted(os.listdir(directories['tag2text+blip2+coco'])):
        if 'results' in file:
            words.append(file.split('.')[0].split('_')[1])
    
    threshold_factor_histograms = [0.0]#[0.3, 0.4, 0.5]
    threshold_ious = [-1] #-1 for KWS
    bin_sizes = [0.02]
    filter_methods = ['local']
    thresholds_dusted = [4]#[0.6,0.7,0.8] # OR THRESHOLD_SIMPLE_ALIGN 
        
    for th_iou in threshold_ious:
        for bin_size in bin_sizes:
            for filter_method in filter_methods:
                for th_dusted in thresholds_dusted:
                    for th_histo in threshold_factor_histograms:
                        # Collect P@10 values from each directory
                        data = {}
                        averages = {}

                        for key, directory in directories.items():
                            data[key] = extract_p10_values(directory, 
                                                        words,
                                                        th_histo=th_histo,
                                                        th_iou=th_iou,
                                                        filter_method=filter_method,
                                                        bin_size=bin_size,
                                                        th_dusted=th_dusted)
                            
                            values = data[key]
                            valid_values = [v for v in values.values() if v is not None]
                            averages[key] = sum(valid_values) / len(valid_values) if valid_values else None


                        # Create table
                        table = [['_', 'AVG',*words]]
                        
                        for key, values in data.items():
                            table.append([key, averages[key]] + [values[word] for word in words])
                        # Print table
                        print(f"th_histo={th_histo}, th_iou={th_iou}, filter_method={filter_method}, bin_size={bin_size}, th_dusted={th_dusted}")
                        for row in table:
                            print(','.join(map(str, row)))
                        print("\n\n")
            
def main_2_count_words(rows,mode="tag2text+blip2+coco"):
    
    
    
        
    '''
    words = sorted(list(set([
                    "people", "man", "stand", "room", "table", "sit", "building", "white", "woman", "water",
                    "tree", "field", "chair", "black", "mountain", "bridge", "group", "red", "large", "kitchen",
                    "bed", "park", "snow", "road", "boat", "garden", "walk", "train", "car", "house",
                    "desk", "street", "store", "golf", "beach", "night", "wooden",
                    "green", "tower", "river", "blue", "rock", "wall", "old", "sign", "flower", "track",
                    "body", "horse", "forest", "food", "bus", "course", "church", "sky", "city", "yellow",
                    "child", "fountain", "small", "window", "ride", "truck", "restaurant", "plant", "wind",
                    "bamboo", "baseball", "bowling", "machine", "station", "play", "construction", "castle",
                    "gas", "grass", "person", "hold", "book", "classroom", "dirt", "boy", "ring", "girl",
                    "bathroom", "bedroom", "fire", "cockpit", "bench", "dog", "tall", "alley",
                    "hallway", "seat", "ski","pool","fish","young","windmill","closet"
                ])))
    '''
    
    
    """ DEV """
    words = sorted(list(set(['people', 'man', 'stand', 'room', 'table', 'building', 
    'sit', 'woman', 'white', 'tree', 'field', 'water', 'chair', 'mountain', 'black', 
    'bridge', 'large', 'train', 'kitchen', 'park', 'group', 'red', 'walk', 'bed', 'car', 
    'snow', 'track', 'garden', 'house', 'boat', 'wooden', 'baseball', 'pool', 'street', 
    'road', 'church', 'desk', 'flower', 'horse', 'sign', 'blue', 'golf', 'body', 'store', 
    'wall', 'tower', 'station', 'beach', 'city', 'river', 'forest', 'sky', 'door', 'bus', 
    'fountain', 'hold', 'green', 'plant', 'rock', 'person', 'run', 'play', 'window', 'small', 
    'construction', 'food', 'restaurant', 'truck', 'brick', 'yellow', 'desert', 'ride', 'ski', 
    'child', 'ice', 'castle', 'boy', 'ring', 'wind', 'fish', 'statue', 'young', 'girl', 'sink', 
    'bamboo', 'bathroom', 'dock', 'stage', 'ocean', 'pond', 'hill', 'book', 'cockpit', 'dog', 
    'floor', 'tall', 'tent', 'cabinet', 'classroom', 'hallway'])))

    """TEST"""
    '''
    
    words = sorted(list(set(['people', 'man', 'building', 'room', 'stand', 'table', 'sit', 
                             'white', 'field', 'woman', 'water', 'tree', 'black', 'chair', 
                             'mountain', 'large', 'kitchen', 'bridge', 'train', 'red', 'park', 
                             'snow', 'group', 'bed', 'walk', 'road', 'street', 'garden', 'house', 
                             'car', 'track', 'wooden', 'blue', 'boat', 'city', 'church', 'desk', 
                             'wall', 'baseball', 'flower', 'tower', 'store', 'pool', 'golf', 'river', 
                             'station', 'horse', 'sign', 'play', 'beach', 'food', 'green', 'plant', 
                             'sky', 'window', 'rock', 'body', 'ride', 'tall', 'fountain', 'desert', 
                             'truck', 'person', 'young', 'restaurant', 'boy', 'bus', 'yellow', 'hold', 
                             'castle', 'door', 'fish', 'ice', 'ring', 'book', 'small', 'brick', 'child', 
                             'forest', 'bathroom', 'ocean', 'hallway', 'tent', 'girl', 'statue', 'wind', 
                             'clock', 'cockpit', 'windmill', 'construction', 'hill', 'shoe', 'alley', 
                             'cabinet', 'dining', 'fence', 'sink', 'closet', 'coral', 'dog'])))
    '''
    
    count_word = {}
    for word in words:
        count_word[word] = []
    for word in words:
        count_asr = 0 
        count_captions = 0
        for row in rows:
            data = json.loads(row.strip())
            if "lemma" in mode or "+" in mode:
                if word in data[mode] and word not in data['text_lemma']:
                    count_captions +=1
            if word in data['text_lemma']:
                count_asr += 1
        
        count_word[word].append(count_asr)
        count_word[word].append(count_captions)

    text = "_"
    for word in words:
        text += f",{word}"
    print(text)

    text= "asr_texts"
    for word in words:
        count = count_word[word][0]
        text += f",{count}"
    print(text)

    text= f"{mode}"
    for word in words:
        count = count_word[word][1]
        text += f",{count}"

    print(text)
        
        
main_1_result_tables()

"""
input_json = sys.argv[1]
with open(input_json,'r') as f:
    rows = f.readlines()
modes = ['tag2text_caption_lemma','blip2-opt-2.7b_topk_caption_lemma','git-large-coco_topk_caption_lemma','tag2text+blip2','tag2text+coco','blip2+coco','tag2text+blip2+coco']
for mode in modes:
    main_2_count_words(rows,mode)
"""