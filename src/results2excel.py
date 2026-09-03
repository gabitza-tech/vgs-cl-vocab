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


def extract_p10_values(directory, words, th_local=4, th_global=0, th_iou=0.5, min_dur_local=0, min_dur_global=0, onset=0, offset=0, bin_size=0.02, precision=10, method="cfa"):
    results = {}
    
    for word in sorted(words):
        #print(word)
        file_path = os.path.join(directory, f"results_{word}.txt")
        if not os.path.exists(file_path):
            print(f"Warning: {file_path} not found!")
            continue
        
        try:
            df = pd.read_csv(file_path)
        except:
            #print(word)
            results[word] = None
            continue

        try:
            if method=="cfa":
                filtered_df = df[(df['th_histo'] == th_global)
                            & (df['th_iou'] == th_iou) 
                            & (df['th_cfa'] == th_local)
                            ]

            else:
                filtered_df = df[(df['th_histo'] == th_global)
                            & (df['th_iou'] == th_iou) 
                            ]
        except:
            if method=="cfa":
                filtered_df = df[(df['th_global'] == th_global)
                            & (df['th_local'] == th_local)
                            & (df['min_dur_local'] == min_dur_local)
                            & (df['min_dur_global'] == min_dur_global)
                            & (df['onset'] == onset)
                            & (df['offset'] == offset)
                            & (df['th_iou'] == th_iou) 
                            ]

            else:
                filtered_df = df[(df['th_global'] == th_global)
                            & (df['min_dur_local'] == min_dur_local)
                            & (df['min_dur_global'] == min_dur_global)
                            & (df['onset'] == onset)
                            & (df['offset'] == offset)
                            & (df['th_iou'] == th_iou) 
                            ]
                
        if not filtered_df.empty:
            try:
                results[word] = filtered_df.iloc[0][f'P\@{precision}']
            except:
                results[word] = filtered_df.iloc[0][f'P@{precision}']
        else:
            results[word] = None  # If no matching row is found
    
    return results

def main_1_result_tables():
    
    
    """"""
    directories = {
        #"enlemma-hindi-test": "results_cfa_hindi_test-neg_mining/english_text_lemma_hubert_en_feats-hindi_test-max7s-pred",
        #"enlemma-hindi-test-nm": "results_cfa_hindi_test-neg_mining/english_text_lemma_hubert_en_feats-hindi_test-max7s-pred_nm",
        #"enlemma-hindi-test-nms": "results_cfa_hindi_test-neg_mining-semantic/english_text_lemma_hubert_en_feats-hindi_test-max7s-pred-nms",
        "tag2text_wav2vec2_l8-nm": "results_cfa_hindi_test-neg_mining/tag2text+blip2+coco_wav2vec2base_layer8_hindi_feats-hindi_test-max7s-pred-nm",
        "tag2text_wav2vec2_l6-nm": "results_cfa_hindi_test-neg_mining/tag2text+blip2+coco_wav2vec2base_layer6_hindi_feats-hindi_test-max7s-pred-nm",
        "tag2text_mhubert_l8-nm": "results_cfa_hindi_test-neg_mining/tag2text+blip2+coco_mhubert_layer8_feats-hindi_test-max7s-pred-nm",
        "tag2text_mhubert_l7-nm": "results_cfa_hindi_test-neg_mining/tag2text+blip2+coco_mhubert_layer7_feats-hindi_test-max7s-pred-nm",
        "tag2text_hubert_ch_large_last-nm": "results_cfa_hindi_test-neg_mining/tag2text+blip2+coco_hubert_large_zh_feats-hindi_test-max7s-pred-nm",
        "tag2text_wavlm_large_last-nm": "results_cfa_hindi_test-neg_mining/tag2text+blip2+coco_wavlm_large_en_feats-hindi_test-max7s-pred-nm",
        "tag2text_wavlm_base_l7-nm": "results_cfa_hindi_test-neg_mining/tag2text+blip2+coco_wavlm_base_layer7_feats-hindi_test-max7s-pred-nm",
        "en_mhubert_l8-nm": "results_cfa_en_test-neg_mining/tag2text+blip2+coco_mhubert_layer8_feats-en_test-max7s-pred-nm"
        }
    
    dummy_dir = directories[list(directories.keys())[0]]
    words = []
    for file in sorted(os.listdir(dummy_dir)):
        if 'results' in file:
            words.append(file.split('.')[0].split('_')[1])
    
    
    th_local_list = [0.6,0.7] # Filter the alignment between 2 audios with CFA
    th_global_list = [0.5,0.6,0.7] # Filter the aggregated histogram for an audio
    min_duration_local_list = [0.2]
    min_duration_global_list = [0.2]
    onset_list = [0.0]
    offset_list = [0.0,0.1]
    threshold_ious = [0.5]
    bin_sizes = [0.02]
    
    best_setup = {}
    best_average = {}
    for key, directory in directories.items():    
        best_setup[key] = None    
        best_average[key] = 0
        
    for onset in onset_list:
        for offset in offset_list:
            for min_dur_local in min_duration_local_list:
                for min_dur_global in min_duration_global_list:
                    for th_iou in threshold_ious:
                        for bin_size in bin_sizes:
                            for th_local in th_local_list:
                                for th_global in th_global_list:
                                    # Collect P@10 values from each directory
                                    data = {}
                                    averages = {}

                                    for key, directory in directories.items():
                                        #print(key)
                                        if "cfa" in key:
                                            method = "cfa"
                                        else:
                                            method = "dfa"
                                            
                                        data[key] = extract_p10_values(directory, 
                                                                    words,
                                                                    th_local=th_local,
                                                                    th_global=th_global,
                                                                    min_dur_local=min_dur_local,
                                                                    min_dur_global=min_dur_global,
                                                                    onset=onset,
                                                                    offset=offset,
                                                                    th_iou=th_iou,
                                                                    bin_size=bin_size,
                                                                    method=method)
                                        
                                        values = data[key]
                                        valid_values = [v for v in values.values() if v is not None]
                                        averages[key] = sum(valid_values) / len(valid_values) if valid_values else None

                                    
                                    # Create table
                                    table = [['_', 'AVG',*words]]
                                    
                                    for key, values in data.items():
                                        table.append([key, averages[key]] + [values[word] for word in words])
                                    # Print table
                                    print(f"th_local={th_local}, th_global={th_global}, min_duration=[{min_dur_local},{min_dur_global}], onset={onset}, offset={offset}, th_iou={th_iou}, bin_size={bin_size}")
                                    for row in table:
                                        print(','.join(map(str, row)))
                                    print("\n\n")
                                    
                                    
                                    for key, directory in directories.items():
                                        try:
                                            if averages[key] > best_average[key]:
                                                best_setup[key] = f"th_local={th_local}, th_global={th_global}, min_duration=[{min_dur_local},{min_dur_global}], onset={onset}, offset={offset}, th_iou={th_iou}, bin_size={bin_size}"
                                                best_average[key] = averages[key]
                                        except:
                                            continue
    
    for key, directory in directories.items():
        print(f"For {key}, best setup is: {best_setup[key]} with a best average of {best_average[key]}\% P\@10")
           
def main_2_count_words(rows,modes=['tag2text+blip2+coco'],lang="eng",task="TP"):#mode="tag2text+blip2+coco"):
        
    with open('dataset_multiling/en_hi_more-romanized.txt','r') as f:
        rows_translated = f.readlines()[1:]

    translated = {}
    for row in rows_translated:
        parts = row.strip().split('\t')
        translated[parts[0]] = []
        for tr in parts[2].split(','):
            translated[parts[0]].append(tr.strip())
            
    # DEV HINDI

    words = ['people']
    
    print(len(words))
    if lang == "hindi":
        asr_field = "romanized_text_lemma"
    elif lang == "hindi_translation":
        asr_field = "translation_lemma"
    else:
        asr_field = "text_lemma"
    
    count_word = {}
    for mode in modes:
        count_word[mode] = {}
        for word in words:
            count_word[mode][word] = []
    
    if lang == "eng" or lang == "hindi_translation":
        for mode in modes:
            print(mode)
            for word in tqdm(words):
                count_asr = 0 
                count_captions = 0
                for row in rows:
                    data = json.loads(row.strip())
                    if "lemma" in mode or "+" in mode:
                        if task == "TP":
                            if word in data[mode] and word in data[asr_field]:
                                count_captions +=1
                                
                        elif task == "FP":
                            if word in data[mode] and word not in data[asr_field]:
                                count_captions +=1
                        else:
                            if word in data[mode]:
                                count_captions +=1
                                
                    if word in data[asr_field]:
                        count_asr += 1
                
                count_word[mode][word].append(count_asr)
                count_word[mode][word].append(count_captions)
    else:
        for mode in modes:
            print(mode)
            for word in tqdm(words):
                if word not in translated.keys():
                    continue
                word_list = translated[word]
                
                count_asr = 0 
                count_captions = 0
                for row in rows:
                    data = json.loads(row.strip())
                    if "lemma" in mode or "+" in mode:
                        if task == "TP":
                            if (word in data[mode]) and any(entry in data[asr_field] for entry in word_list):
                                count_captions +=1
                                
                        elif task == "FP":
                            if (word in data[mode]) and all(entry not in data[asr_field] for entry in word_list):
                                count_captions +=1
                        else:
                            if (word in data[mode]):
                                count_captions +=1
                            
                    if any(entry in data[asr_field] for entry in word_list):
                        count_asr += 1
                            
                
                count_word[mode][word].append(count_asr)
                count_word[mode][word].append(count_captions)

                
    text = task
    for word in words:
        if word not in translated.keys() and lang=="hindi":
            continue
        text += f",{word}"
    print(text)

    text= "asr_texts"
    for word in words:
        if word not in translated.keys() and lang=="hindi":
            continue
        count = count_word[modes[0]][word][0]
        text += f",{count}"
    print(text)

    for mode in modes:
        text= f"{mode}"
        for word in words:
            if word not in translated.keys() and lang=="hindi":
                continue
            count = count_word[mode][word][1]
            text += f",{count}"

        print(text)
        

main_1_result_tables()
""" 
lang = "en" # "hindi" or "eng"
task = "total" # total for all appearances for each word, TP for true positive, and FP for false positive 
input_json = sys.argv[1]
with open(input_json,'r') as f:
    rows = f.readlines()
modes = ['asr']#,'blip2-opt-2.7b_topk_caption_lemma','git-large-coco_topk_caption_lemma','tag2text+blip2','tag2text+coco','blip2+coco','tag2text+blip2+coco']

print(task)
main_2_count_words(rows,modes,lang,task)
 
"""