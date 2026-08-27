import os
import json
import sys
from tqdm import tqdm

# input forced align json
input_fa_json = sys.argv[1]
# input translation json
input_translation = sys.argv[2]
# input tags json
input_tags = sys.argv[3]
# output json
output_json = sys.argv[4]
lang = sys.argv[5]

data_fa = []
with open(input_fa_json, 'r') as f_fa:
    for line in f_fa:
        data_fa.append(json.loads(line.strip()))
    
with open(input_translation, 'r') as f_translation:
    data_translation = json.load(f_translation)
    
with open(input_tags, 'r') as f_tags:
    data_tags = json.load(f_tags)
    
# Build a mapping from audio_filepath or image_filepath to text_lemma
file1_map = {}
for entry in data_translation["data"]:
    audio_path = os.path.join(data_translation["audio_base_path"],entry["wav"])  # adjust path
    image_path = os.path.join(data_translation["image_base_path"],entry["image"])
    
    if lang == "hi":
        file1_map[(audio_path, image_path)] = (entry.get("translation",""),entry.get("translation_lemma",""))
    else:
        file1_map[(audio_path, image_path)] = (entry.get("updated_asr_text",""),entry.get("text_lemma",""))
    
# Build a mapping from audio_filepath or image_filepath to text_lemma
file2_map = {}
for entry in data_tags["data"]:
    #audio_path = os.path.join(data_translation["audio_base_path"],entry["wav"])  # adjust path
    image_path = os.path.join(data_translation["image_base_path"],entry["image"])
    file2_map[image_path] = (entry["tag2text_caption"],
                                           entry["tag2text_caption_lemma"],
                                           entry["blip2-opt-2.7b_topk_caption"],
                                           entry["blip2-opt-2.7b_topk_caption_lemma"],
                                           entry["git-large-coco_topk_caption"],
                                           entry["git-large-coco_topk_caption_lemma"],
                                           entry["tag2text+blip2"],
                                           entry["tag2text+coco"],
                                           entry["blip2+coco"],
                                           entry["tag2text+blip2+coco"])
    
# Merge into data_fa
for entry in tqdm(data_fa):
    key = (entry["audio_filepath"], entry["image_filepath"])
    
    if key in file1_map:
        if lang == "hi":
            entry['translation'] = file1_map[key][0]
            entry['translation_lemma'] = file1_map[key][1]
        else:
            entry['text'] = file1_map[key][0]
            entry['text_lemma'] = file1_map[key][1]
         
        
    if key[1] in file2_map:
        entry["tag2text_caption"] = file2_map[key[1]][0]
        entry["tag2text_caption_lemma"] = file2_map[key[1]][1]
        entry["blip2-opt-2.7b_topk_caption"] = file2_map[key[1]][2]
        entry["blip2-opt-2.7b_topk_caption_lemma"] = file2_map[key[1]][3]
        entry["git-large-coco_topk_caption"] = file2_map[key[1]][4]
        entry["git-large-coco_topk_caption_lemma"] = file2_map[key[1]][5]
        entry["tag2text+blip2"] = file2_map[key[1]][6]
        entry["tag2text+coco"] = file2_map[key[1]][7]
        entry["blip2+coco"] = file2_map[key[1]][8]
        entry["tag2text+blip2+coco"] = file2_map[key[1]][9]
        
# Write the updated second file
with open(output_json, "a", encoding="utf-8") as out_f:
    for entry in data_fa:
        json.dump(entry, out_f, ensure_ascii=False)
        out_f.write("\n")