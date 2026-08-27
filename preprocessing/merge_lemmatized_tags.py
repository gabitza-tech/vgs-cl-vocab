import json
import sys
import tqdm

input_asr = sys.argv[1]
input_tag2text = sys.argv[2]
input_blip2 = sys.argv[3]
input_git = sys.argv[4]

output_json = sys.argv[5]

if __name__ == "__main__":
    with open(input_asr,'r') as f:
        data_asr = json.load(f)
    
    with open(input_tag2text,'r') as f:
        data_tag2text = json.load(f)
    
    with open(input_blip2,'r') as f:
        data_blip2 = json.load(f)
        
    with open(input_git,'r') as f:
        data_git = json.load(f)
        
    out_data = {}
    out_data['image_base_path'] = data_asr['image_base_path']
    out_data['audio_base_path'] = data_asr['audio_base_path']
    out_data['data'] = []
    for i,entry in enumerate(data_asr['data']):
        tag2text_caption = data_tag2text['data'][i]['tag2text_caption']
        tag2text_caption_lemma = data_tag2text['data'][i]['tag2text_caption_lemma']
        blip2_caption = data_blip2['data'][i]['blip2-opt-2.7b_topk_caption']
        blip2_caption_lemma = data_blip2['data'][i]['blip2-opt-2.7b_topk_caption_lemma']
        git_coco_caption = data_git['data'][i]['git-large-coco_topk_caption']
        git_coco_caption_lemma = data_git['data'][i]['git-large-coco_topk_caption_lemma']
        
        
        entry['tag2text_caption'] = tag2text_caption
        entry['tag2text_caption_lemma'] = tag2text_caption_lemma
        entry['blip2-opt-2.7b_topk_caption'] = blip2_caption
        entry['blip2-opt-2.7b_topk_caption_lemma'] = blip2_caption_lemma
        entry['git-large-coco_topk_caption'] = git_coco_caption
        entry['git-large-coco_topk_caption_lemma'] = git_coco_caption_lemma
        
        entry['tag2text+blip2'] = list(set(tag2text_caption_lemma) & set(blip2_caption_lemma))
        entry['tag2text+coco'] = list(set(tag2text_caption_lemma) & set(git_coco_caption_lemma))
        entry['blip2+coco'] = list(set(blip2_caption_lemma) & set(git_coco_caption_lemma))
        entry['tag2text+blip2+coco'] = list(set(tag2text_caption_lemma) & set(blip2_caption_lemma) & set(git_coco_caption_lemma))
        
        out_data['data'].append(entry)
        
    print(len(out_data['data']))
    
    with open(output_json,'w') as f:
        json.dump(out_data,f,indent=4)