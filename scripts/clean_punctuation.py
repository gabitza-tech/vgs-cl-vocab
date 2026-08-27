import json
import os
import sys
import string

def clean_text(text):
    """Removes all punctuation from the input text and converts it to lowercase."""
    allowed_punctuation = "'"  # Keep apostrophes
    translator = str.maketrans('', '', ''.join(c for c in string.punctuation if c not in allowed_punctuation))
    return text.translate(translator).lower()

input_json = sys.argv[1]

with open(input_json) as f:
    lines = f.readlines()

out_file = os.path.splitext(input_json)[0]+"_clean.json"
with open(out_file,'a') as f:
    for line in lines:
        data = json.loads(line.strip())
        data['text'] = clean_text(data['text'])
        data['tag2text_caption'] = clean_text(data['tag2text_caption'])
        if 'blip2-opt-2.7b_topk_caption' in data.keys():
            data['blip2-opt-2.7b_topk_caption'] = clean_text(data['blip2-opt-2.7b_topk_caption'])
        if 'git-large-coco_topk_caption' in data.keys():
            data['git-large-coco_topk_caption'] = clean_text(data['git-large-coco_topk_caption'])
        
        json.dump(data,f)
        f.write("\n")
    