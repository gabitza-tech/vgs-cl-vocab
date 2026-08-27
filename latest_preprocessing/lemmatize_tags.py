import json
import sys
from tqdm import tqdm
import spacy

# Load the spaCy English model
input_json = sys.argv[1]
output_json = sys.argv[2]
caption = sys.argv[3] #tag2text, blip2,git-coco
nlp = spacy.load("en_core_web_sm")

def preprocess(text):
    stop_words = spacy.lang.en.stop_words.STOP_WORDS  # spaCy's stopwords set

    #nlp.add_pipe("merge_noun_chunks")
    # Process the text with spaCy
    doc = nlp(text.lower())

    # Remove stopwords, punctuation, and lemmatize words
    cleaned_words = [
        token.lemma_ for token in doc if token.is_alpha and token.text not in stop_words
    ]
    
    
    return set(cleaned_words)  # Convert to set for easier intersection

if __name__ == "__main__":
    with open(input_json,'r') as f:
        data = json.load(f)
        
    if caption == "tag2text":
        caption_key = "tag2text_caption"
    elif caption == "blip2":
        caption_key = "blip2-opt-2.7b_topk_caption"
    elif caption == "git-coco":
        caption_key = "git-large-coco_topk_caption"
    
    out_data = {}
    out_data['image_base_path'] = data['image_base_path']
    out_data['audio_base_path'] = data['audio_base_path']
    out_data['data'] = []
    
    for entry in tqdm(data['data']):
        out_caption_key = caption_key +"_lemma"
        lemmatized_caption = list(preprocess(entry[caption_key]))
        entry[out_caption_key] = lemmatized_caption
        
        out_data['data'].append(entry)
    
    with open(output_json,'w') as f:
        json.dump(out_data,f,indent=4)