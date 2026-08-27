import json
import sys
from tqdm import tqdm
import spacy

# Load the spaCy English model
input_json = sys.argv[1]
output_json = sys.argv[2]
caption = sys.argv[3] #tag2text, blip2,git-coco, translation, updated_asr_text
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
        out_caption_key = "tag2text_caption_lemma"
    elif caption == "blip2":
        out_caption_key = "blip2-opt-2.7b_topk_caption_lemma"
    elif caption == "git-coco":
        out_caption_key = "git-large-coco_topk_caption_lemma"
    elif caption == "translation":
        out_caption_key = "translation_lemma"
    elif caption == "updated_asr_text":
        out_caption_key = "text_lemma"
    elif caption == "text":
        out_caption_key = "old_text_lemma"
    
    out_data = {}
    out_data['image_base_path'] = data['image_base_path']
    out_data['audio_base_path'] = data['audio_base_path']
    out_data['data'] = []
    
    for entry in tqdm(data['data']):
        lemmatized_caption = list(preprocess(entry[caption]))
        entry[out_caption_key] = lemmatized_caption
        
        out_data['data'].append(entry)
    
    with open(output_json,'w') as f:
        json.dump(out_data,f,indent=4)