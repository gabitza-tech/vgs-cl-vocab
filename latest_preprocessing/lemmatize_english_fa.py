import json
import sys
from tqdm import tqdm
import spacy
import sys

# Load the spaCy English model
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


if __name__=="__main__":
    input_json = sys.argv[1]
    output_json = sys.argv[2]
    
    # Load the main JSON data
    with open(input_json, 'r') as file:
        lines = file.readlines()
    
    out_list = []
    for line in tqdm(lines):
        data = json.loads(line.strip())
        
        text = data['text']
        alignments = data['forced_alignments']
        out_data = []
        
        for i,word in enumerate(alignments):

            processed_word = list(preprocess(word[0]))
            if not processed_word:
                out_data.append(word)
            else:
                word[0] = processed_word[0]
                out_data.append(word)
                
        data['forced_alignments_lemma'] = out_data
        #data['text_lemma'] = list(preprocess(text))
        out_list.append(data)
    
    with open(output_json,'a') as f:
        for entry in out_list:
            json.dump(entry,f)
            f.write('\n')