import json
import sys
import stanza
from tqdm import tqdm

# ----------------------------
# Usage: python lemmatize_file.py input.json output.json
# ----------------------------

if len(sys.argv) != 3:
    print("Usage: python lemmatize_file.py input.json output.json")
    sys.exit(1)

input_file = sys.argv[1]
output_file = sys.argv[2]

# Initialize Hindi pipeline with lemmatization
#stanza.download('hi', processors='tokenize,mwt,pos,lemma', verbose=False)
#nlp = stanza.Pipeline('hi', processors='tokenize,mwt,pos,lemma', use_gpu=False)

nlp = stanza.Pipeline('hi')

# Load JSON
with open(input_file, 'r', encoding='utf-8') as f:
    data = json.load(f)

# Process each entry
for entry in tqdm(data['data']):
    updated_text = entry.get('updated_asr_text', '')
    doc = nlp(updated_text)

    # Get lemmas of all words
    lemmas = []
    for sentence in doc.sentences:
        for word in sentence.words:
            lemmas.append(word.lemma)

    # Join lemmas as a string
    entry['text_lemma'] = ' '.join(lemmas)

# Save to output JSON
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print(f"Lemmatized file saved to {output_file}")