import pandas as pd
from utils.utils import normalize_uroman, romanize
import sys
from tqdm import tqdm
import stanza

# Load the file
input_file = sys.argv[1]  # Input TSV file
out = sys.argv[2]         # Output TSV file
df = pd.read_csv(input_file, sep='\t', header=None)
nlp = stanza.Pipeline('hi')

# Romanize the Hindi translations
def romanize_hindi_cell(cell):
    print(cell)
    elements = cell.strip().split(',')  # Split by comma
    processed_elements = []

    for element in elements:
        element = element.strip()  # Remove extra whitespace
        romanized_element = romanize(element)
        doc = nlp(romanized_element)

        lemmas = []
        for sentence in doc.sentences:
            for word in sentence.words:
                lemmas.append(word.lemma)
        
        # Join lemmas of this element with spaces
        processed_elements.append(' '.join(lemmas))
    print(processed_elements)
    # Join all elements with commas
    return ','.join(processed_elements)

# Apply with tqdm progress bar
tqdm.pandas(desc="Romanizing Hindi translations")
df[2] = df[1].progress_apply(romanize_hindi_cell)
print(df[2])
# Save to a new TSV/CSV
df.to_csv(out, sep='\t', index=False, header=None)
print(f"Romanization completed and saved to {out}")