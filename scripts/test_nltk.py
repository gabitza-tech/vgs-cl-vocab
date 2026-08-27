import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

nltk.download("averaged_perceptron_tagger_eng")
nltk.download("wordnet")

lemmatizer = WordNetLemmatizer()

# Function to convert NLTK POS tags to WordNet POS tags
def get_wordnet_pos(tag):
    if tag.startswith("J"):
        return wordnet.ADJ  # Adjective
    elif tag.startswith("V"):
        return wordnet.VERB  # Verb
    elif tag.startswith("N"):
        return wordnet.NOUN  # Noun
    elif tag.startswith("R"):
        return wordnet.ADV  # Adverb
    else:
        return wordnet.NOUN  # Default to noun

# Example sentence
sentence = "A man in uniform standing in front of the meeting room and meeting his friends. But what is his standing on this matter?"
words = nltk.word_tokenize(sentence)  # Tokenize sentence
pos_tags = nltk.pos_tag(words)  # Get POS tags

# Lemmatize each word with correct POS
lemmatized_words = [lemmatizer.lemmatize(word, get_wordnet_pos(tag)) for word, tag in pos_tags]

print("Original:", words)
print("Lemmatized:", lemmatized_words)

import spacy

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
    print(text)
    print(cleaned_words)

    return set(cleaned_words)  # Convert to set for easier intersection

# Example usage
text = "I love eating ice cream and sitting in the living room while visiting New York."
processed_words = preprocess(text)