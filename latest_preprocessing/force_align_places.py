import os
import sys
import torch
import torchaudio
from scipy.io.wavfile import write
import json
import argparse
from tqdm import tqdm

# Add the parent directory of /scripts (i.e., /aligner/) to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.utils import process_intervals_from_file,force_align,normalize_uroman,romanize

from torchaudio.pipelines import MMS_FA as bundle

if __name__ == "__main__":
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    wav_dir = sys.argv[3] #"/mnt/private-share/speechDatabases/PlacesEnglish400k/" #sys.argv[3]
    image_dir = "/mnt/private-share/speechDatabases/Places205/data/vision/torralba/deeplearning/images256/" #sys.argv[4]
    
    device = 'cuda:5'
    model = bundle.get_model()
    model.to(device)

    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()

    
    with open(input_file,'r') as f:
        data = json.loads(f.read())
        
    
    audio_paths=[]
    image_paths=[]
    initial_texts=[]
    final_texts=[]
    forced_alignments=[]
    text_lemmas = []
    romanized_text_lemmas = []
    translations = []
    translations_lemma = []

    for entry in tqdm(data["data"][:1000]):
        text = entry['updated_asr_text']

        romanized_text = romanize(text)
        final_text = normalize_uroman(romanized_text)
        
        wav_filepath = os.path.join(wav_dir,entry['wav'])
        image_filepath=os.path.join(image_dir,entry['image'])
        if 'text_lemma' in entry.keys():
            text_lemma = entry['text_lemma']
            text_lemmas.append(text_lemma)
            romanized_text_lemmas.append(normalize_uroman(romanize(text_lemma)))
        else:
            text_lemmas.append('')
            romanized_text_lemmas.append('')
        
        if 'translation' in entry.keys():
            translations.append(entry['translation'])
        else:
            translations.append('')
            
        if 'translation_lemma' in entry.keys():
            translations_lemma.append(entry['translation_lemma'])
        else:
            translations_lemma.apend('') 
        
        initial_texts.append(text)
        final_texts.append(final_text)
        audio_paths.append(wav_filepath)
        image_paths.append(image_filepath)
        
        # Step 1: Load the audio file (assuming it's a 48kHz, 2-channel file)
        try:
            waveform, sample_rate = torchaudio.load(wav_filepath)
        except Exception as e:
            print(e)
            continue

        transcript = final_text.split()
        tokens = tokenizer(transcript)

        try:
            with torch.inference_mode():
                emission, _ = model(waveform.to(device))
                token_spans = aligner(emission[0], tokenizer(transcript))

            num_frames = emission.size(1)
            ratio = waveform.size(1) / num_frames
            words = []
            for i,word in enumerate(transcript):            
                x0 = int(ratio * token_spans[i][0].start)/16000
                x1 = int(ratio * token_spans[i][-1].end)/16000
                score = sum(s.score * len(s) for s in token_spans[i]) / sum(len(s) for s in token_spans[i])
                words.append([word, float(x0), float(x1), score])
            forced_alignments.append(words)
        except Exception as e:
            print(e)
            forced_alignments.append([])
            
    with open(output_file,'a') as f:
        for audio, img, text, roman_text, forced_align, text_lemma, romanized_text_lemma, translation, translation_lemma in zip(audio_paths, image_paths, initial_texts, final_texts, forced_alignments, text_lemmas, romanized_text_lemmas, translations, translations_lemma):
            out = {}
            out['audio_filepath'] = audio
            out['image_filepath'] = img
            out['text'] = text
            out['romanized_text'] = roman_text
            out['gt_alignments'] = []
            out['forced_alignments'] = forced_align
            out['text_lemma'] = text_lemma
            out['romanized_text_lemma'] = romanized_text_lemma
            out['translation'] = translation
            out['translation_lemma'] = translation_lemma
            
            
            json.dump(out,f)
            f.write('\n')
