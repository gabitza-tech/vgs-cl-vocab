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

from utils.utils import process_intervals_from_file, force_align, normalize_uroman, romanize
from torchaudio.pipelines import MMS_FA as bundle

if __name__ == "__main__":
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    wav_dir = sys.argv[3]
    image_dir = "/mnt/private-share/speechDatabases/Places205/data/vision/torralba/deeplearning/images256/"
    
    # -----------------------------
    # ✅ Use GPU if available
    # -----------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model, tokenizer, and aligner
    model = bundle.get_model().to(device)
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()

    with open(input_file, 'r') as f:
        data = json.load(f)
    
    audio_paths, image_paths, initial_texts, final_texts, translations = [], [], [], [], []
    forced_alignments, text_lemmas, romanized_text_lemmas, translations_lemma = [], [], [], []

    for entry in tqdm(data["data"]):
        text = entry['updated_asr_text']
        romanized_text = romanize(text)
        final_text = normalize_uroman(romanized_text)

        wav_filepath = os.path.join(wav_dir, entry['wav'])
        image_filepath = os.path.join(image_dir, entry['image'])

        # Handle lemma fields safely
        text_lemma = entry.get('text_lemma', '')
        romanized_text_lemma = normalize_uroman(romanize(text_lemma)) if text_lemma else ''

        translation = entry.get('translation', '')
        translation_lemma = entry.get('translation', '')

        text_lemmas.append(text_lemma)
        romanized_text_lemmas.append(romanized_text_lemma)
        initial_texts.append(text)
        final_texts.append(final_text)
        audio_paths.append(wav_filepath)
        image_paths.append(image_filepath)
        translations.append(translation)
        translations_lemma.append(translation_lemma)

        # -----------------------------
        # ✅ Load and move waveform to GPU
        # -----------------------------
        try:
            waveform, sample_rate = torchaudio.load(wav_filepath)
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)  # ensure shape [1, T]
            waveform = waveform.to(device)
        except Exception as e:
            print(f"Error loading {wav_filepath}: {e}")
            forced_alignments.append([])
            continue

        transcript = final_text.split()
        tokens = tokenizer(transcript)

        # -----------------------------
        # ✅ Model inference on GPU
        # -----------------------------
        try:
            with torch.inference_mode():
                emission, _ = model(waveform)
                emission = emission.to(device)

                # aligner may run on CPU; move tensors back if necessary
                token_spans = aligner(emission[0].cpu(), tokenizer(transcript))

            num_frames = emission.size(1)
            ratio = waveform.size(1) / num_frames
            words = []

            for i, word in enumerate(transcript):
                x0 = int(ratio * token_spans[i][0].start) / 16000
                x1 = int(ratio * token_spans[i][-1].end) / 16000
                score = sum(s.score * len(s) for s in token_spans[i]) / sum(len(s) for s in token_spans[i])
                words.append([word, float(x0), float(x1), score])

            forced_alignments.append(words)

        except Exception as e:
            print(f"Error during alignment for {wav_filepath}: {e}")
            forced_alignments.append([])

    # -----------------------------
    # ✅ Write outputs
    # -----------------------------
    with open(output_file, 'a') as f:
        for audio, img, text, roman_text, forced_align, text_lemma, romanized_text_lemma, translation, translation_lemma in zip(
            audio_paths, image_paths, initial_texts, final_texts, forced_alignments, text_lemmas, romanized_text_lemmas, translations, translations_lemma
        ):
            out = {
                'audio_filepath': audio,
                'image_filepath': img,
                'text': text,
                'romanized_text': roman_text,
                'gt_alignments': [],
                'forced_alignments': forced_align,
                'text_lemma': text_lemma,
                'romanized_text_lemma': romanized_text_lemma,
                'translation': translation,
                'translation_lemma': translation_lemma
            }
            json.dump(out, f)
            f.write('\n')
