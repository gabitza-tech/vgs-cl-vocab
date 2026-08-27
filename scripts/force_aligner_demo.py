import os
import sys
import torch
import torchaudio
from scipy.io.wavfile import write

print(torch.__version__)
print(torchaudio.__version__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

from typing import List

import IPython
import matplotlib.pyplot as plt

from torchaudio.pipelines import MMS_FA as bundle

model = bundle.get_model()
model.to(device)

tokenizer = bundle.get_tokenizer()
aligner = bundle.get_aligner()

print(bundle.get_dict())

def compute_alignments(waveform: torch.Tensor, transcript: List[str]):
    with torch.inference_mode():
        emission, _ = model(waveform.to(device))
        token_spans = aligner(emission[0], tokenizer(transcript))
    return emission, token_spans

# Compute average score weighted by the span length
def _score(spans):
    return sum(s.score * len(s) for s in spans) / sum(len(s) for s in spans)

def plot_alignments(waveform, token_spans, emission, transcript, filename, sample_rate=16000):#bundle.sample_rate):
    ratio = waveform.size(1) / emission.size(1) / sample_rate

    fig, axes = plt.subplots(2, 1)
    axes[0].imshow(emission[0].detach().cpu().T, aspect="auto")
    axes[0].set_title("Emission")
    axes[0].set_xticks([])

    axes[1].specgram(waveform[0], Fs=sample_rate)
    for t_spans, chars in zip(token_spans, transcript):
        t0, t1 = t_spans[0].start, t_spans[-1].end
        axes[0].axvspan(t0 - 0.5, t1 - 0.5, facecolor="None", hatch="/", edgecolor="white")
        axes[1].axvspan(ratio * t0, ratio * t1, facecolor="None", hatch="/", edgecolor="white")
        axes[1].annotate(f"{_score(t_spans):.2f}", (ratio * t0, sample_rate * 0.51), annotation_clip=False)

        for span, char in zip(t_spans, chars):
            t0 = span.start * ratio
            axes[1].annotate(char, (t0, sample_rate * 0.55), annotation_clip=False)

    axes[1].set_xlabel("time [second]")
    fig.tight_layout()

    # Save the figure to a file
    fig.savefig(filename)

    # Optionally, close the figure to free up memory if you don't need it displayed
    plt.close(fig)

def preview_word(waveform, spans, num_frames, transcript, sample_rate=16000):
    ratio = waveform.size(1) / num_frames
    x0 = int(ratio * spans[0].start)
    x1 = int(ratio * spans[-1].end)
    print(f"{transcript} ({_score(spans):.2f}): {x0 / sample_rate:.3f} - {x1 / sample_rate:.3f} sec")
    segment = waveform[:, x0:x1]
    
    filename='test.wav'
    # Save the audio segment as a .wav file
    write(filename, sample_rate, segment.squeeze().numpy())  # Save as a .wav file

    print(f"Audio segment saved as {filename}")
    #return filename  # Return the file path if needed
    #return IPython.display.Audio(segment.numpy(), rate=sample_rate)

import re

def normalize_uroman(text):
    text = text.lower()
    text = text.replace("’", "'")
    text = re.sub("([^a-z' ])", " ", text)
    text = re.sub(' +', ' ', text)
    return text.strip()

with open(sys.argv[1],'r') as f:
    rows = f.readlines()


for row in rows:
    row = row.strip().split()
    wav_dir = '/mnt/private-share/speechDatabases/YFACC/flickr_audio_yoruba_test/'
    wav_name = 'S001_' + row[0].split('.')[0]+'_0.wav'
    text = ' '.join(row[1:])
    text_normalized = normalize_uroman(text)
    print(text_normalized)

    filepath = os.path.join(wav_dir,wav_name)

    # Step 1: Load the audio file (assuming it's a 48kHz, 2-channel file)
    try:
        waveform, sample_rate = torchaudio.load(filepath)
    except Exception as e:
        print(e)
        continue

    # Check if the sample rate is 48kHz
    assert sample_rate == 48000, f"Expected 48kHz but got {sample_rate}Hz"

    # Step 2: Convert to mono by averaging the two channels
    # (assuming 2 channels, shape of waveform: [channels, time])
    if waveform.size(0) == 2:
        mono_waveform = torch.mean(waveform, dim=0, keepdim=True)
    else:
        mono_waveform = waveform  # Already mono

    # Step 3: Resample from 48kHz to 16kHz
    resampler = torchaudio.transforms.Resample(orig_freq=48000, new_freq=16000)
    mono_waveform_16k = resampler(mono_waveform)

    assert bundle.sample_rate == 16000

    transcript = text_normalized.split()
    tokens = tokenizer(transcript)

    emission, token_spans = compute_alignments(mono_waveform_16k, transcript)
    num_frames = emission.size(1)

    out_dir = 'out_imgs'
    emission_img = os.path.join(out_dir,row[0].split('.')[0]+".jpg")
    
    plot_alignments(mono_waveform_16k, token_spans, emission, transcript, emission_img)
    
    preview_word(waveform, token_spans[0], num_frames, transcript[0])

    print(token_spans)
    #print("Raw Transcript: ", text)
    #print("Normalized Transcript: ", text_normalized)
    #IPython.display.Audio(waveform, rate=16000)
    exit(0)
