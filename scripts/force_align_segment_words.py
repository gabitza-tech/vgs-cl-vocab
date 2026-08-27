import os
import sys
import torch
import torchaudio
from scipy.io.wavfile import write
import json
import argparse
from tqdm import tqdm
import pandas as pd

# Add the parent directory of /scripts (i.e., /aligner/) to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.utils import process_intervals_from_file,force_align,normalize_uroman,romanize

from torchaudio.pipelines import MMS_FA as bundle
import random 

vocabulary = 'dataset/eng_eng.txt'
manifest = 'dataset/places205_manifests/english_test_seen_updated.json'
out_dir = 'results/segwords_english'

if not os.path.exists(out_dir):
    os.mkdir(out_dir)

df = pd.read_csv(vocabulary,header=None)

words_english = df.iloc[:,0].tolist()
words_trans = df.iloc[:, 2].tolist()
    
print(words_english)
print(words_trans)    

with open(manifest,'r') as f:
    rows = f.readlines()

for row in rows:
    data = json.loads(row.strip())
    input_audio = data['audio_filepath']
    filename = os.path.basename(input_audio)
    align_forced = data['forced_alignments']
    
    words_forced = [item[0] for item in align_forced]
    segments = [[item[1],item[2],item[3]] for item in align_forced]
    
    for word_trans,word_english in zip(words_trans,words_english):
        out_dir_path=os.path.join(out_dir,f'{word_trans}_{word_english}')
        if not os.path.exists(out_dir_path):
            os.mkdir(out_dir_path)
        random_uid = random.randint(1000, 60000)
        for i, word_forced in enumerate(words_forced):
            
            if word_trans == word_forced:
                random_uid += 1
                filename_UID = os.path.splitext(filename)[0] + f"_{random_uid}.wav"
                
                start = float(segments[i][0])
                duration = float(segments[i][1]) - start
                score = float(segments[i][2])
                
                output_filepath = os.path.join(out_dir_path,filename_UID)
                print(output_filepath)
                #if score > 0.8:
                #    os.system(f'sox {input_audio} {output_filepath} trim {start} {duration}')
                os.system(f'sox {input_audio} {output_filepath} trim {start} {duration}')
                
                
    